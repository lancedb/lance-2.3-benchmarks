//! Retained-reader queries for the historical sparse-structure workloads.
use super::{cpu, selected, usage, validate};
use anyhow::{Result, ensure};
use arrow_array::{RecordBatch, UInt32Array};
use futures::{StreamExt, TryStreamExt};
use lance_core::cache::LanceCache;
use lance_encoding::decoder::{DecoderPlugins, FilterExpression};
use lance_file::reader::{FileReader, FileReaderOptions};
use lance_io::{
    ReadBatchParams,
    object_store::ObjectStore,
    scheduler::{ScanScheduler, SchedulerConfig},
    utils::CachedFileSize,
};
use object_store::path::Path;
use serde_json::{Value, json};
use std::{collections::BTreeSet, sync::Arc, time::Instant};

pub async fn measure(
    store: &Arc<ObjectStore>,
    path: &Path,
    batches: &[RecordBatch],
    rows: usize,
    stride: usize,
) -> Result<Value> {
    ensure!(
        rows >= 1024 * stride,
        "historical workload is too small for 1024 hit queries"
    );
    // Historical LCG, sorted for the file reader's ordered-indices contract.
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut random = BTreeSet::new();
    for _ in 0..1024 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        random.insert((state % rows as u64) as u32);
    }
    let cases = [
        ("random", random.into_iter().collect::<Vec<_>>()),
        ("empty", (0..1024).map(|i| (i * stride) as u32).collect()),
        (
            "nonempty",
            (0..1024)
                .map(|i| (i * stride + stride / 2) as u32)
                .collect(),
        ),
    ];
    let mut output = serde_json::Map::new();
    for (name, indices) in cases {
        let expected = selected(batches, &indices)?;
        let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::new(256 * 1024 * 1024));
        let file = scheduler
            .open_file(path, &CachedFileSize::unknown())
            .await?;
        let cache = LanceCache::with_capacity(256 * 1024 * 1024);
        let reader = FileReader::try_open(
            file,
            None,
            Arc::<DecoderPlugins>::default(),
            &cache,
            FileReaderOptions::default(),
        )
        .await?;
        let mut samples = Vec::new();
        for iteration in 0..6 {
            let start = Instant::now();
            let before = usage();
            let tasks = reader
                .read_tasks(
                    ReadBatchParams::Indices(UInt32Array::from(indices.clone())),
                    16384,
                    None,
                    FilterExpression::no_filter(),
                )
                .await?;
            let decoded: Vec<RecordBatch> = tasks
                .map(|task| task.task)
                .buffered(8)
                .try_collect()
                .await?;
            let seconds = start.elapsed().as_secs_f64();
            let cpu_seconds = cpu(&usage()) - cpu(&before);
            validate(&decoded, &expected)?;
            samples.push(json!({"iteration": iteration, "classification": if iteration == 0 {"initialize_cache"} else {"warm"}, "seconds":seconds,"cpu_seconds":cpu_seconds}));
        }
        output.insert(name.into(), json!({"indices":indices,"samples":samples}));
    }
    Ok(Value::Object(output))
}
