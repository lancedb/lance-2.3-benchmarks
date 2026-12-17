use anyhow::{Context, Result, ensure};
use arrow_array::{RecordBatch, UInt32Array};
use arrow_ipc::reader::FileReader as IpcReader;
use arrow_select::{concat::concat_batches, take::take};
use futures::{StreamExt, TryStreamExt};
use lance_core::cache::LanceCache;
use lance_encoding::decoder::{DecoderPlugins, FilterExpression, PageEncoding};
#[cfg(not(feature = "pre-planar"))]
use lance_encoding::format::pb23;
use lance_file::{
    reader::{FileReader, FileReaderOptions},
    version::ConcreteFileVersion,
    versions,
    writer::FileWriterOptions,
};
use lance_io::{
    ReadBatchParams,
    object_store::ObjectStore,
    scheduler::{ScanScheduler, SchedulerConfig},
    utils::CachedFileSize,
};
use object_store::{ObjectStoreExt, path::Path};
mod history;
mod parquet_io;
use parquet::{
    arrow::{
        AsyncArrowWriter, ParquetRecordBatchStreamBuilder, ProjectionMask,
        arrow_reader::{ArrowReaderOptions, RowSelection},
    },
    basic::{Compression, ZstdLevel},
    file::{metadata::PageIndexPolicy, properties::WriterProperties},
};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs::File, os::fd::AsRawFd, sync::Arc, time::Instant};

pub(crate) fn usage() -> libc::rusage {
    let mut value = std::mem::MaybeUninit::uninit();
    unsafe {
        assert_eq!(libc::getrusage(libc::RUSAGE_SELF, value.as_mut_ptr()), 0);
        value.assume_init()
    }
}
fn cpu(value: &libc::rusage) -> f64 {
    value.ru_utime.tv_sec as f64
        + value.ru_utime.tv_usec as f64 / 1e6
        + value.ru_stime.tv_sec as f64
        + value.ru_stime.tv_usec as f64 / 1e6
}
pub(crate) fn metric(start: Instant, before: libc::rusage) -> Value {
    let after = usage();
    json!({"seconds":start.elapsed().as_secs_f64(),"cpu_seconds":cpu(&after)-cpu(&before),"process_peak_rss_kib":after.ru_maxrss})
}
fn version(v: &str) -> ConcreteFileVersion {
    match v {
        "2.1" => ConcreteFileVersion::V2_1,
        "2.2" => ConcreteFileVersion::V2_2,
        "2.3" => ConcreteFileVersion::V2_3,
        _ => panic!("invalid Lance version"),
    }
}
async fn write(
    store: &Arc<ObjectStore>,
    path: &Path,
    batches: &[RecordBatch],
    variant: &str,
) -> Result<()> {
    if variant.starts_with("parquet") {
        let compression = if variant == "parquet-snappy" {
            Compression::SNAPPY
        } else {
            Compression::ZSTD(ZstdLevel::try_new(3)?)
        };
        let props = WriterProperties::builder()
            .set_compression(compression)
            .set_dictionary_enabled(true)
            .set_max_row_group_row_count(Some(131072))
            .build();
        let output = parquet_io::Output(store.create(path).await?);
        let mut writer = AsyncArrowWriter::try_new(output, batches[0].schema(), Some(props))?;
        for batch in batches {
            writer.write(batch).await?;
        }
        writer.close().await?;
    } else {
        let mut writer = versions::create_writer(
            version(variant),
            store.create(path).await?,
            batches[0].schema().as_ref().try_into()?,
            FileWriterOptions::default(),
        )?;
        for batch in batches {
            writer.write_batch(batch).await?;
        }
        writer.finish().await?;
    }
    Ok(())
}
pub(crate) async fn read(
    store: &Arc<ObjectStore>,
    path: &Path,
    variant: &str,
    columns: Option<&[String]>,
    indices: Option<&[u32]>,
    rows: usize,
) -> Result<Vec<RecordBatch>> {
    if variant.starts_with("parquet") {
        let input = parquet_io::Input {
            store: store.inner.clone(),
            path: path.clone(),
        };
        let options = ArrowReaderOptions::new().with_offset_index_policy(if indices.is_some() {
            PageIndexPolicy::Optional
        } else {
            PageIndexPolicy::Skip
        });
        let mut builder = ParquetRecordBatchStreamBuilder::new_with_options(input, options)
            .await?
            .with_batch_size(16384);
        if let Some(columns) = columns {
            let roots = columns
                .iter()
                .map(|c| builder.schema().index_of(c))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let projection = ProjectionMask::roots(builder.parquet_schema(), roots);
            builder = builder.with_projection(projection);
        }
        if let Some(indices) = indices {
            builder = builder.with_row_selection(RowSelection::from_consecutive_ranges(
                indices.iter().map(|&i| i as usize..i as usize + 1),
                rows,
            ));
        }
        Ok(builder.build()?.try_collect().await?)
    } else {
        let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::new(256 * 1024 * 1024));
        let file = scheduler
            .open_file(path, &CachedFileSize::unknown())
            .await?;
        let reader = FileReader::try_open(
            file,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await?;
        let projection = columns
            .map(|names| {
                versions::reader_projection_from_column_names(
                    version(variant),
                    reader.schema(),
                    &names.iter().map(String::as_str).collect::<Vec<_>>(),
                )
            })
            .transpose()?;
        let params = indices
            .map(|i| ReadBatchParams::Indices(UInt32Array::from(i.to_vec())))
            .unwrap_or_default();
        let tasks = reader
            .read_tasks(params, 16384, projection, FilterExpression::no_filter())
            .await?;
        Ok(tasks.map(|t| t.task).buffered(8).try_collect().await?)
    }
}
pub(crate) fn validate(actual: &[RecordBatch], expected: &[RecordBatch]) -> Result<()> {
    let mut batch_idx = 0;
    let mut offset = 0;
    let mut count = 0;
    for batch in actual {
        let mut pieces = Vec::new();
        let mut needed = batch.num_rows();
        while needed > 0 {
            ensure!(batch_idx < expected.len(), "reader returned too many rows");
            let source = &expected[batch_idx];
            let len = needed.min(source.num_rows() - offset);
            pieces.push(source.slice(offset, len));
            needed -= len;
            offset += len;
            if offset == source.num_rows() {
                batch_idx += 1;
                offset = 0;
            }
        }
        let reference = concat_batches(&expected[0].schema(), &pieces)?;
        ensure!(
            batch.num_columns() == reference.num_columns(),
            "column count differs"
        );
        for (idx, (a, b)) in batch.columns().iter().zip(reference.columns()).enumerate() {
            ensure!(
                a.to_data() == b.to_data(),
                "logical values differ: column {} ({}) at output row {}",
                idx,
                batch.schema().field(idx).name(),
                count
            );
        }
        count += batch.num_rows();
    }
    ensure!(
        count == expected.iter().map(|b| b.num_rows()).sum::<usize>(),
        "row count differs"
    );
    Ok(())
}
pub(crate) fn selected(batches: &[RecordBatch], indices: &[u32]) -> Result<Vec<RecordBatch>> {
    let mut base = 0u32;
    let mut result = Vec::new();
    for batch in batches {
        let local = indices
            .iter()
            .filter(|&&i| i >= base && i < base + batch.num_rows() as u32)
            .map(|&i| i - base)
            .collect::<Vec<_>>();
        if !local.is_empty() {
            let ix = UInt32Array::from(local);
            let arrays = batch
                .columns()
                .iter()
                .map(|a| take(a, &ix, None))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            result.push(RecordBatch::try_new(batch.schema(), arrays)?);
        }
        base += batch.num_rows() as u32;
    }
    Ok(result)
}
pub(crate) fn cold(uri: &str, path: &Path) -> Result<()> {
    if uri.starts_with('/') {
        let file = File::open(format!("/{}", path.as_ref()))?;
        file.sync_all()?;
        let code =
            unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        ensure!(code == 0, "posix_fadvise failed: {code}");
    }
    Ok(())
}
async fn layouts(store: &Arc<ObjectStore>, path: &Path) -> Result<BTreeMap<String, usize>> {
    let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::new(256 * 1024 * 1024));
    let file = scheduler
        .open_file(path, &CachedFileSize::unknown())
        .await?;
    let reader = FileReader::try_open(
        file,
        None,
        Arc::<DecoderPlugins>::default(),
        &LanceCache::no_cache(),
        FileReaderOptions::default(),
    )
    .await?;
    let mut result = BTreeMap::new();
    for column in reader.metadata().column_infos.iter() {
        for page in column.page_infos.iter() {
            let label = match &page.encoding {
                #[cfg(not(feature = "pre-planar"))]
                PageEncoding::Planar(p) => {
                    let structure = if p.sparse().is_some() {
                        "sparse"
                    } else {
                        "dense"
                    };
                    let values = match p.values.as_ref().and_then(|v| v.codec.as_ref()) {
                        Some(pb23::value_plane::Codec::Chunked(_)) => "chunked",
                        Some(pb23::value_plane::Codec::Zipped(_)) => "zipped",
                        Some(pb23::value_plane::Codec::Constant(_)) => "constant",
                        Some(pb23::value_plane::Codec::None(_)) => "none",
                        Some(pb23::value_plane::Codec::Indexed(_)) => "indexed",
                        None => "invalid",
                    };
                    format!("{structure}/{values}")
                }
                PageEncoding::Structural(p) => {
                    #[cfg(feature = "pre-planar")]
                    if matches!(
                        p.layout,
                        Some(lance_encoding::format::pb21::page_layout::Layout::SparseLayout(_))
                    ) {
                        *result.entry("sparse/chunked".to_owned()).or_default() += 1;
                        continue;
                    }
                    format!("{:?}", p.layout.as_ref().map(std::mem::discriminant))
                }
                PageEncoding::Legacy(_) => "legacy".into(),
            };
            *result.entry(label).or_default() += 1;
        }
    }
    Ok(result)
}
#[tokio::main(worker_threads = 8)]
async fn main() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    ensure!(
        args.len() >= 6,
        "usage: planar-bench INPUT BASE_URI VARIANT OUTPUT_JSON PROJECTION_CSV [MAX_ROWS]"
    );
    let input = &args[1];
    let uri = &args[2];
    let variant = &args[3];
    let output = &args[4];
    let columns = args[5].split(',').map(str::to_string).collect::<Vec<_>>();
    let limit = args
        .get(6)
        .map(|v| v.parse::<usize>())
        .transpose()?
        .unwrap_or(usize::MAX);
    let reader = IpcReader::try_new(File::open(input)?, None)?;
    let mut batches = Vec::new();
    let mut rows = 0;
    for batch in reader {
        let batch = batch?;
        let len = batch.num_rows().min(limit - rows);
        if len > 0 {
            // IPC slices share a large allocation across columns. Compact before
            // timing so encoder budgets reflect column buffers, not IPC capacity.
            batches.push(lance_arrow::deepcopy::deep_copy_batch(
                &batch.slice(0, len),
            )?);
            rows += len;
        }
        if rows == limit {
            break;
        }
    }
    ensure!(!batches.is_empty(), "empty input");
    let requested_encoding = std::env::var("BENCH_ENCODING").ok();
    if let Some(encoding) = &requested_encoding {
        ensure!(
            !variant.starts_with("parquet"),
            "Lance encoding override on Parquet"
        );
        let fields = batches[0]
            .schema()
            .fields()
            .iter()
            .map(|field| {
                let mut metadata = field.metadata().clone();
                metadata.insert(
                    "lance-encoding:structural-encoding".into(),
                    encoding.clone(),
                );
                field.as_ref().clone().with_metadata(metadata)
            })
            .collect::<Vec<_>>();
        let schema = Arc::new(arrow_schema::Schema::new(fields));
        batches = batches
            .into_iter()
            .map(|batch| RecordBatch::try_new(schema.clone(), batch.columns().to_vec()))
            .collect::<std::result::Result<Vec<_>, _>>()?;
    }

    let arrow_bytes = batches
        .iter()
        .map(|b| b.get_array_memory_size())
        .sum::<usize>();
    let (store, base) = ObjectStore::from_uri(uri).await?;
    let path = base.join(format!("{variant}.bin"));
    let start = Instant::now();
    let before = usage();
    write(&store, &path, &batches, variant)
        .await
        .context("encode/write")?;
    if uri.starts_with('/') {
        File::open(format!("/{}", path.as_ref()))?.sync_all()?;
    }
    let write_metric = metric(start, before);
    let size = store.inner.head(&path).await?.size;
    let mut measures = serde_json::Map::new();
    measures.insert("write".into(), write_metric);
    for (name, is_cold) in [("scan_warm", false), ("scan_cold", true)] {
        if is_cold {
            cold(uri, &path)?;
        }
        let start = Instant::now();
        let before = usage();
        let decoded = read(&store, &path, variant, None, None, rows)
            .await
            .with_context(|| name)?;
        let measured = metric(start, before);
        validate(&decoded, &batches).with_context(|| name)?;
        measures.insert(name.into(), measured);
    }
    let projected = batches
        .iter()
        .map(|b| {
            let indices = columns
                .iter()
                .map(|c| b.schema().index_of(c))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            b.project(&indices)
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    cold(uri, &path)?;
    let start = Instant::now();
    let before = usage();
    let decoded = read(&store, &path, variant, Some(&columns), None, rows)
        .await
        .context("projection")?;
    let measured = metric(start, before);
    validate(&decoded, &projected)?;
    measures.insert("project".into(), measured);
    drop(decoded);
    let mut indices = (0..256usize.min(rows))
        .map(|i| {
            ((i as u64 * 11400714819323198485u64.wrapping_add(1)).wrapping_add(12345) % rows as u64)
                as u32
        })
        .collect::<Vec<_>>();
    indices.sort_unstable();
    indices.dedup();
    let expected = selected(&batches, &indices)?;
    cold(uri, &path)?;
    let take_median_reps = std::env::var("BENCH_MEDIAN_TAKE_REPS")
        .ok()
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(1);
    let take_repetitions = std::env::var("BENCH_REPEAT_TAKE")
        .ok()
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(1);
    ensure!(take_repetitions > 0 && take_median_reps > 0, "take repetitions must be positive");
    let mut take_256_samples_ms: Vec<f64> = Vec::with_capacity(take_median_reps);
    let mut take_iops_samples: Vec<u64> = Vec::with_capacity(take_median_reps);
    let mut take_bytes_samples: Vec<u64> = Vec::with_capacity(take_median_reps);
    let mut last_measured = serde_json::Value::Null;
    for _rep in 0..take_median_reps {
        let take_io_before = store.io_stats_snapshot();
        let start = Instant::now();
        let before = usage();
        let mut decoded = read(&store, &path, variant, None, Some(&indices), rows)
            .await
            .context("take")?;
        for _ in 1..take_repetitions {
            drop(decoded);
            decoded = read(&store, &path, variant, None, Some(&indices), rows).await?;
        }
        let m = metric(start, before);
        let take_io_after = store.io_stats_snapshot();
        validate(&decoded, &expected)?;
        take_256_samples_ms.push(m["seconds"].as_f64().unwrap_or(0.0) * 1000.0);
        take_iops_samples.push(take_io_after.read_iops - take_io_before.read_iops);
        take_bytes_samples.push(take_io_after.read_bytes - take_io_before.read_bytes);
        last_measured = m;
    }
    take_iops_samples.sort_unstable();
    take_bytes_samples.sort_unstable();
    let take_io = json!({
        "read_iops": take_iops_samples[take_iops_samples.len() / 2],
        "read_bytes": take_bytes_samples[take_bytes_samples.len() / 2],
    });
    if take_median_reps > 1 {
        let mut sorted = take_256_samples_ms.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med_ms = if sorted.len() % 2 == 1 {
            sorted[sorted.len() / 2]
        } else {
            (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) / 2.0
        };
        if let Some(obj) = last_measured.as_object_mut() {
            obj.insert("seconds".into(), json!(med_ms / 1000.0));
        }
    }
    measures.insert("take_256".into(), last_measured);
    let cached_reads = if let Ok(stride) = std::env::var("BENCH_SPARSE_STRIDE") {
        Some(history::measure(&store, &path, &batches, rows, stride.parse()?).await?)
    } else {
        None
    };
    let implementation_sha = option_env!("BENCH_IMPL_SHA")
        .unwrap_or("1b78750eeb9b1fea75af6aa975de71431930034c")
        .to_owned();
    let layout = if variant.starts_with("parquet") {
        json!(null)
    } else {
        json!(layouts(&store, &path).await?)
    };
    let mut column_reads = serde_json::Map::new();
    let mut column_encodings = Vec::new();
    if std::env::var_os("BENCH_DIAGNOSE_COLUMNS").is_some() {
        for (index, field) in batches[0].schema().fields().iter().enumerate() {
            let projection = vec![field.name().clone()];
            let mut samples = Vec::new();
            for _ in 0..20 {
                let start = Instant::now();
                let decoded = read(&store, &path, variant, Some(&projection), Some(&indices), rows).await?;
                samples.push(start.elapsed().as_secs_f64());
                let reference = expected.iter().map(|b| b.project(&[index])).collect::<std::result::Result<Vec<_>, _>>()?;
                validate(&decoded, &reference)?;
            }
            column_reads.insert(field.name().clone(), json!(samples));
        }
    }
    if std::env::var_os("BENCH_DIAGNOSE_COLUMNS").is_some() || std::env::var_os("BENCH_METADATA").is_some() {
        let scheduler = ScanScheduler::new(store.clone(), SchedulerConfig::new(256 * 1024 * 1024));
        let file = scheduler.open_file(&path, &CachedFileSize::unknown()).await?;
        let reader = FileReader::try_open(file, None, Arc::<DecoderPlugins>::default(), &LanceCache::no_cache(), FileReaderOptions::default()).await?;
        for column in reader.metadata().column_infos.iter() {
            column_encodings.push(column.page_infos.iter().map(|page| format!("{:?}", page.encoding)).collect::<Vec<_>>());
        }
    }
    let result = json!({"input":input,"uri":uri,"variant":variant,"rows":rows,"arrow_memory_bytes":arrow_bytes,"encoded_bytes":size,"metrics":measures,"projection":columns,"take_rows":indices.len(),"take_repetitions":take_repetitions,"take_median_reps":take_median_reps,"take_256_samples_ms":take_256_samples_ms,"take_io":take_io,"validation":"exact_arrow_values_passed","layouts":layout,"column_reads":column_reads,"column_encodings":column_encodings,"lance_cpu_threads":std::env::var("LANCE_CPU_THREADS").unwrap_or_default(),"implementation_sha":implementation_sha.trim(),"cached_reads":cached_reads,"requested_encoding":requested_encoding,"harness_sha":std::env::var("HARNESS_SHA").unwrap_or_default()});
    let temp = format!("{output}.tmp");
    std::fs::write(&temp, serde_json::to_vec_pretty(&result)?)?;
    std::fs::rename(temp, output)?;
    println!("{}", serde_json::to_string(&result)?);
    Ok(())
}
