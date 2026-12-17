use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use arrow_array::{
    Array, BinaryArray, BooleanArray, FixedSizeListArray, Float32Array, Float64Array, Int32Array, Int64Array,
    LargeBinaryArray, LargeStringArray, RecordBatch, StringArray, TimestampMicrosecondArray, UInt32Array, UInt64Array,
};
use bytes::Bytes;
use clap::{Parser, Subcommand, ValueEnum};
use futures::stream::{self, StreamExt, TryStreamExt};
use hdrhistogram::Histogram;
use object_store::aws::AmazonS3Builder;
use object_store::path::Path as ObjectPath;
use object_store::{CopyOptions, ObjectStore, ObjectStoreExt};
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder, RowSelection,
    RowSelectionPolicy,
};
use parquet::arrow::async_reader::{ParquetObjectReader, ParquetRecordBatchStreamBuilder};
use parquet::arrow::{ArrowWriter, ProjectionMask};
use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::file::metadata::{PageIndexPolicy, ParquetMetaData};
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use parquet::file::reader::{ChunkReader, Length};
use parquet::schema::types::ColumnPath;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::Serialize;
use sha2::{Digest, Sha256};

#[derive(Parser)]
#[command(name = "bench-parquet")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    Ingest {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, value_enum)]
        profile: WriterProfile,
        #[arg(long)]
        blob_col: Option<String>,
        #[arg(long, default_value_t = false)]
        blob_is_text: bool,
        #[arg(long, default_value_t = 51200)]
        page_size: usize,
        #[arg(long, default_value_t = 134217728)]
        row_group_bytes: usize,
    },
    Bench {
        #[arg(long)]
        path: String,
        #[arg(long, value_enum)]
        storage: StorageMode,
        #[arg(long, value_enum)]
        mode: ReadMode,
        #[arg(long, value_enum)]
        workload: Workload,
        #[arg(long)]
        column: String,
        #[arg(long, default_value_t = 200)]
        iters: usize,
        #[arg(long, default_value_t = 20)]
        warmup: usize,
        #[arg(long, default_value_t = 20)]
        batch_min: usize,
        #[arg(long, default_value_t = 49)]
        batch_max: usize,
        #[arg(long, default_value_t = 1)]
        concurrency: usize,
        #[arg(long, default_value_t = 64)]
        io_concurrency: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value = "us-west-2")]
        region: String,
        #[arg(long, default_value_t = 65536)]
        slice_bytes: usize,
        #[arg(long, default_value_t = 1)]
        scan_concurrency: usize,
        #[arg(long)]
        label: Option<String>,
    },
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum WriterProfile {
    Default,
    Snappy,
    Zstd,
    Opt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum StorageMode {
    Mem,
    Local,
    S3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum ReadMode {
    Default,
    ZstdOi,
    OptConcurrent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum Workload {
    RandomTake,
    RandomBlob,
    RangeTake,
    ConcurrentRangeTake,
    ConcurrentBlob,
    ScanMeta,
    ScanCol,
    BlobSlice,
}

#[derive(Serialize)]
struct IngestReport {
    engine: String,
    profile: String,
    output: String,
    rows: i64,
    file_size_bytes: u64,
    num_row_groups: usize,
    blob_col: Option<String>,
    blob_page_count: usize,
    avg_blob_page_bytes: f64,
    offset_index_bytes: u64,
    column_index_bytes: u64,
    footer_bytes: u64,
    total_meta_index_bytes: u64,
    write_ms: f64,
}

#[derive(Serialize)]
struct BenchReport {
    engine: String,
    label: String,
    storage: String,
    mode: String,
    workload: String,
    column: String,
    rows_total: usize,
    iters: usize,
    concurrency: usize,
    scan_concurrency: usize,
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    mean_ms: f64,
    wall_ms: f64,
    qps: f64,
    get_requests: u64,
    http_gets_per_query: f64,
    bytes_read: u64,
    wire_bytes_per_query: f64,
    logical_ranges: u64,
    logical_ranges_per_query: f64,
    logical_bytes: u64,
    logical_bytes_per_query: f64,
    payload_bytes: u64,
    payload_bytes_per_query: f64,
    rows_verified: u64,
    read_amplification: f64,
    prefix_iters: usize,
    prefix_sha256: String,
    sha256: String,
}

fn byte_len_at(col: &dyn Array, idx: usize) -> usize {
    if col.is_null(idx) {
        return 0;
    }
    if let Some(a) = col.as_any().downcast_ref::<LargeBinaryArray>() {
        a.value(idx).len()
    } else if let Some(a) = col.as_any().downcast_ref::<BinaryArray>() {
        a.value(idx).len()
    } else if let Some(a) = col.as_any().downcast_ref::<LargeStringArray>() {
        a.value(idx).len()
    } else if let Some(a) = col.as_any().downcast_ref::<StringArray>() {
        a.value(idx).len()
    } else if let Some(a) = col.as_any().downcast_ref::<FixedSizeListArray>() {
        let elem_w: usize = match a.value_type() {
            arrow_schema::DataType::UInt32 | arrow_schema::DataType::Int32 | arrow_schema::DataType::Float32 => 4,
            arrow_schema::DataType::UInt64 | arrow_schema::DataType::Int64 | arrow_schema::DataType::Float64 => 8,
            arrow_schema::DataType::UInt8 | arrow_schema::DataType::Int8 => 1,
            arrow_schema::DataType::UInt16 | arrow_schema::DataType::Int16 => 2,
            _ => 4,
        };
        a.value_length() as usize * elem_w
    } else if col.as_any().downcast_ref::<Int32Array>().is_some()
        || col.as_any().downcast_ref::<UInt32Array>().is_some()
        || col.as_any().downcast_ref::<Float32Array>().is_some()
    {
        4
    } else if col.as_any().downcast_ref::<BooleanArray>().is_some() {
        1
    } else {
        8
    }
}

fn write_mini_batched(
    writer: &mut ArrowWriter<File>,
    batch: &RecordBatch,
    blob_col_idx: Option<usize>,
    page_target: usize,
) -> Result<()> {
    let Some(col_idx) = blob_col_idx else {
        writer.write(batch)?;
        return Ok(());
    };
    let col = batch.column(col_idx);
    let n = batch.num_rows();
    let mut start = 0usize;
    while start < n {
        let mut acc = 0usize;
        let mut end = start;
        while end < n {
            let sz = byte_len_at(col.as_ref(), end).saturating_add(4);
            if end > start && acc + sz > page_target {
                break;
            }
            acc += sz;
            end += 1;
            if acc >= page_target {
                break;
            }
        }
        writer.write(&batch.slice(start, end - start))?;
        start = end;
    }
    Ok(())
}

fn run_ingest(
    input: PathBuf,
    output: PathBuf,
    profile: WriterProfile,
    blob_col: Option<String>,
    blob_is_text: bool,
    page_size: usize,
    row_group_bytes: usize,
) -> Result<()> {
    let t0 = Instant::now();
    let in_file = File::open(&input).with_context(|| format!("open {}", input.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(in_file)?;
    let schema = builder.schema().clone();
    let reader = builder.with_batch_size(4096).build()?;

    let props = match profile {
        WriterProfile::Default => WriterProperties::default(),
        WriterProfile::Snappy => WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .set_offset_index_disabled(false)
            .build(),
        WriterProfile::Zstd => WriterProperties::builder()
            .set_compression(Compression::ZSTD(ZstdLevel::default()))
            .set_offset_index_disabled(false)
            .build(),
        WriterProfile::Opt => {
            let mut b = WriterProperties::builder()
                .set_compression(Compression::ZSTD(ZstdLevel::default()))
                .set_data_page_size_limit(page_size)
                .set_write_batch_size(1)
                .set_max_row_group_bytes(Some(row_group_bytes))
                .set_offset_index_disabled(false);
            if let Some(ref col) = blob_col {
                let mut col_paths = vec![ColumnPath::from(col.as_str())];
                if let Ok(field) = schema.field_with_name(col.as_str()) {
                    if let arrow_schema::DataType::FixedSizeList(item_f, _) = field.data_type() {
                        col_paths.push(ColumnPath::from(vec![
                            col.clone(),
                            "list".to_string(),
                            item_f.name().clone(),
                        ]));
                    }
                }
                for col_path in col_paths {
                    b = b
                        .set_column_dictionary_enabled(col_path.clone(), false)
                        .set_column_statistics_enabled(col_path.clone(), EnabledStatistics::None);
                    if blob_is_text {
                        b = b.set_column_compression(
                            col_path,
                            Compression::ZSTD(ZstdLevel::default()),
                        );
                    } else {
                        b = b
                            .set_column_compression(col_path.clone(), Compression::UNCOMPRESSED)
                            .set_column_encoding(col_path, Encoding::PLAIN);
                    }
                }
            }
            b.build()
        }
    };

    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let out_file = File::create(&output)?;
    let mut writer = ArrowWriter::try_new(out_file, schema.clone(), Some(props))?;

    let blob_col_idx = blob_col.as_deref().and_then(|c| schema.index_of(c).ok());
    for batch in reader {
        let batch = batch?;
        if matches!(profile, WriterProfile::Opt) {
            write_mini_batched(&mut writer, &batch, blob_col_idx, page_size)?;
        } else {
            writer.write(&batch)?;
        }
    }
    writer.close()?;
    let write_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Inspect output file metadata
    let file_size_bytes = std::fs::metadata(&output)?.len();
    let mut inspect_file = File::open(&output)?;
    let mut tail = [0u8; 8];
    inspect_file.seek(SeekFrom::End(-8))?;
    inspect_file.read_exact(&mut tail)?;
    let footer_bytes = u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]) as u64 + 8;

    let meta = ArrowReaderMetadata::load(
        &inspect_file,
        ArrowReaderOptions::new()
            .with_offset_index_policy(PageIndexPolicy::Optional)
            .with_column_index_policy(PageIndexPolicy::Optional),
    )?;
    let pm = meta.metadata();
    let mut offset_index_bytes = 0u64;
    let mut column_index_bytes = 0u64;
    for rg in pm.row_groups() {
        for col in rg.columns() {
            if let Some(l) = col.offset_index_length() {
                offset_index_bytes += l as u64;
            }
            if let Some(l) = col.column_index_length() {
                column_index_bytes += l as u64;
            }
        }
    }
    let mut blob_page_count = 0usize;
    let mut blob_page_bytes_sum = 0u64;
    if let Some(ref bcol) = blob_col {
        let schema_descr = pm.file_metadata().schema_descr();
        let root_fields = schema_descr.root_schema().get_fields();
        let matching_leaves: Vec<usize> = (0..schema_descr.num_columns())
            .filter(|&i| {
                let root_idx = schema_descr.get_column_root_idx(i);
                root_fields[root_idx].name() == bcol.as_str()
            })
            .collect();
        for col_idx in matching_leaves {
            for rg_idx in 0..pm.num_row_groups() {
                if let Some(oi) = pm.page_index_for_row_group(rg_idx).offset_index(col_idx) {
                    for page in oi.page_locations() {
                        blob_page_count += 1;
                        blob_page_bytes_sum += page.compressed_page_size as u64;
                    }
                }
            }
        }
    }
    let avg_blob_page_bytes = if blob_page_count > 0 {
        blob_page_bytes_sum as f64 / blob_page_count as f64
    } else {
        0.0
    };

    let report = IngestReport {
        engine: "parquet-rs-60.2".to_string(),
        profile: format!("{profile:?}").to_lowercase(),
        output: output.display().to_string(),
        rows: pm.file_metadata().num_rows(),
        file_size_bytes,
        num_row_groups: pm.num_row_groups(),
        blob_col,
        blob_page_count,
        avg_blob_page_bytes,
        offset_index_bytes,
        column_index_bytes,
        footer_bytes,
        total_meta_index_bytes: footer_bytes + offset_index_bytes + column_index_bytes,
        write_ms,
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

/// Sparse in-memory ChunkReader backed by pre-fetched byte ranges.
struct SparseChunkReader {
    file_len: u64,
    /// Sorted by start offset: (start, bytes)
    chunks: Arc<Vec<(u64, Bytes)>>,
}

impl Length for SparseChunkReader {
    fn len(&self) -> u64 {
        self.file_len
    }
}

impl ChunkReader for SparseChunkReader {
    type T = std::io::Cursor<Bytes>;

    fn get_read(&self, start: u64) -> parquet::errors::Result<Self::T> {
        let slice = self.get_bytes(start, (self.file_len - start) as usize)?;
        Ok(std::io::Cursor::new(slice))
    }

    fn get_bytes(&self, start: u64, length: usize) -> parquet::errors::Result<Bytes> {
        let end = start + length as u64;
        for (cstart, data) in self.chunks.iter() {
            let cend = *cstart + data.len() as u64;
            if start >= *cstart && end <= cend {
                let rel = (start - *cstart) as usize;
                return Ok(data.slice(rel..rel + length));
            }
        }
        Err(parquet::errors::ParquetError::General(format!(
            "SparseChunkReader missing range {start}..{end}"
        )))
    }
}

/// Counting local file reader for exact byte/request tracking on local disk.
#[derive(Clone)]
struct CountingBytesReader {
    data: Bytes,
    reqs: Arc<AtomicU64>,
    bytes: Arc<AtomicU64>,
}

impl Length for CountingBytesReader {
    fn len(&self) -> u64 {
        self.data.len() as u64
    }
}

impl ChunkReader for CountingBytesReader {
    type T = std::io::Cursor<Bytes>;

    fn get_read(&self, start: u64) -> parquet::errors::Result<Self::T> {
        let len = self.data.len() - start as usize;
        Ok(std::io::Cursor::new(self.get_bytes(start, len)?))
    }

    fn get_bytes(&self, start: u64, length: usize) -> parquet::errors::Result<Bytes> {
        self.reqs.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(length as u64, Ordering::Relaxed);
        Ok(self.data.slice(start as usize..start as usize + length))
    }
}

#[derive(Clone)]
enum Backend {
    Mem {
        data: Bytes,
    },
    Local {
        path: PathBuf,
        file_len: u64,
    },
    S3 {
        store: Arc<dyn ObjectStore>,
        location: ObjectPath,
        file_len: u64,
    },
}

impl Backend {
    fn file_len(&self) -> u64 {
        match self {
            Backend::Mem { data } => data.len() as u64,
            Backend::Local { file_len, .. } => *file_len,
            Backend::S3 { file_len, .. } => *file_len,
        }
    }

    async fn fetch_ranges(
        &self,
        ranges: Vec<Range<u64>>,
        io_concurrency: usize,
        reqs: &AtomicU64,
        bytes: &AtomicU64,
    ) -> Result<Vec<(u64, Bytes)>> {
        match self {
            Backend::Mem { data } => {
                let mut out = Vec::with_capacity(ranges.len());
                for r in ranges {
                    reqs.fetch_add(1, Ordering::Relaxed);
                    bytes.fetch_add(r.end - r.start, Ordering::Relaxed);
                    out.push((r.start, data.slice(r.start as usize..r.end as usize)));
                }
                Ok(out)
            }
            Backend::Local { path, .. } => {
                let mut out = Vec::with_capacity(ranges.len());
                let file = File::open(path)?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::FileExt;
                    for r in ranges {
                        let len = (r.end - r.start) as usize;
                        let mut buf = vec![0u8; len];
                        file.read_exact_at(&mut buf, r.start)?;
                        reqs.fetch_add(1, Ordering::Relaxed);
                        bytes.fetch_add(len as u64, Ordering::Relaxed);
                        out.push((r.start, Bytes::from(buf)));
                    }
                }
                Ok(out)
            }
            Backend::S3 {
                store, location, ..
            } => {
                let mut out: Vec<(u64, Bytes)> = stream::iter(ranges)
                    .map(|r| {
                        let store = store.clone();
                        let location = location.clone();
                        async move {
                            let len = r.end - r.start;
                            let data = store.get_range(&location, r.clone()).await?;
                            Ok::<(u64, u64, Bytes), anyhow::Error>((r.start, len, data))
                        }
                    })
                    .buffer_unordered(io_concurrency)
                    .try_collect::<Vec<_>>()
                    .await?
                    .into_iter()
                    .map(|(start, len, data)| {
                        reqs.fetch_add(1, Ordering::Relaxed);
                        bytes.fetch_add(len, Ordering::Relaxed);
                        (start, data)
                    })
                    .collect();
                out.sort_by_key(|(s, _)| *s);
                Ok(out)
            }
        }
    }
}

fn coalesce_ranges(mut ranges: Vec<Range<u64>>, gap_bytes: u64) -> Vec<Range<u64>> {
    if ranges.is_empty() {
        return ranges;
    }
    ranges.sort_by_key(|r| (r.start, r.end));
    let mut merged: Vec<Range<u64>> = Vec::with_capacity(ranges.len());
    let mut cur = ranges[0].clone();
    for r in ranges.into_iter().skip(1) {
        if r.start <= cur.end.saturating_add(gap_bytes) {
            cur.end = cur.end.max(r.end);
        } else {
            merged.push(cur);
            cur = r;
        }
    }
    merged.push(cur);
    merged
}

fn collect_required_page_ranges(
    pm: &ParquetMetaData,
    rg_starts: &[usize],
    col_indices: &[usize],
    sorted_rows: &[usize],
) -> Result<(Vec<usize>, HashMap<usize, Vec<usize>>, Vec<Range<u64>>)> {
    let mut per_rg: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut touched_rgs: Vec<usize> = Vec::new();
    for &row in sorted_rows {
        let rg_idx = match rg_starts.binary_search(&row) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let in_rg = row - rg_starts[rg_idx];
        let entry = per_rg.entry(rg_idx).or_insert_with(|| {
            touched_rgs.push(rg_idx);
            Vec::new()
        });
        entry.push(in_rg);
    }
    touched_rgs.sort_unstable();

    let mut ranges: Vec<Range<u64>> = Vec::new();
    for &rg_idx in &touched_rgs {
        let local_rows = &per_rg[&rg_idx];
        let rg_meta = pm.row_group(rg_idx);
        let rg_pi = pm.page_index_for_row_group(rg_idx);
        for &col_idx in col_indices {
            let col_meta = rg_meta.column(col_idx);
            if let Some(dict_off) = col_meta.dictionary_page_offset() {
                let data_off = col_meta.data_page_offset();
                if data_off > dict_off {
                    ranges.push(dict_off as u64..data_off as u64);
                }
            }
            let oi = rg_pi
                .offset_index(col_idx)
                .context("OffsetIndex required for opt-concurrent mode")?;
            let pages = oi.page_locations();
            let mut last_page_idx: Option<usize> = None;
            for &local_row in local_rows {
                let local_row_i64 = local_row as i64;
                let p_idx = match pages.binary_search_by_key(&local_row_i64, |p| p.first_row_index)
                {
                    Ok(i) => i,
                    Err(i) => i.saturating_sub(1),
                };
                if last_page_idx != Some(p_idx) {
                    let p = &pages[p_idx];
                    let start = p.offset as u64;
                    let end = start + p.compressed_page_size as u64;
                    ranges.push(start..end);
                    last_page_idx = Some(p_idx);
                }
            }
        }
    }
    let merged = coalesce_ranges(ranges, 0);
    Ok((touched_rgs, per_rg, merged))
}

fn consecutive_ranges(sorted_rows: &[usize]) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    if sorted_rows.is_empty() {
        return out;
    }
    let mut start = sorted_rows[0];
    let mut end = start + 1;
    for &r in &sorted_rows[1..] {
        if r == end {
            end += 1;
        } else {
            out.push(start..end);
            start = r;
            end = r + 1;
        }
    }
    out.push(start..end);
    out
}

/// Batch-boundary-independent, null-aware, full-value streaming verifier.
/// Maintains one SHA-256 hasher per column so any batch sizing yields the
/// bit-for-bit identical digest iff every row, value, null bit, and order match.
struct ColumnVerifier {
    col_hashers: Vec<Sha256>,
    total_rows: u64,
    payload_bytes: u64,
}

impl ColumnVerifier {
    fn new(num_cols: usize) -> Self {
        Self {
            col_hashers: (0..num_cols).map(|_| Sha256::new()).collect(),
            total_rows: 0,
            payload_bytes: 0,
        }
    }

    fn update_batch(&mut self, batch: &RecordBatch, slice_bytes: Option<usize>) -> Result<()> {
        if batch.num_columns() != self.col_hashers.len() {
            bail!(
                "column count mismatch: expected {}, got {}",
                self.col_hashers.len(),
                batch.num_columns()
            );
        }
        self.total_rows += batch.num_rows() as u64;
        for (c_idx, col) in batch.columns().iter().enumerate() {
            self.payload_bytes +=
                hash_col_full(col.as_ref(), slice_bytes, &mut self.col_hashers[c_idx])?;
        }
        Ok(())
    }

    fn update_row(&mut self, batch: &RecordBatch, row_idx: usize, slice_bytes: Option<usize>) -> Result<()> {
        let sliced = batch.slice(row_idx, 1);
        self.update_batch(&sliced, slice_bytes)
    }

    fn finish(self) -> (u64, u64, [u8; 32]) {
        let mut combined = Sha256::new();
        combined.update(self.total_rows.to_le_bytes());
        for h in self.col_hashers {
            let d: [u8; 32] = h.finalize().into();
            combined.update(d);
        }
        let digest: [u8; 32] = combined.finalize().into();
        (self.payload_bytes, self.total_rows, digest)
    }
}

fn batch_payload_bytes(batch: &RecordBatch, _slice_bytes: Option<usize>) -> u64 {
    let mut payload = 0u64;
    for col in batch.columns() {
        if let Some(a) = col.as_any().downcast_ref::<LargeBinaryArray>() {
            for i in 0..a.len() {
                if !a.is_null(i) {
                    payload += a.value(i).len() as u64;
                }
            }
        } else if let Some(a) = col.as_any().downcast_ref::<BinaryArray>() {
            for i in 0..a.len() {
                if !a.is_null(i) {
                    payload += a.value(i).len() as u64;
                }
            }
        } else if let Some(a) = col.as_any().downcast_ref::<StringArray>() {
            for i in 0..a.len() {
                if !a.is_null(i) {
                    payload += a.value(i).len() as u64;
                }
            }
        } else if let Some(a) = col.as_any().downcast_ref::<LargeStringArray>() {
            for i in 0..a.len() {
                if !a.is_null(i) {
                    payload += a.value(i).len() as u64;
                }
            }
        } else if let Some(a) = col.as_any().downcast_ref::<UInt64Array>() {
            payload += (a.len() - a.null_count()) as u64 * 8;
        } else if let Some(a) = col.as_any().downcast_ref::<Int64Array>() {
            payload += (a.len() - a.null_count()) as u64 * 8;
        } else if let Some(a) = col.as_any().downcast_ref::<TimestampMicrosecondArray>() {
            payload += (a.len() - a.null_count()) as u64 * 8;
        } else if let Some(a) = col.as_any().downcast_ref::<Int32Array>() {
            payload += (a.len() - a.null_count()) as u64 * 4;
        } else if let Some(a) = col.as_any().downcast_ref::<UInt32Array>() {
            payload += (a.len() - a.null_count()) as u64 * 4;
        } else if let Some(a) = col.as_any().downcast_ref::<Float64Array>() {
            payload += (a.len() - a.null_count()) as u64 * 8;
        } else if let Some(a) = col.as_any().downcast_ref::<Float32Array>() {
            payload += (a.len() - a.null_count()) as u64 * 4;
        } else if let Some(a) = col.as_any().downcast_ref::<BooleanArray>() {
            payload += (a.len() - a.null_count()) as u64;
        } else if let Some(a) = col.as_any().downcast_ref::<FixedSizeListArray>() {
            let elem_w: u64 = match a.value_type() {
                arrow_schema::DataType::UInt32
                | arrow_schema::DataType::Int32
                | arrow_schema::DataType::Float32 => 4,
                arrow_schema::DataType::UInt64
                | arrow_schema::DataType::Int64
                | arrow_schema::DataType::Float64 => 8,
                arrow_schema::DataType::UInt8 | arrow_schema::DataType::Int8 => 1,
                arrow_schema::DataType::UInt16 | arrow_schema::DataType::Int16 => 2,
                _ => 4,
            };
            payload += (a.len() - a.null_count()) as u64 * a.value_length() as u64 * elem_w;
        }
    }
    payload
}

fn hash_col_full(col: &dyn Array, slice_bytes: Option<usize>, hasher: &mut Sha256) -> Result<u64> {
    let mut payload = 0u64;
    if let Some(a) = col.as_any().downcast_ref::<LargeBinaryArray>() {
        for i in 0..a.len() {
            if a.is_null(i) {
                hasher.update([0u8]);
            } else {
                let v = a.value(i);
                let v = if let Some(s) = slice_bytes {
                    &v[..v.len().min(s)]
                } else {
                    v
                };
                payload += v.len() as u64;
                hasher.update([1u8]);
                hasher.update((v.len() as u64).to_le_bytes());
                hasher.update(v);
            }
        }
    } else if let Some(a) = col.as_any().downcast_ref::<BinaryArray>() {
        for i in 0..a.len() {
            if a.is_null(i) {
                hasher.update([0u8]);
            } else {
                let v = a.value(i);
                let v = if let Some(s) = slice_bytes {
                    &v[..v.len().min(s)]
                } else {
                    v
                };
                payload += v.len() as u64;
                hasher.update([1u8]);
                hasher.update((v.len() as u64).to_le_bytes());
                hasher.update(v);
            }
        }
    } else if let Some(a) = col.as_any().downcast_ref::<StringArray>() {
        for i in 0..a.len() {
            if a.is_null(i) {
                hasher.update([0u8]);
            } else {
                let v = a.value(i).as_bytes();
                payload += v.len() as u64;
                hasher.update([1u8]);
                hasher.update((v.len() as u64).to_le_bytes());
                hasher.update(v);
            }
        }
    } else if let Some(a) = col.as_any().downcast_ref::<LargeStringArray>() {
        for i in 0..a.len() {
            if a.is_null(i) {
                hasher.update([0u8]);
            } else {
                let v = a.value(i).as_bytes();
                payload += v.len() as u64;
                hasher.update([1u8]);
                hasher.update((v.len() as u64).to_le_bytes());
                hasher.update(v);
            }
        }
    } else if let Some(a) = col.as_any().downcast_ref::<UInt64Array>() {
        for i in 0..a.len() {
            if a.is_null(i) {
                hasher.update([0u8]);
            } else {
                payload += 8;
                hasher.update([1u8]);
                hasher.update(a.value(i).to_le_bytes());
            }
        }
    } else if let Some(a) = col.as_any().downcast_ref::<Int64Array>() {
        for i in 0..a.len() {
            if a.is_null(i) {
                hasher.update([0u8]);
            } else {
                payload += 8;
                hasher.update([1u8]);
                hasher.update(a.value(i).to_le_bytes());
            }
        }
    } else if let Some(a) = col.as_any().downcast_ref::<Int32Array>() {
        for i in 0..a.len() {
            if a.is_null(i) {
                hasher.update([0u8]);
            } else {
                payload += 4;
                hasher.update([1u8]);
                hasher.update(a.value(i).to_le_bytes());
            }
        }
    } else if let Some(a) = col.as_any().downcast_ref::<Float64Array>() {
        for i in 0..a.len() {
            if a.is_null(i) {
                hasher.update([0u8]);
            } else {
                payload += 8;
                hasher.update([1u8]);
                hasher.update(a.value(i).to_le_bytes());
            }
        }
    } else if let Some(a) = col.as_any().downcast_ref::<Float32Array>() {
        for i in 0..a.len() {
            if a.is_null(i) {
                hasher.update([0u8]);
            } else {
                payload += 4;
                hasher.update([1u8]);
                hasher.update(a.value(i).to_le_bytes());
            }
        }
    } else if let Some(a) = col.as_any().downcast_ref::<TimestampMicrosecondArray>() {
        for i in 0..a.len() {
            if a.is_null(i) {
                hasher.update([0u8]);
            } else {
                payload += 8;
                hasher.update([1u8]);
                hasher.update(a.value(i).to_le_bytes());
            }
        }
    } else if let Some(a) = col.as_any().downcast_ref::<BooleanArray>() {
        for i in 0..a.len() {
            if a.is_null(i) {
                hasher.update([0u8]);
            } else {
                payload += 1;
                hasher.update([1u8, a.value(i) as u8]);
            }
        }
    } else if let Some(a) = col.as_any().downcast_ref::<UInt32Array>() {
        for i in 0..a.len() {
            if a.is_null(i) {
                hasher.update([0u8]);
            } else {
                payload += 4;
                hasher.update([1u8]);
                hasher.update(a.value(i).to_le_bytes());
            }
        }
    } else if let Some(a) = col.as_any().downcast_ref::<FixedSizeListArray>() {
        let width = a.value_length() as usize;
        for i in 0..a.len() {
            if a.is_null(i) {
                hasher.update([0u8]);
            } else {
                hasher.update([1u8]);
                let elem = a.value(i);
                if let Some(u32_arr) = elem.as_any().downcast_ref::<UInt32Array>() {
                    if u32_arr.null_count() == 0 && cfg!(target_endian = "little") {
                        let vals = u32_arr.values();
                        let bytes = unsafe {
                            std::slice::from_raw_parts(
                                vals.as_ptr() as *const u8,
                                std::mem::size_of_val(vals.as_ref()),
                            )
                        };
                        hasher.update([2u8]);
                        hasher.update((width as u64).to_le_bytes());
                        hasher.update(bytes);
                        payload += bytes.len() as u64;
                    } else {
                        payload += hash_col_full(elem.as_ref(), None, hasher)?;
                    }
                } else if let Some(f32_arr) = elem.as_any().downcast_ref::<Float32Array>() {
                    if f32_arr.null_count() == 0 && cfg!(target_endian = "little") {
                        let vals = f32_arr.values();
                        let bytes = unsafe {
                            std::slice::from_raw_parts(
                                vals.as_ptr() as *const u8,
                                std::mem::size_of_val(vals.as_ref()),
                            )
                        };
                        hasher.update([2u8]);
                        hasher.update((width as u64).to_le_bytes());
                        hasher.update(bytes);
                        payload += bytes.len() as u64;
                    } else {
                        payload += hash_col_full(elem.as_ref(), None, hasher)?;
                    }
                } else {
                    payload += hash_col_full(elem.as_ref(), None, hasher)?;
                }
            }
        }
    } else {
        bail!("unsupported array type in ColumnVerifier: {:?}", col.data_type());
    }
    Ok(payload)
}

/// Counting wrapper around ObjectStore for standard ParquetObjectReader paths.
/// Tracks BOTH physical HTTP GETs/wire bytes (via 1 MiB range coalescing matching
/// object_store::aws::AmazonS3::get_ranges) AND pre-coalescing logical ranges/bytes.
#[derive(Debug)]
struct CountingObjectStore {
    inner: Arc<dyn ObjectStore>,
    reqs: Arc<AtomicU64>,
    bytes: Arc<AtomicU64>,
    logical_reqs: Arc<AtomicU64>,
    logical_bytes: Arc<AtomicU64>,
}

impl std::fmt::Display for CountingObjectStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CountingObjectStore({})", self.inner)
    }
}

#[async_trait::async_trait]
impl ObjectStore for CountingObjectStore {
    async fn put_opts(
        &self,
        location: &ObjectPath,
        payload: object_store::PutPayload,
        opts: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }
    async fn put_multipart_opts(
        &self,
        location: &ObjectPath,
        opts: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }
    async fn get_opts(
        &self,
        location: &ObjectPath,
        options: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        self.reqs.fetch_add(1, Ordering::Relaxed);
        self.logical_reqs.fetch_add(1, Ordering::Relaxed);
        let res = self.inner.get_opts(location, options).await?;
        let len = res.range.end - res.range.start;
        self.bytes.fetch_add(len, Ordering::Relaxed);
        self.logical_bytes.fetch_add(len, Ordering::Relaxed);
        Ok(res)
    }
    async fn get_ranges(
        &self,
        location: &ObjectPath,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        self.logical_reqs
            .fetch_add(ranges.len() as u64, Ordering::Relaxed);
        let tot: u64 = ranges.iter().map(|r| r.end - r.start).sum();
        self.logical_bytes.fetch_add(tot, Ordering::Relaxed);

        // Coalesce ranges with the same 1 MiB gap threshold as AmazonS3::get_ranges
        // and issue concurrent get_range calls so reqs/bytes reflect exact physical GETs & wire bytes.
        let mut order: Vec<usize> = (0..ranges.len()).collect();
        order.sort_by_key(|&i| (ranges[i].start, ranges[i].end));
        let mut spans: Vec<(Range<u64>, Vec<usize>)> = Vec::new();
        for idx in order {
            let r = &ranges[idx];
            if let Some((last_span, idxs)) = spans.last_mut() {
                if r.start <= last_span.end.saturating_add(1024 * 1024) {
                    if r.end > last_span.end {
                        last_span.end = r.end;
                    }
                    idxs.push(idx);
                    continue;
                }
            }
            spans.push((r.clone(), vec![idx]));
        }

        let fetched = futures::future::try_join_all(spans.iter().map(|(span, _)| {
            let inner = self.inner.clone();
            let loc = location.clone();
            let reqs = self.reqs.clone();
            let bytes = self.bytes.clone();
            let span = span.clone();
            async move {
                let len = span.end - span.start;
                reqs.fetch_add(1, Ordering::Relaxed);
                bytes.fetch_add(len, Ordering::Relaxed);
                inner.get_range(&loc, span).await
            }
        }))
        .await?;

        let mut out = vec![Bytes::new(); ranges.len()];
        for ((span, idxs), buf) in spans.into_iter().zip(fetched.into_iter()) {
            for idx in idxs {
                let r = &ranges[idx];
                let rel_start = (r.start - span.start) as usize;
                let rel_end = (r.end - span.start) as usize;
                out[idx] = buf.slice(rel_start..rel_end);
            }
        }
        Ok(out)
    }
    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<'static, object_store::Result<ObjectPath>>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectPath>> {
        self.inner.delete_stream(locations)
    }
    fn list(
        &self,
        prefix: Option<&ObjectPath>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        self.inner.list(prefix)
    }
    async fn list_with_delimiter(
        &self,
        prefix: Option<&ObjectPath>,
    ) -> object_store::Result<object_store::ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }
    async fn copy_opts(
        &self,
        from: &ObjectPath,
        to: &ObjectPath,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

fn parse_s3_url(path: &str) -> Result<(String, ObjectPath)> {
    let url = url::Url::parse(path)?;
    if url.scheme() != "s3" {
        bail!("expected s3:// url, got {path}");
    }
    let bucket = url.host_str().context("missing s3 bucket")?.to_string();
    let key = url.path().trim_start_matches('/');
    Ok((bucket, ObjectPath::from(key)))
}

async fn execute_take_query(
    backend: &Backend,
    metadata: &ArrowReaderMetadata,
    rg_starts: &[usize],
    col_indices: &[usize],
    root_indices: &[usize],
    mode: ReadMode,
    rows: &[usize],
    io_concurrency: usize,
    slice_bytes: Option<usize>,
    reqs: &Arc<AtomicU64>,
    bytes: &Arc<AtomicU64>,
    logical_reqs: &Arc<AtomicU64>,
    logical_bytes: &Arc<AtomicU64>,
) -> Result<(u64, u64, [u8; 32])> {
    let mut sorted = rows.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let proj = ProjectionMask::roots(metadata.parquet_schema(), root_indices.iter().copied());
    let mut verifier = ColumnVerifier::new(root_indices.len());

    match mode {
        ReadMode::OptConcurrent => {
            let (touched_rgs, per_rg, ranges) =
                collect_required_page_ranges(metadata.metadata(), rg_starts, col_indices, &sorted)?;
            logical_reqs.fetch_add(ranges.len() as u64, Ordering::Relaxed);
            logical_bytes.fetch_add(
                ranges.iter().map(|r| r.end - r.start).sum::<u64>(),
                Ordering::Relaxed,
            );
            let chunks = backend
                .fetch_ranges(ranges, io_concurrency, reqs, bytes)
                .await?;
            let sparse = SparseChunkReader {
                file_len: backend.file_len(),
                chunks: Arc::new(chunks),
            };
            let mut total_selected_rg_rows = 0usize;
            let mut sel_ranges: Vec<Range<usize>> = Vec::new();
            for &rg_idx in &touched_rgs {
                let rg_rows = metadata.metadata().row_group(rg_idx).num_rows() as usize;
                for r in consecutive_ranges(&per_rg[&rg_idx]) {
                    sel_ranges.push(
                        (total_selected_rg_rows + r.start)..(total_selected_rg_rows + r.end),
                    );
                }
                total_selected_rg_rows += rg_rows;
            }
            let selection =
                RowSelection::from_consecutive_ranges(sel_ranges.into_iter(), total_selected_rg_rows);
            let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(sparse, metadata.clone())
                .with_row_groups(touched_rgs)
                .with_projection(proj)
                .with_row_selection(selection)
                .with_row_selection_policy(RowSelectionPolicy::Selectors)
                .with_batch_size(sorted.len().max(1))
                .build()?;
            for batch in reader {
                let batch = batch?;
                verifier.update_batch(&batch, slice_bytes)?;
            }
        }
        ReadMode::ZstdOi | ReadMode::Default => {
            let use_selection = mode == ReadMode::ZstdOi;
            let mut per_rg: HashMap<usize, Vec<usize>> = HashMap::new();
            let mut touched_rgs: Vec<usize> = Vec::new();
            for &row in &sorted {
                let rg_idx = match rg_starts.binary_search(&row) {
                    Ok(i) => i,
                    Err(i) => i.saturating_sub(1),
                };
                let in_rg = row - rg_starts[rg_idx];
                let entry = per_rg.entry(rg_idx).or_insert_with(|| {
                    touched_rgs.push(rg_idx);
                    Vec::new()
                });
                entry.push(in_rg);
            }
            touched_rgs.sort_unstable();

            match backend {
                Backend::Mem { data } => {
                    let reader_src = CountingBytesReader {
                        data: data.clone(),
                        reqs: reqs.clone(),
                        bytes: bytes.clone(),
                    };
                    if use_selection {
                        let mut total_rg_rows = 0usize;
                        let mut sel_ranges = Vec::new();
                        for &rg_idx in &touched_rgs {
                            let rg_rows = metadata.metadata().row_group(rg_idx).num_rows() as usize;
                            for r in consecutive_ranges(&per_rg[&rg_idx]) {
                                sel_ranges.push((total_rg_rows + r.start)..(total_rg_rows + r.end));
                            }
                            total_rg_rows += rg_rows;
                        }
                        let selection = RowSelection::from_consecutive_ranges(
                            sel_ranges.into_iter(),
                            total_rg_rows,
                        );
                        let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(
                            reader_src,
                            metadata.clone(),
                        )
                        .with_row_groups(touched_rgs)
                        .with_projection(proj)
                        .with_row_selection(selection)
                        .with_row_selection_policy(RowSelectionPolicy::Selectors)
                        .with_batch_size(sorted.len().max(1))
                        .build()?;
                        for batch in reader {
                            let batch = batch?;
                            verifier.update_batch(&batch, slice_bytes)?;
                        }
                    } else {
                        for &rg_idx in &touched_rgs {
                            let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(
                                reader_src.clone(),
                                metadata.clone(),
                            )
                            .with_row_groups(vec![rg_idx])
                            .with_projection(proj.clone())
                            .with_batch_size(1024)
                            .build()?;
                            let targets = &per_rg[&rg_idx];
                            let mut t_ptr = 0usize;
                            let mut seen = 0usize;
                            for batch in reader {
                                let batch = batch?;
                                let n = batch.num_rows();
                                while t_ptr < targets.len() && targets[t_ptr] < seen + n {
                                    let idx = targets[t_ptr] - seen;
                                    verifier.update_row(&batch, idx, slice_bytes)?;
                                    t_ptr += 1;
                                }
                                seen += n;
                                if t_ptr >= targets.len() {
                                    break;
                                }
                            }
                        }
                    }
                }
                Backend::Local { path, .. } => {
                    if use_selection {
                        let file = File::open(path)?;
                        let mut total_rg_rows = 0usize;
                        let mut sel_ranges = Vec::new();
                        for &rg_idx in &touched_rgs {
                            let rg_rows = metadata.metadata().row_group(rg_idx).num_rows() as usize;
                            for r in consecutive_ranges(&per_rg[&rg_idx]) {
                                sel_ranges.push((total_rg_rows + r.start)..(total_rg_rows + r.end));
                            }
                            total_rg_rows += rg_rows;
                        }
                        let selection = RowSelection::from_consecutive_ranges(
                            sel_ranges.into_iter(),
                            total_rg_rows,
                        );
                        let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(
                            file,
                            metadata.clone(),
                        )
                        .with_row_groups(touched_rgs)
                        .with_projection(proj)
                        .with_row_selection(selection)
                        .with_row_selection_policy(RowSelectionPolicy::Selectors)
                        .with_batch_size(sorted.len().max(1))
                        .build()?;
                        for batch in reader {
                            let batch = batch?;
                            verifier.update_batch(&batch, slice_bytes)?;
                        }
                    } else {
                        for &rg_idx in &touched_rgs {
                            let file = File::open(path)?;
                            let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(
                                file,
                                metadata.clone(),
                            )
                            .with_row_groups(vec![rg_idx])
                            .with_projection(proj.clone())
                            .with_batch_size(1024)
                            .build()?;
                            let targets = &per_rg[&rg_idx];
                            let mut t_ptr = 0usize;
                            let mut seen = 0usize;
                            for batch in reader {
                                let batch = batch?;
                                let n = batch.num_rows();
                                while t_ptr < targets.len() && targets[t_ptr] < seen + n {
                                    let idx = targets[t_ptr] - seen;
                                    verifier.update_row(&batch, idx, slice_bytes)?;
                                    t_ptr += 1;
                                }
                                seen += n;
                                if t_ptr >= targets.len() {
                                    break;
                                }
                            }
                        }
                    }
                }
                Backend::S3 {
                    store,
                    location,
                    file_len,
                } => {
                    let counting: Arc<dyn ObjectStore> = Arc::new(CountingObjectStore {
                        inner: store.clone(),
                        reqs: reqs.clone(),
                        bytes: bytes.clone(),
                        logical_reqs: logical_reqs.clone(),
                        logical_bytes: logical_bytes.clone(),
                    });
                    if use_selection {
                        let obj_reader =
                            ParquetObjectReader::new(counting, location.clone())
                                .with_file_size(*file_len);
                        let mut total_rg_rows = 0usize;
                        let mut sel_ranges = Vec::new();
                        for &rg_idx in &touched_rgs {
                            let rg_rows = metadata.metadata().row_group(rg_idx).num_rows() as usize;
                            for r in consecutive_ranges(&per_rg[&rg_idx]) {
                                sel_ranges.push((total_rg_rows + r.start)..(total_rg_rows + r.end));
                            }
                            total_rg_rows += rg_rows;
                        }
                        let selection = RowSelection::from_consecutive_ranges(
                            sel_ranges.into_iter(),
                            total_rg_rows,
                        );
                        let mut stream = ParquetRecordBatchStreamBuilder::new_with_metadata(
                            obj_reader,
                            metadata.clone(),
                        )
                        .with_row_groups(touched_rgs)
                        .with_projection(proj)
                        .with_row_selection(selection)
                        .with_row_selection_policy(RowSelectionPolicy::Selectors)
                        .with_batch_size(sorted.len().max(1))
                        .build()?;
                        while let Some(batch) = stream.next().await {
                            let batch = batch?;
                            verifier.update_batch(&batch, slice_bytes)?;
                        }
                    } else {
                        for &rg_idx in &touched_rgs {
                            let obj_reader =
                                ParquetObjectReader::new(counting.clone(), location.clone())
                                    .with_file_size(*file_len);
                            let mut stream = ParquetRecordBatchStreamBuilder::new_with_metadata(
                                obj_reader,
                                metadata.clone(),
                            )
                            .with_row_groups(vec![rg_idx])
                            .with_projection(proj.clone())
                            .with_batch_size(1024)
                            .build()?;
                            let targets = &per_rg[&rg_idx];
                            let mut t_ptr = 0usize;
                            let mut seen = 0usize;
                            while let Some(batch) = stream.next().await {
                                let batch = batch?;
                                let n = batch.num_rows();
                                while t_ptr < targets.len() && targets[t_ptr] < seen + n {
                                    let idx = targets[t_ptr] - seen;
                                    verifier.update_row(&batch, idx, slice_bytes)?;
                                    t_ptr += 1;
                                }
                                seen += n;
                                if t_ptr >= targets.len() {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let (p, r, d) = verifier.finish();
    ensure!(
        r == sorted.len() as u64,
        "parquet take row count mismatch: got {r}, expected {}",
        sorted.len()
    );
    Ok((p, r, d))
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Ingest {
            input,
            output,
            profile,
            blob_col,
            blob_is_text,
            page_size,
            row_group_bytes,
        } => run_ingest(
            input,
            output,
            profile,
            blob_col,
            blob_is_text,
            page_size,
            row_group_bytes,
        ),
        Cmd::Bench {
            path,
            storage,
            mode,
            workload,
            column,
            iters,
            warmup,
            batch_min,
            batch_max,
            concurrency,
            io_concurrency,
            seed,
            region,
            slice_bytes,
            scan_concurrency,
            label,
        } => {
            let options = match mode {
                ReadMode::Default => ArrowReaderOptions::new()
                    .with_offset_index_policy(PageIndexPolicy::Skip)
                    .with_column_index_policy(PageIndexPolicy::Skip),
                ReadMode::ZstdOi | ReadMode::OptConcurrent => ArrowReaderOptions::new()
                    .with_offset_index_policy(PageIndexPolicy::Required),
            };

            let (backend, metadata) = match storage {
                StorageMode::Mem => {
                    let raw = std::fs::read(&path)?;
                    let data = Bytes::from(raw);
                    let meta = ArrowReaderMetadata::load(&data, options)?;
                    (Backend::Mem { data }, meta)
                }
                StorageMode::Local => {
                    let p = PathBuf::from(&path);
                    let file_len = std::fs::metadata(&p)?.len();
                    let f = File::open(&p)?;
                    let meta = ArrowReaderMetadata::load(&f, options)?;
                    (Backend::Local { path: p, file_len }, meta)
                }
                StorageMode::S3 => {
                    let (bucket, location) = parse_s3_url(&path)?;
                    let store: Arc<dyn ObjectStore> = Arc::new(
                        AmazonS3Builder::from_env()
                            .with_region(&region)
                            .with_bucket_name(&bucket)
                            .build()?,
                    );
                    let head = store.head(&location).await?;
                    let file_len = head.size;
                    let mut obj_reader =
                        ParquetObjectReader::new(store.clone(), location.clone())
                            .with_file_size(file_len);
                    let meta = ArrowReaderMetadata::load_async(&mut obj_reader, options).await?;
                    (
                        Backend::S3 {
                            store,
                            location,
                            file_len,
                        },
                        meta,
                    )
                }
            };

            let pm = metadata.metadata();
            let total_rows = pm.file_metadata().num_rows() as usize;
            let mut rg_starts = Vec::with_capacity(pm.num_row_groups());
            let mut off = 0usize;
            for rg in pm.row_groups() {
                rg_starts.push(off);
                off += rg.num_rows() as usize;
            }

            let col_names: Vec<String> = column
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let mut root_indices = Vec::new();
            let mut leaf_indices = Vec::new();
            let parquet_schema = pm.file_metadata().schema_descr();
            for cname in &col_names {
                let r_idx = metadata
                    .schema()
                    .index_of(cname)
                    .with_context(|| format!("root column not found: {cname}"))?;
                root_indices.push(r_idx);
                let l_idx = (0..parquet_schema.num_columns())
                    .find(|&i| parquet_schema.column(i).name() == cname.as_str() || parquet_schema.column(i).path().parts().first().map(|s| s.as_str()) == Some(cname.as_str()))
                    .with_context(|| format!("leaf column not found: {cname}"))?;
                leaf_indices.push(l_idx);
            }

            let reqs = Arc::new(AtomicU64::new(0));
            let bytes = Arc::new(AtomicU64::new(0));
            let logical_reqs = Arc::new(AtomicU64::new(0));
            let logical_bytes = Arc::new(AtomicU64::new(0));
            let eff_scan_conc = scan_concurrency.max(1);

            if matches!(workload, Workload::ScanMeta | Workload::ScanCol) {
                let proj = ProjectionMask::roots(
                    metadata.parquet_schema(),
                    root_indices.iter().copied(),
                );
                let num_cols = root_indices.len();
                let run_scan = |r_cnt: Arc<AtomicU64>,
                                b_cnt: Arc<AtomicU64>,
                                lr_cnt: Arc<AtomicU64>,
                                lb_cnt: Arc<AtomicU64>,
                                verify: bool| {
                    let backend = backend.clone();
                    let metadata = metadata.clone();
                    let proj = proj.clone();
                    async move {
                        let mut verifier = if verify {
                            Some(ColumnVerifier::new(num_cols))
                        } else {
                            None
                        };
                        let mut payload = 0u64;
                        let mut rows_seen = 0u64;
                        let num_rgs = metadata.metadata().num_row_groups();
                        match backend {
                            Backend::Mem { data } => {
                                let src = CountingBytesReader {
                                    data,
                                    reqs: r_cnt,
                                    bytes: b_cnt,
                                };
                                let reader =
                                    ParquetRecordBatchReaderBuilder::new_with_metadata(src, metadata)
                                        .with_projection(proj)
                                        .with_batch_size(8192)
                                        .build()?;
                                for batch in reader {
                                    let batch = batch?;
                                    if let Some(ref mut v) = verifier {
                                        v.update_batch(&batch, None)?;
                                    } else {
                                        rows_seen += batch.num_rows() as u64;
                                        payload += batch_payload_bytes(&batch, None);
                                    }
                                }
                            }
                            Backend::Local { path, .. } => {
                                if eff_scan_conc > 1 && num_rgs > 1 {
                                    let mut rg_stream = stream::iter(0..num_rgs)
                                        .map(|rg| {
                                            let path = path.clone();
                                            let meta = metadata.clone();
                                            let proj = proj.clone();
                                            async move {
                                                tokio::task::spawn_blocking(move || {
                                                    let f = File::open(&path)?;
                                                    let reader =
                                                        ParquetRecordBatchReaderBuilder::new_with_metadata(f, meta)
                                                            .with_row_groups(vec![rg])
                                                            .with_projection(proj)
                                                            .with_batch_size(8192)
                                                            .build()?;
                                                    let mut out = Vec::new();
                                                    for b in reader {
                                                        out.push(b?);
                                                    }
                                                    Ok::<Vec<RecordBatch>, anyhow::Error>(out)
                                                })
                                                .await?
                                            }
                                        })
                                        .buffered(eff_scan_conc);
                                    while let Some(batches) = rg_stream.try_next().await? {
                                        for batch in batches {
                                            if let Some(ref mut v) = verifier {
                                                v.update_batch(&batch, None)?;
                                            } else {
                                                rows_seen += batch.num_rows() as u64;
                                                payload += batch_payload_bytes(&batch, None);
                                            }
                                        }
                                    }
                                } else {
                                    let f = File::open(&path)?;
                                    let reader =
                                        ParquetRecordBatchReaderBuilder::new_with_metadata(f, metadata)
                                            .with_projection(proj)
                                            .with_batch_size(8192)
                                            .build()?;
                                    for batch in reader {
                                        let batch = batch?;
                                        if let Some(ref mut v) = verifier {
                                            v.update_batch(&batch, None)?;
                                        } else {
                                            rows_seen += batch.num_rows() as u64;
                                            payload += batch_payload_bytes(&batch, None);
                                        }
                                    }
                                }
                            }
                            Backend::S3 {
                                store,
                                location,
                                file_len,
                            } => {
                                let counting: Arc<dyn ObjectStore> = Arc::new(CountingObjectStore {
                                    inner: store,
                                    reqs: r_cnt,
                                    bytes: b_cnt,
                                    logical_reqs: lr_cnt,
                                    logical_bytes: lb_cnt,
                                });
                                if eff_scan_conc > 1 && num_rgs > 1 {
                                    let mut rg_stream = stream::iter(0..num_rgs)
                                        .map(|rg| {
                                            let counting = counting.clone();
                                            let loc = location.clone();
                                            let meta = metadata.clone();
                                            let proj = proj.clone();
                                            async move {
                                                let obj_reader = ParquetObjectReader::new(
                                                    counting, loc,
                                                )
                                                .with_file_size(file_len);
                                                let mut st =
                                                    ParquetRecordBatchStreamBuilder::new_with_metadata(
                                                        obj_reader, meta,
                                                    )
                                                    .with_row_groups(vec![rg])
                                                    .with_projection(proj)
                                                    .with_batch_size(8192)
                                                    .build()?;
                                                let mut out = Vec::new();
                                                while let Some(b) = st.next().await {
                                                    out.push(b?);
                                                }
                                                Ok::<Vec<RecordBatch>, anyhow::Error>(out)
                                            }
                                        })
                                        .buffered(eff_scan_conc);
                                    while let Some(batches) = rg_stream.try_next().await? {
                                        for batch in batches {
                                            if let Some(ref mut v) = verifier {
                                                v.update_batch(&batch, None)?;
                                            } else {
                                                rows_seen += batch.num_rows() as u64;
                                                payload += batch_payload_bytes(&batch, None);
                                            }
                                        }
                                    }
                                } else {
                                    let obj_reader =
                                        ParquetObjectReader::new(counting, location)
                                            .with_file_size(file_len);
                                    let mut stream =
                                        ParquetRecordBatchStreamBuilder::new_with_metadata(
                                            obj_reader, metadata,
                                        )
                                        .with_projection(proj)
                                        .with_batch_size(8192)
                                        .build()?;
                                    while let Some(batch) = stream.next().await {
                                        let batch = batch?;
                                        if let Some(ref mut v) = verifier {
                                            v.update_batch(&batch, None)?;
                                        } else {
                                            rows_seen += batch.num_rows() as u64;
                                            payload += batch_payload_bytes(&batch, None);
                                        }
                                    }
                                }
                            }
                        }
                        if let Some(v) = verifier {
                            let (p, r, d) = v.finish();
                            ensure!(
                                r == total_rows as u64,
                                "parquet scan row count mismatch: got {r}, expected {total_rows}"
                            );
                            Ok::<(u64, u64, [u8; 32]), anyhow::Error>((p, r, d))
                        } else {
                            ensure!(
                                rows_seen == total_rows as u64,
                                "parquet scan row count mismatch: got {rows_seen}, expected {total_rows}"
                            );
                            Ok((payload, rows_seen, [0u8; 32]))
                        }
                    }
                };
                // Run warmup (first warmup also verifies exact full-value SHA-256 with zero timing overhead)
                let mut verified_rows = 0u64;
                let mut verified_digest = [0u8; 32];
                for w_idx in 0..warmup.max(1) {
                    let (_, r, d) = run_scan(
                        Arc::new(AtomicU64::new(0)),
                        Arc::new(AtomicU64::new(0)),
                        Arc::new(AtomicU64::new(0)),
                        Arc::new(AtomicU64::new(0)),
                        w_idx == 0,
                    )
                    .await?;
                    if w_idx == 0 {
                        verified_rows = r;
                        verified_digest = d;
                    }
                }
                let mut hist = Histogram::<u64>::new(3)?;
                let mut total_payload = 0u64;
                let wall_t0 = Instant::now();
                for _ in 0..iters {
                    let t0 = Instant::now();
                    let (p, _, _) = run_scan(
                        reqs.clone(),
                        bytes.clone(),
                        logical_reqs.clone(),
                        logical_bytes.clone(),
                        false,
                    )
                    .await?;
                    let us = t0.elapsed().as_micros().max(1) as u64;
                    hist.record(us)?;
                    total_payload += p;
                }
                let wall_ms = wall_t0.elapsed().as_secs_f64() * 1000.0;
                let gr = reqs.load(Ordering::Relaxed);
                let br = bytes.load(Ordering::Relaxed);
                let lgr = logical_reqs.load(Ordering::Relaxed);
                let lbr = logical_bytes.load(Ordering::Relaxed);
                let it_f = iters.max(1) as f64;
                let report = BenchReport {
                    engine: "parquet-rs-60.2".to_string(),
                    label: label.unwrap_or_else(|| format!("parquet-{mode:?}")),
                    storage: format!("{storage:?}").to_lowercase(),
                    mode: format!("{mode:?}").to_lowercase(),
                    workload: format!("{workload:?}").to_lowercase(),
                    column,
                    rows_total: total_rows,
                    iters,
                    concurrency: 1,
                    scan_concurrency: eff_scan_conc,
                    p50_ms: hist.value_at_quantile(0.50) as f64 / 1000.0,
                    p95_ms: hist.value_at_quantile(0.95) as f64 / 1000.0,
                    p99_ms: hist.value_at_quantile(0.99) as f64 / 1000.0,
                    mean_ms: hist.mean() / 1000.0,
                    wall_ms,
                    qps: iters as f64 / (wall_ms / 1000.0),
                    get_requests: gr,
                    http_gets_per_query: gr as f64 / it_f,
                    bytes_read: br,
                    wire_bytes_per_query: br as f64 / it_f,
                    logical_ranges: lgr,
                    logical_ranges_per_query: lgr as f64 / it_f,
                    logical_bytes: lbr,
                    logical_bytes_per_query: lbr as f64 / it_f,
                    payload_bytes: total_payload,
                    payload_bytes_per_query: total_payload as f64 / it_f,
                    rows_verified: verified_rows,
                    read_amplification: if total_payload > 0 {
                        br as f64 / total_payload as f64
                    } else {
                        0.0
                    },
                    prefix_iters: 1,
                    prefix_sha256: format!("{:x}", Sha256::digest(verified_digest)),
                    sha256: format!("{:x}", Sha256::digest(verified_digest)),
                };
                println!("{}", serde_json::to_string_pretty(&report)?);
                return Ok(());
            }

            // Build independent warmup and measured query schedules
            let mut warmup_rng = StdRng::seed_from_u64(seed ^ 0x5555_5555_5555_5555);
            let mut measured_rng = StdRng::seed_from_u64(seed);
            let build_queries = |count: usize, rng: &mut StdRng| -> Vec<Vec<usize>> {
                let mut qs = Vec::with_capacity(count);
                for _ in 0..count {
                    match workload {
                        Workload::RandomTake
                        | Workload::RandomBlob
                        | Workload::ConcurrentBlob
                        | Workload::BlobSlice => {
                            qs.push(vec![rng.random_range(0..total_rows)]);
                        }
                        Workload::RangeTake | Workload::ConcurrentRangeTake => {
                            let k = if batch_min == batch_max {
                                batch_min
                            } else {
                                rng.random_range(batch_min..=batch_max)
                            };
                            let mut v = Vec::with_capacity(k);
                            while v.len() < k {
                                let r = rng.random_range(0..total_rows);
                                if !v.contains(&r) {
                                    v.push(r);
                                }
                            }
                            qs.push(v);
                        }
                        _ => unreachable!(),
                    }
                }
                qs
            };
            let warmup_qs = build_queries(warmup, &mut warmup_rng);
            let measured_qs = build_queries(iters, &mut measured_rng);
            let slice_opt = if workload == Workload::BlobSlice {
                Some(slice_bytes)
            } else {
                None
            };

            let dummy_r = Arc::new(AtomicU64::new(0));
            let dummy_b = Arc::new(AtomicU64::new(0));
            let dummy_lr = Arc::new(AtomicU64::new(0));
            let dummy_lb = Arc::new(AtomicU64::new(0));
            let eff_conc = match workload {
                Workload::ConcurrentRangeTake | Workload::ConcurrentBlob => concurrency.max(1),
                _ => 1,
            };
            if eff_conc == 1 {
                for q in &warmup_qs {
                    let _ = execute_take_query(
                        &backend, &metadata, &rg_starts, &leaf_indices, &root_indices,
                        mode, q, io_concurrency, slice_opt,
                        &dummy_r, &dummy_b, &dummy_lr, &dummy_lb,
                    ).await?;
                }
            } else {
                let _: Vec<_> = stream::iter(warmup_qs.iter())
                    .map(|q| execute_take_query(
                        &backend, &metadata, &rg_starts, &leaf_indices, &root_indices,
                        mode, q, io_concurrency, slice_opt,
                        &dummy_r, &dummy_b, &dummy_lr, &dummy_lb,
                    ))
                    .buffer_unordered(eff_conc)
                    .try_collect()
                    .await?;
            }

            let prefix_iters = iters.min(20);
            let mut hist = Histogram::<u64>::new(3)?;
            let mut final_hasher = Sha256::new();
            let mut prefix_hasher = Sha256::new();
            let mut total_payload = 0u64;
            let mut total_rows_verified = 0u64;
            let wall_t0 = Instant::now();

            if eff_conc == 1 {
                for (idx, q) in measured_qs.iter().enumerate() {
                    let t0 = Instant::now();
                    let (p, rows_v, d) = execute_take_query(
                        &backend,
                        &metadata,
                        &rg_starts,
                        &leaf_indices,
                        &root_indices,
                        mode,
                        q,
                        io_concurrency,
                        slice_opt,
                        &reqs,
                        &bytes,
                        &logical_reqs,
                        &logical_bytes,
                    )
                    .await?;
                    let us = t0.elapsed().as_micros().max(1) as u64;
                    hist.record(us)?;
                    total_payload += p;
                    total_rows_verified += rows_v;
                    final_hasher.update(d);
                    if idx < prefix_iters {
                        prefix_hasher.update(d);
                    }
                }
            } else {
                let results: Vec<(usize, u64, u64, u64, [u8; 32])> =
                    stream::iter(measured_qs.into_iter().enumerate())
                        .map(|(idx, q)| {
                            let backend = backend.clone();
                            let metadata = metadata.clone();
                            let rg_starts = rg_starts.clone();
                            let leaf_indices = leaf_indices.clone();
                            let root_indices = root_indices.clone();
                            let reqs = reqs.clone();
                            let bytes = bytes.clone();
                            let logical_reqs = logical_reqs.clone();
                            let logical_bytes = logical_bytes.clone();
                            async move {
                                let t0 = Instant::now();
                                let (p, rows_v, d) = execute_take_query(
                                    &backend,
                                    &metadata,
                                    &rg_starts,
                                    &leaf_indices,
                                    &root_indices,
                                    mode,
                                    &q,
                                    io_concurrency,
                                    slice_opt,
                                    &reqs,
                                    &bytes,
                                    &logical_reqs,
                                    &logical_bytes,
                                )
                                .await?;
                                let us = t0.elapsed().as_micros().max(1) as u64;
                                Ok::<_, anyhow::Error>((idx, us, p, rows_v, d))
                            }
                        })
                        .buffer_unordered(eff_conc)
                        .try_collect()
                        .await?;
                let mut sorted_res = results;
                sorted_res.sort_by_key(|(idx, _, _, _, _)| *idx);
                for (idx, us, p, rows_v, d) in sorted_res {
                    hist.record(us)?;
                    total_payload += p;
                    total_rows_verified += rows_v;
                    final_hasher.update(d);
                    if idx < prefix_iters {
                        prefix_hasher.update(d);
                    }
                }
            }

            let wall_ms = wall_t0.elapsed().as_secs_f64() * 1000.0;
            let gr = reqs.load(Ordering::Relaxed);
            let br = bytes.load(Ordering::Relaxed);
            let lgr = logical_reqs.load(Ordering::Relaxed);
            let lbr = logical_bytes.load(Ordering::Relaxed);
            let it_f = iters.max(1) as f64;
            let report = BenchReport {
                engine: "parquet-rs-60.2".to_string(),
                label: label.unwrap_or_else(|| format!("parquet-{mode:?}")),
                storage: format!("{storage:?}").to_lowercase(),
                mode: format!("{mode:?}").to_lowercase(),
                workload: format!("{workload:?}").to_lowercase(),
                column,
                rows_total: total_rows,
                iters,
                concurrency: eff_conc,
                scan_concurrency: 1,
                p50_ms: hist.value_at_quantile(0.50) as f64 / 1000.0,
                p95_ms: hist.value_at_quantile(0.95) as f64 / 1000.0,
                p99_ms: hist.value_at_quantile(0.99) as f64 / 1000.0,
                mean_ms: hist.mean() / 1000.0,
                wall_ms,
                qps: iters as f64 / (wall_ms / 1000.0),
                get_requests: gr,
                http_gets_per_query: gr as f64 / it_f,
                bytes_read: br,
                wire_bytes_per_query: br as f64 / it_f,
                logical_ranges: lgr,
                logical_ranges_per_query: lgr as f64 / it_f,
                logical_bytes: lbr,
                logical_bytes_per_query: lbr as f64 / it_f,
                payload_bytes: total_payload,
                payload_bytes_per_query: total_payload as f64 / it_f,
                rows_verified: total_rows_verified,
                read_amplification: if total_payload > 0 {
                    br as f64 / total_payload as f64
                } else {
                    0.0
                },
                prefix_iters,
                prefix_sha256: format!("{:x}", prefix_hasher.finalize()),
                sha256: format!("{:x}", final_hasher.finalize()),
            };
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
    }
}
