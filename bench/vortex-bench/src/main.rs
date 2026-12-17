use std::fs::File;
use std::io::Read;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use arrow_array::{
    Array, BinaryArray, BinaryViewArray, BooleanArray, FixedSizeListArray, Float32Array,
    Float64Array, Int32Array, Int64Array, LargeBinaryArray, LargeStringArray, RecordBatch,
    StringArray, StringViewArray, TimestampMicrosecondArray, UInt32Array, UInt64Array, make_array,
};
use arrow_buffer::{BooleanBuffer, Buffer as ArrowBuffer, NullBuffer};
use arrow_data::{ArrayData, ArrayDataBuilder};
use clap::{Parser, Subcommand, ValueEnum};
use futures::future::BoxFuture;
use futures::stream::{self, StreamExt, TryStreamExt};
use hdrhistogram::Histogram;
use object_store::aws::AmazonS3Builder;
use object_store::path::Path as ObjectPath;
use object_store::{ObjectStore, ObjectStoreExt};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;
use vortex::{
    VortexSessionDefault,
    array::{buffer::BufferHandle, memory::MemorySessionExt, stream::ArrayStreamAdapter},
    arrow::ArrowSessionExt,
    buffer::{Alignment, Buffer},
    compressor::BtrBlocksCompressorBuilder,
    dtype::FieldPath,
    error::VortexResult,
    expr::{root, select},
    file::{OpenOptionsSessionExt, WriteOptionsSessionExt, WriteStrategyBuilder},
    io::{
        CoalesceConfig, IoBuf, ReadAtRequest, ReadAtStream, VortexReadAt, VortexWrite,
        object_store::{ObjectStoreReadAt, ObjectStoreWrite},
        session::RuntimeSessionExt,
        std_file::FileReadAt,
    },
    scan::strict_sorted_buffer::StrictSortedBuffer,
    session::VortexSession,
};

const LOCAL_WRITE_BUFFER_BYTES: usize = 256 * 1024;

#[derive(Parser)]
#[command(name = "vortex-track-b-bench")]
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
        output: String,
        #[arg(long, value_enum, default_value = "default")]
        profile: WriteProfile,
        #[arg(long)]
        blob_col: Option<String>,
        #[arg(long)]
        row_block_size: Option<usize>,
        #[arg(long)]
        data_block_target_bytes: Option<u64>,
        #[arg(long, default_value_t = false)]
        no_data_block_target: bool,
        #[arg(long, default_value = "us-west-2")]
        region: String,
        #[arg(long, default_value_t = 4096)]
        read_batch_size: usize,
    },
    Bench {
        #[arg(long)]
        path: String,
        #[arg(long, value_enum, default_value = "s3")]
        storage: StorageMode,
        #[arg(long, value_enum, default_value = "default")]
        coalesce: CoalesceMode,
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
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value = "us-west-2")]
        region: String,
        #[arg(long, default_value_t = 65536)]
        slice_bytes: usize,
        #[arg(long)]
        label: Option<String>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum WriteProfile {
    Default,
    Compact,
    Ra,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum StorageMode {
    Local,
    S3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum CoalesceMode {
    Default,
    ZeroGap,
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

struct BufferedTokioFileWrite(tokio::io::BufWriter<tokio::fs::File>);

impl BufferedTokioFileWrite {
    fn new(file: tokio::fs::File) -> Self {
        Self(tokio::io::BufWriter::with_capacity(
            LOCAL_WRITE_BUFFER_BYTES,
            file,
        ))
    }

    async fn flush_and_sync(mut self) -> std::io::Result<()> {
        self.0.flush().await?;
        self.0.into_inner().sync_all().await
    }
}

impl VortexWrite for BufferedTokioFileWrite {
    async fn write_all<B: IoBuf>(&mut self, buffer: B) -> std::io::Result<B> {
        AsyncWriteExt::write_all(&mut self.0, buffer.as_slice()).await?;
        Ok(buffer)
    }

    async fn flush(&mut self) -> std::io::Result<()> {
        AsyncWriteExt::flush(&mut self.0).await
    }

    async fn shutdown(&mut self) -> std::io::Result<()> {
        AsyncWriteExt::shutdown(&mut self.0).await
    }
}

#[derive(Default)]
struct IoCounters {
    submitted_range_bytes: AtomicU64,
    submitted_read_ranges: AtomicU64,
    size_calls: AtomicU64,
}

impl IoCounters {
    fn reset(&self) {
        self.submitted_range_bytes.store(0, Ordering::Relaxed);
        self.submitted_read_ranges.store(0, Ordering::Relaxed);
        self.size_calls.store(0, Ordering::Relaxed);
    }

    fn snapshot(&self) -> (u64, u64, u64) {
        (
            self.submitted_read_ranges.load(Ordering::Relaxed),
            self.submitted_range_bytes.load(Ordering::Relaxed),
            self.size_calls.load(Ordering::Relaxed),
        )
    }
}

struct CountingReadAt<R: VortexReadAt> {
    inner: R,
    coalesce_override: Option<CoalesceConfig>,
    counters: Arc<IoCounters>,
}

impl<R: VortexReadAt> CountingReadAt<R> {
    fn new(
        inner: R,
        coalesce_override: Option<CoalesceConfig>,
        counters: Arc<IoCounters>,
    ) -> Self {
        Self {
            inner,
            coalesce_override,
            counters,
        }
    }
}

impl<R: VortexReadAt> VortexReadAt for CountingReadAt<R> {
    fn uri(&self) -> Option<&Arc<str>> {
        self.inner.uri()
    }

    fn coalesce_config(&self) -> Option<CoalesceConfig> {
        self.coalesce_override
            .or_else(|| self.inner.coalesce_config())
    }

    fn concurrency(&self) -> usize {
        self.inner.concurrency()
    }

    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        self.counters.size_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.size()
    }

    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        self.counters
            .submitted_range_bytes
            .fetch_add(length as u64, Ordering::Relaxed);
        self.counters
            .submitted_read_ranges
            .fetch_add(1, Ordering::Relaxed);
        self.inner.read_at(offset, length, alignment)
    }

    fn read_ranges(&self, requests: Arc<[ReadAtRequest]>) -> ReadAtStream {
        let total_bytes: u64 = requests.iter().map(|r| r.length as u64).sum();
        let count = requests.len() as u64;
        self.counters
            .submitted_range_bytes
            .fetch_add(total_bytes, Ordering::Relaxed);
        self.counters
            .submitted_read_ranges
            .fetch_add(count, Ordering::Relaxed);
        self.inner.read_ranges(requests)
    }
}

fn coalesce_override(mode: CoalesceMode, is_s3: bool) -> Option<CoalesceConfig> {
    match mode {
        CoalesceMode::Default => None,
        CoalesceMode::ZeroGap => {
            if is_s3 {
                Some(CoalesceConfig::new(0, 16 << 20))
            } else {
                Some(CoalesceConfig::new(0, 4 << 20))
            }
        }
    }
}

fn peak_rss_kib() -> i64 {
    let mut value = std::mem::MaybeUninit::<libc::rusage>::uninit();
    unsafe {
        assert_eq!(libc::getrusage(libc::RUSAGE_SELF, value.as_mut_ptr()), 0);
        value.assume_init().ru_maxrss
    }
}

fn current_binary_sha256() -> Result<String> {
    let exe = std::env::current_exe().context("locate current_exe")?;
    let mut file = File::open(&exe).with_context(|| format!("open {}", exe.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn deep_copy_buffer(buffer: &ArrowBuffer) -> ArrowBuffer {
    ArrowBuffer::from(buffer.as_slice())
}

fn deep_copy_nulls(nulls: Option<&NullBuffer>) -> Option<NullBuffer> {
    let nulls = nulls?;
    let bit_buffer = deep_copy_buffer(nulls.inner().inner());
    // SAFETY: `bit_buffer` reproduces the exact slice and length of the source
    // validity buffer, preserving offset, len, and null_count invariants.
    Some(unsafe {
        NullBuffer::new_unchecked(
            BooleanBuffer::new(bit_buffer, nulls.offset(), nulls.len()),
            nulls.null_count(),
        )
    })
}

fn deep_copy_array_data(data: &ArrayData) -> ArrayData {
    let data_type = data.data_type().clone();
    let len = data.len();
    let nulls = deep_copy_nulls(data.nulls());
    let offset = data.offset();
    let buffers = data.buffers().iter().map(deep_copy_buffer).collect::<Vec<_>>();
    let child_data = data
        .child_data()
        .iter()
        .map(deep_copy_array_data)
        .collect::<Vec<_>>();
    // SAFETY: Reproduces validated source `ArrayData` structure with detached buffers.
    unsafe {
        ArrayDataBuilder::new(data_type)
            .len(len)
            .nulls(nulls)
            .offset(offset)
            .buffers(buffers)
            .child_data(child_data)
            .build_unchecked()
    }
}

fn deep_copy_batch(batch: &RecordBatch) -> Result<RecordBatch> {
    let arrays = batch
        .columns()
        .iter()
        .map(|array| make_array(deep_copy_array_data(&array.to_data())))
        .collect::<Vec<_>>();
    Ok(RecordBatch::try_new(batch.schema(), arrays)?)
}

fn parse_s3_uri(uri: &str, region: &str) -> Result<(Arc<dyn ObjectStore>, ObjectPath)> {
    let rest = uri
        .strip_prefix("s3://")
        .context("s3 URI must start with s3://")?;
    let (bucket, key) = rest
        .split_once('/')
        .context("s3 URI must be s3://bucket/key")?;
    let s3 = AmazonS3Builder::from_env()
        .with_bucket_name(bucket)
        .with_region(region)
        .build()
        .context("build AmazonS3")?;
    Ok((Arc::new(s3), ObjectPath::from(key)))
}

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

fn batch_payload_bytes(batch: &RecordBatch) -> u64 {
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
        } else if let Some(a) = col.as_any().downcast_ref::<BinaryViewArray>() {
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
        } else if let Some(a) = col.as_any().downcast_ref::<StringViewArray>() {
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
    } else if let Some(a) = col.as_any().downcast_ref::<BinaryViewArray>() {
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
    } else if let Some(a) = col.as_any().downcast_ref::<StringViewArray>() {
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
    } else if let Some(a) = col.as_any().downcast_ref::<FixedSizeListArray>() {
        // Fast, exact, batch-boundary-independent hashing for FixedSizeList<UInt32> / <Float32>.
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
        bail!(
            "unsupported array type in ColumnVerifier: {:?}",
            col.data_type()
        );
    }
    Ok(payload)
}

fn build_queries(
    workload: Workload,
    total_rows: usize,
    batch_min: usize,
    batch_max: usize,
    count: usize,
    rng: &mut StdRng,
) -> Vec<Vec<usize>> {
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
            Workload::ScanMeta | Workload::ScanCol => {}
        }
    }
    qs
}

#[derive(Serialize)]
struct IngestReport {
    engine: String,
    profile: String,
    variant_config: Value,
    output: String,
    rows: usize,
    encoded_bytes: u64,
    write_ms: f64,
    build_profile: &'static str,
    build_profile_dir: &'static str,
    build_opt_level: &'static str,
    build_debug: &'static str,
    rustc_version: &'static str,
    binary_sha256: String,
    harness_git_sha: &'static str,
    vortex_locked_version: &'static str,
    vortex_locked_source: &'static str,
    arrow_locked_version: &'static str,
    object_store_locked_version: &'static str,
}

#[derive(Serialize)]
struct BenchReport {
    engine: String,
    label: String,
    storage: String,
    coalesce: String,
    workload: String,
    column: String,
    rows_total: usize,
    iters: usize,
    warmup: usize,
    concurrency: usize,
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    mean_ms: f64,
    wall_ms: f64,
    qps: f64,
    submitted_read_ranges: u64,
    submitted_ranges_per_query: f64,
    submitted_range_bytes: u64,
    submitted_bytes_per_query: f64,
    size_calls: u64,
    io_metric_scope: &'static str,
    payload_bytes: u64,
    payload_bytes_per_query: f64,
    rows_verified: u64,
    read_amplification: f64,
    process_peak_rss_kib: i64,
    prefix_iters: usize,
    prefix_sha256: String,
    sha256: String,
    build_profile: &'static str,
    build_profile_dir: &'static str,
    build_opt_level: &'static str,
    build_debug: &'static str,
    rustc_version: &'static str,
    binary_sha256: String,
    harness_git_sha: &'static str,
    vortex_locked_version: &'static str,
    vortex_locked_source: &'static str,
    arrow_locked_version: &'static str,
    object_store_locked_version: &'static str,
}

async fn run_ingest(
    input: PathBuf,
    output: String,
    profile: WriteProfile,
    blob_col: Option<String>,
    row_block_size: Option<usize>,
    data_block_target_bytes: Option<u64>,
    no_data_block_target: bool,
    region: String,
    read_batch_size: usize,
) -> Result<()> {
    let binary_sha256 = current_binary_sha256()?;
    let in_file = File::open(&input).with_context(|| format!("open {}", input.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(in_file)?;
    let schema = builder.schema().clone();
    let total_rows = builder.metadata().file_metadata().num_rows() as usize;
    let pq_reader = builder.with_batch_size(read_batch_size).build()?;

    let session = VortexSession::default().with_tokio();
    let dtype = session.arrow().from_arrow_schema(schema.as_ref())?;

    let mut write_opts = session.write_options();
    match profile {
        WriteProfile::Default => {
            ensure!(
                blob_col.is_none()
                    && row_block_size.is_none()
                    && data_block_target_bytes.is_none()
                    && !no_data_block_target,
                "RA options are only valid with --profile ra"
            );
        }
        WriteProfile::Compact => {
            ensure!(
                blob_col.is_none()
                    && row_block_size.is_none()
                    && data_block_target_bytes.is_none()
                    && !no_data_block_target,
                "RA options are only valid with --profile ra"
            );
            let strategy = WriteStrategyBuilder::from_session(&session)
                .with_btrblocks_builder(
                    BtrBlocksCompressorBuilder::from_session(&session).with_compact(),
                )
                .build();
            write_opts = write_opts.with_strategy(strategy);
        }
        WriteProfile::Ra => {
            ensure!(
                !(no_data_block_target && data_block_target_bytes.is_some()),
                "--no-data-block-target and --data-block-target-bytes are mutually exclusive"
            );
            let mut ra_builder = WriteStrategyBuilder::from_session(&session);
            if let Some(rbs) = row_block_size {
                ra_builder = ra_builder.with_row_block_size(rbs);
            }
            if no_data_block_target {
                ra_builder = ra_builder.with_data_block_target_bytes(None);
            } else if let Some(target_bytes) = data_block_target_bytes {
                ra_builder = ra_builder.with_data_block_target_bytes(Some(target_bytes));
            }
            let strategy = if let Some(ref col_name) = blob_col {
                // Validate field exists in schema and apply RA layout specifically to the
                // target payload column while preserving fast 8192-row blocks for metadata.
                let _ = schema
                    .index_of(col_name)
                    .with_context(|| format!("--blob-col {col_name:?} not found in schema"))?;
                WriteStrategyBuilder::from_session(&session)
                    .with_field_writer(FieldPath::from_name(col_name.clone()), ra_builder.build())
                    .build()
            } else {
                ra_builder.build()
            };
            write_opts = write_opts.with_strategy(strategy);
        }
    }

    // Stream RecordBatches from canonical Parquet via a bounded channel so multi-GB
    // datasets (e.g., 6.3 GB LAION-100K) do not require loading the entire file into RAM.
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<RecordBatch>>(4);
    let reader_task = tokio::task::spawn_blocking(move || {
        for batch_res in pq_reader {
            let send_res = match batch_res {
                Ok(b) => deep_copy_batch(&b),
                Err(e) => Err(e.into()),
            };
            if tx.blocking_send(send_res).is_err() {
                break;
            }
        }
    });

    let session_for_stream = session.clone();
    let batch_stream = stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    })
    .map(move |batch_res| {
        let batch = batch_res.map_err(|e| vortex::error::vortex_err!("{e:#}"))?;
        let s = batch.schema();
        session_for_stream
            .arrow()
            .from_arrow_record_batch(batch, s.as_ref())
    });
    let array_stream = ArrayStreamAdapter::new(dtype, batch_stream);

    let t0 = Instant::now();
    let encoded_bytes = if output.starts_with("s3://") {
        let (store, key) = parse_s3_uri(&output, &region)?;
        let mut writer = ObjectStoreWrite::new(Arc::clone(&store), &key).await?;
        let summary = write_opts.write(&mut writer, array_stream).await?;
        writer.shutdown().await?;
        let stored = store.head(&key).await?.size;
        ensure!(
            stored == summary.size(),
            "written size {} != stored S3 size {}",
            summary.size(),
            stored
        );
        stored
    } else {
        let out_path = PathBuf::from(&output);
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let file = tokio::fs::File::create(&out_path).await?;
        let mut writer = BufferedTokioFileWrite::new(file);
        let summary = write_opts.write(&mut writer, array_stream).await?;
        writer.flush_and_sync().await?;
        let stored = std::fs::metadata(&out_path)?.len();
        ensure!(
            stored == summary.size(),
            "written size {} != stored local size {}",
            summary.size(),
            stored
        );
        stored
    };
    let write_ms = t0.elapsed().as_secs_f64() * 1000.0;
    reader_task.await.context("parquet reader thread")?;

    let vcfg = json!({
        "profile": format!("{profile:?}").to_lowercase(),
        "blob_col": blob_col,
        "target_row_block_size": row_block_size.unwrap_or(8192),
        "target_data_block_bytes": if no_data_block_target { Value::Null } else { json!(data_block_target_bytes.unwrap_or(1024 * 1024)) },
        "compact": matches!(profile, WriteProfile::Compact),
    });
    let report = IngestReport {
        engine: "vortex-0.97.0".to_string(),
        profile: format!("{profile:?}").to_lowercase(),
        variant_config: vcfg,
        output,
        rows: total_rows,
        encoded_bytes,
        write_ms,
        build_profile: env!("BUILD_PROFILE"),
        build_profile_dir: env!("BUILD_PROFILE_DIR"),
        build_opt_level: env!("BUILD_OPT_LEVEL"),
        build_debug: env!("BUILD_DEBUG"),
        rustc_version: env!("RUSTC_VERSION"),
        binary_sha256,
        harness_git_sha: env!("HARNESS_GIT_SHA"),
        vortex_locked_version: env!("VORTEX_LOCKED_VERSION"),
        vortex_locked_source: env!("VORTEX_LOCKED_SOURCE"),
        arrow_locked_version: env!("ARROW_LOCKED_VERSION"),
        object_store_locked_version: env!("OBJECT_STORE_LOCKED_VERSION"),
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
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
            row_block_size,
            data_block_target_bytes,
            no_data_block_target,
            region,
            read_batch_size,
        } => {
            run_ingest(
                input,
                output,
                profile,
                blob_col,
                row_block_size,
                data_block_target_bytes,
                no_data_block_target,
                region,
                read_batch_size,
            )
            .await
        }
        Cmd::Bench {
            path,
            storage,
            coalesce,
            workload,
            column,
            iters,
            warmup,
            batch_min,
            batch_max,
            concurrency,
            seed,
            region,
            slice_bytes,
            label,
        } => {
            let binary_sha256 = current_binary_sha256()?;
            let col_names: Vec<String> = column
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            ensure!(!col_names.is_empty(), "at least one column required");

            let session = VortexSession::default().with_tokio();
            let counters = Arc::new(IoCounters::default());
            let is_s3 = matches!(storage, StorageMode::S3);
            let cc_override = coalesce_override(coalesce, is_s3);

            // Open VortexFile ONCE before warmup + measured queries, matching
            // `Dataset::open` in bench-lance and `ArrowReaderMetadata` in bench-parquet.
            let handle = session.handle();
            let allocator = session.allocator();
            let file = Arc::new(match storage {
                StorageMode::Local => {
                    let raw = FileReadAt::open_with_allocator(&path, handle, allocator)?;
                    let source: Arc<dyn VortexReadAt> = Arc::new(CountingReadAt::new(
                        raw,
                        cc_override,
                        Arc::clone(&counters),
                    ));
                    session.open_options().open(source).await?
                }
                StorageMode::S3 => {
                    let (store, key) = parse_s3_uri(&path, &region)?;
                    let mut raw =
                        ObjectStoreReadAt::new_with_allocator(store, key, handle, allocator);
                    if let Some(cc) = cc_override {
                        raw = raw.with_coalesce_config(cc);
                    }
                    let source: Arc<dyn VortexReadAt> = Arc::new(CountingReadAt::new(
                        raw,
                        cc_override,
                        Arc::clone(&counters),
                    ));
                    session.open_options().open(source).await?
                }
            });

            let total_rows = file.row_count() as usize;
            let full_arrow_schema = Arc::new(session.arrow().to_arrow_schema(file.dtype())?);
            let col_indices: Vec<usize> = col_names
                .iter()
                .map(|c| full_arrow_schema.index_of(c))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let target_schema = Arc::new(full_arrow_schema.project(&col_indices)?);
            let is_full_scan_in_order = col_indices.len() == full_arrow_schema.fields().len()
                && col_indices.iter().enumerate().all(|(i, &idx)| i == idx);
            let proj_expr = if is_full_scan_in_order {
                None
            } else {
                let col_refs: Vec<&str> = col_names.iter().map(String::as_str).collect();
                Some(
                    select(col_refs, root())
                        .bind(file.dtype())?
                        .optimize_recursive()?,
                )
            };

            if matches!(workload, Workload::ScanMeta | Workload::ScanCol) {
                let num_cols = col_names.len();
                let run_scan = |verify: bool| {
                    let file = Arc::clone(&file);
                    let proj_expr = proj_expr.clone();
                    let target_schema = Arc::clone(&target_schema);
                    async move {
                        let mut scan = file.scan()?;
                        if let Some(expr) = proj_expr {
                            scan = scan.with_projection(expr);
                        }
                        let mut st = scan.into_record_batch_stream(target_schema)?;
                        let mut verifier = if verify {
                            Some(ColumnVerifier::new(num_cols))
                        } else {
                            None
                        };
                        let mut payload = 0u64;
                        let mut rows_seen = 0u64;
                        while let Some(batch) = st.next().await {
                            let batch = batch?;
                            if let Some(ref mut v) = verifier {
                                v.update_batch(&batch, None)?;
                            } else {
                                rows_seen += batch.num_rows() as u64;
                                payload += batch_payload_bytes(&batch);
                            }
                        }
                        if let Some(v) = verifier {
                            let (p, r, d) = v.finish();
                            ensure!(
                                r == total_rows as u64,
                                "scan row count mismatch: got {r}, expected {total_rows}"
                            );
                            Ok::<(u64, u64, [u8; 32]), anyhow::Error>((p, r, d))
                        } else {
                            ensure!(
                                rows_seen == total_rows as u64,
                                "scan row count mismatch: got {rows_seen}, expected {total_rows}"
                            );
                            Ok((payload, rows_seen, [0u8; 32]))
                        }
                    }
                };

                let mut verified_rows = 0u64;
                let mut verified_digest = [0u8; 32];
                for w_idx in 0..warmup.max(1) {
                    let (_, r, d) = run_scan(w_idx == 0).await?;
                    if w_idx == 0 {
                        verified_rows = r;
                        verified_digest = d;
                    }
                }
                counters.reset();
                let mut hist = Histogram::<u64>::new(3)?;
                let mut total_payload = 0u64;
                let wall_t0 = Instant::now();
                for _ in 0..iters {
                    let t0 = Instant::now();
                    let (p, _, _) = run_scan(false).await?;
                    let us = t0.elapsed().as_micros().max(1) as u64;
                    hist.record(us)?;
                    total_payload += p;
                }
                let wall_ms = wall_t0.elapsed().as_secs_f64() * 1000.0;
                let (ranges, range_bytes, size_calls) = counters.snapshot();
                let it_f = iters.max(1) as f64;
                let report = BenchReport {
                    engine: "vortex-0.97.0".to_string(),
                    label: label.unwrap_or_else(|| format!("vortex-{coalesce:?}")),
                    storage: format!("{storage:?}").to_lowercase(),
                    coalesce: format!("{coalesce:?}").to_lowercase(),
                    workload: format!("{workload:?}").to_lowercase(),
                    column,
                    rows_total: total_rows,
                    iters,
                    warmup,
                    concurrency: 1,
                    p50_ms: hist.value_at_quantile(0.50) as f64 / 1000.0,
                    p95_ms: hist.value_at_quantile(0.95) as f64 / 1000.0,
                    p99_ms: hist.value_at_quantile(0.99) as f64 / 1000.0,
                    mean_ms: hist.mean() / 1000.0,
                    wall_ms,
                    qps: iters as f64 / (wall_ms / 1000.0),
                    submitted_read_ranges: ranges,
                    submitted_ranges_per_query: ranges as f64 / it_f,
                    submitted_range_bytes: range_bytes,
                    submitted_bytes_per_query: range_bytes as f64 / it_f,
                    size_calls,
                    io_metric_scope: "vortex_submitted_read_at_ranges_excl_head_and_retries",
                    payload_bytes: total_payload,
                    payload_bytes_per_query: total_payload as f64 / it_f,
                    rows_verified: verified_rows,
                    read_amplification: if total_payload > 0 {
                        range_bytes as f64 / total_payload as f64
                    } else {
                        0.0
                    },
                    process_peak_rss_kib: peak_rss_kib(),
                    prefix_iters: 1,
                    prefix_sha256: format!("{:x}", Sha256::digest(verified_digest)),
                    sha256: format!("{:x}", Sha256::digest(verified_digest)),
                    build_profile: env!("BUILD_PROFILE"),
                    build_profile_dir: env!("BUILD_PROFILE_DIR"),
                    build_opt_level: env!("BUILD_OPT_LEVEL"),
                    build_debug: env!("BUILD_DEBUG"),
                    rustc_version: env!("RUSTC_VERSION"),
                    binary_sha256,
                    harness_git_sha: env!("HARNESS_GIT_SHA"),
                    vortex_locked_version: env!("VORTEX_LOCKED_VERSION"),
                    vortex_locked_source: env!("VORTEX_LOCKED_SOURCE"),
                    arrow_locked_version: env!("ARROW_LOCKED_VERSION"),
                    object_store_locked_version: env!("OBJECT_STORE_LOCKED_VERSION"),
                };
                println!("{}", serde_json::to_string_pretty(&report)?);
                return Ok(());
            }

            // Derive independent RNG streams for warmup vs measured queries so
            // `measured_qs[0..N]` is 100% invariant to warmup length across formats.
            let mut warmup_rng = StdRng::seed_from_u64(seed ^ 0x5555_5555_5555_5555);
            let mut measured_rng = StdRng::seed_from_u64(seed);
            let warmup_qs = build_queries(
                workload,
                total_rows,
                batch_min,
                batch_max,
                warmup,
                &mut warmup_rng,
            );
            let measured_qs = build_queries(
                workload,
                total_rows,
                batch_min,
                batch_max,
                iters,
                &mut measured_rng,
            );

            let slice_opt = if workload == Workload::BlobSlice {
                Some(slice_bytes)
            } else {
                None
            };
            let num_cols = col_names.len();

            let exec_one = |q: Vec<usize>| {
                let file = Arc::clone(&file);
                let proj_expr = proj_expr.clone();
                let target_schema = Arc::clone(&target_schema);
                async move {
                    let mut sorted = q;
                    sorted.sort_unstable();
                    sorted.dedup();
                    let expected_rows = sorted.len() as u64;
                    let row_indices = StrictSortedBuffer::try_new(Buffer::from_iter(
                        sorted.iter().map(|&x| x as u64),
                    ))?;
                    let mut scan = file.scan()?.with_row_indices(row_indices);
                    if let Some(expr) = proj_expr {
                        scan = scan.with_projection(expr);
                    }
                    let mut st = scan.into_record_batch_stream(target_schema)?;
                    let mut verifier = ColumnVerifier::new(num_cols);
                    while let Some(batch) = st.next().await {
                        let batch = batch?;
                        verifier.update_batch(&batch, slice_opt)?;
                    }
                    let (p, r, d) = verifier.finish();
                    ensure!(
                        r == expected_rows,
                        "take row count mismatch: got {r}, expected {expected_rows}"
                    );
                    Ok::<(u64, u64, [u8; 32]), anyhow::Error>((p, r, d))
                }
            };

            let eff_conc = match workload {
                Workload::ConcurrentRangeTake | Workload::ConcurrentBlob => concurrency.max(1),
                _ => 1,
            };
            if eff_conc == 1 {
                for q in warmup_qs {
                    let _ = exec_one(q).await?;
                }
            } else {
                let _: Vec<_> = stream::iter(warmup_qs)
                    .map(|q| exec_one(q))
                    .buffer_unordered(eff_conc)
                    .try_collect()
                    .await?;
            }

            counters.reset();
            let prefix_iters = iters.min(20);
            let mut hist = Histogram::<u64>::new(3)?;
            let mut final_hasher = Sha256::new();
            let mut prefix_hasher = Sha256::new();
            let mut total_payload = 0u64;
            let mut total_rows_verified = 0u64;
            let wall_t0 = Instant::now();

            if eff_conc == 1 {
                for (idx, q) in measured_qs.into_iter().enumerate() {
                    let t0 = Instant::now();
                    let (p, rows_v, d) = exec_one(q).await?;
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
                let mut results: Vec<(usize, u64, u64, u64, [u8; 32])> =
                    stream::iter(measured_qs.into_iter().enumerate())
                        .map(|(idx, q)| {
                            let fut = exec_one(q);
                            async move {
                                let t0 = Instant::now();
                                let (p, rows_v, d) = fut.await?;
                                let us = t0.elapsed().as_micros().max(1) as u64;
                                Ok::<_, anyhow::Error>((idx, us, p, rows_v, d))
                            }
                        })
                        .buffer_unordered(eff_conc)
                        .try_collect()
                        .await?;
                results.sort_by_key(|(idx, _, _, _, _)| *idx);
                for (idx, us, p, rows_v, d) in results {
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
            let (ranges, range_bytes, size_calls) = counters.snapshot();
            let it_f = iters.max(1) as f64;
            let report = BenchReport {
                engine: "vortex-0.97.0".to_string(),
                label: label.unwrap_or_else(|| format!("vortex-{coalesce:?}")),
                storage: format!("{storage:?}").to_lowercase(),
                coalesce: format!("{coalesce:?}").to_lowercase(),
                workload: format!("{workload:?}").to_lowercase(),
                column,
                rows_total: total_rows,
                iters,
                warmup,
                concurrency: eff_conc,
                p50_ms: hist.value_at_quantile(0.50) as f64 / 1000.0,
                p95_ms: hist.value_at_quantile(0.95) as f64 / 1000.0,
                p99_ms: hist.value_at_quantile(0.99) as f64 / 1000.0,
                mean_ms: hist.mean() / 1000.0,
                wall_ms,
                qps: iters as f64 / (wall_ms / 1000.0),
                submitted_read_ranges: ranges,
                submitted_ranges_per_query: ranges as f64 / it_f,
                submitted_range_bytes: range_bytes,
                submitted_bytes_per_query: range_bytes as f64 / it_f,
                size_calls,
                io_metric_scope: "vortex_submitted_read_at_ranges_excl_head_and_retries",
                payload_bytes: total_payload,
                payload_bytes_per_query: total_payload as f64 / it_f,
                rows_verified: total_rows_verified,
                read_amplification: if total_payload > 0 {
                    range_bytes as f64 / total_payload as f64
                } else {
                    0.0
                },
                process_peak_rss_kib: peak_rss_kib(),
                prefix_iters,
                prefix_sha256: format!("{:x}", prefix_hasher.finalize()),
                sha256: format!("{:x}", final_hasher.finalize()),
                build_profile: env!("BUILD_PROFILE"),
                build_profile_dir: env!("BUILD_PROFILE_DIR"),
                build_opt_level: env!("BUILD_OPT_LEVEL"),
                build_debug: env!("BUILD_DEBUG"),
                rustc_version: env!("RUSTC_VERSION"),
                binary_sha256,
                harness_git_sha: env!("HARNESS_GIT_SHA"),
                vortex_locked_version: env!("VORTEX_LOCKED_VERSION"),
                vortex_locked_source: env!("VORTEX_LOCKED_SOURCE"),
                arrow_locked_version: env!("ARROW_LOCKED_VERSION"),
                object_store_locked_version: env!("OBJECT_STORE_LOCKED_VERSION"),
            };
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::ArrayRef;
    use arrow_schema::{DataType, Field, Schema};

    struct DummyReadAt {
        default_coalesce: Option<CoalesceConfig>,
    }

    impl VortexReadAt for DummyReadAt {
        fn coalesce_config(&self) -> Option<CoalesceConfig> {
            self.default_coalesce
        }

        fn concurrency(&self) -> usize {
            1
        }

        fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
            Box::pin(async { Ok(0) })
        }

        fn read_at(
            &self,
            _offset: u64,
            _length: usize,
            _alignment: Alignment,
        ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
            unimplemented!("not called in config test")
        }
    }

    #[test]
    fn column_verifier_is_batch_boundary_independent_for_fsl_and_slices() {
        let item_field = Arc::new(Field::new("item", DataType::UInt32, false));
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::UInt64, false),
            Field::new("blob", DataType::LargeBinary, true),
            Field::new("tokens", DataType::FixedSizeList(item_field.clone(), 4), false),
        ]));
        let ids = Arc::new(UInt64Array::from(vec![10, 20, 30, 40])) as ArrayRef;
        let blobs = Arc::new(LargeBinaryArray::from(vec![
            Some(b"abcdefghij".as_slice()),
            None,
            Some(b"0123456789".as_slice()),
            Some(b"xy".as_slice()),
        ])) as ArrayRef;
        let tok_vals = Arc::new(UInt32Array::from((0u32..16).collect::<Vec<_>>())) as ArrayRef;
        let tokens = Arc::new(FixedSizeListArray::new(item_field, 4, tok_vals, None)) as ArrayRef;
        let full = RecordBatch::try_new(schema, vec![ids, blobs, tokens]).unwrap();

        let mut v1 = ColumnVerifier::new(3);
        v1.update_batch(&full, Some(4)).unwrap();
        let (p1, r1, d1) = v1.finish();

        let mut v2 = ColumnVerifier::new(3);
        v2.update_batch(&full.slice(0, 1), Some(4)).unwrap();
        v2.update_batch(&full.slice(1, 3), Some(4)).unwrap();
        let (p2, r2, d2) = v2.finish();

        assert_eq!((p1, r1, d1), (p2, r2, d2));
        assert_eq!(r1, 4);

        // Verify BinaryViewArray and StringViewArray produce identical digests to LargeBinary / Utf8.
        let s_utf8 = Arc::new(StringArray::from(vec![Some("hello"), None, Some("world")])) as ArrayRef;
        let s_view = Arc::new(StringViewArray::from(vec![Some("hello"), None, Some("world")])) as ArrayRef;
        let b_large = Arc::new(LargeBinaryArray::from(vec![
            Some(b"abcdefgh".as_slice()),
            None,
            Some(b"xy".as_slice()),
        ])) as ArrayRef;
        let b_view = Arc::new(BinaryViewArray::from(vec![
            Some(b"abcdefgh".as_slice()),
            None,
            Some(b"xy".as_slice()),
        ])) as ArrayRef;
        let mut h1 = Sha256::new();
        let mut h2 = Sha256::new();
        assert_eq!(
            hash_col_full(s_utf8.as_ref(), None, &mut h1).unwrap(),
            hash_col_full(s_view.as_ref(), None, &mut h2).unwrap()
        );
        assert_eq!(h1.finalize(), h2.finalize());
        let mut h3 = Sha256::new();
        let mut h4 = Sha256::new();
        assert_eq!(
            hash_col_full(b_large.as_ref(), Some(4), &mut h3).unwrap(),
            hash_col_full(b_view.as_ref(), Some(4), &mut h4).unwrap()
        );
        assert_eq!(h3.finalize(), h4.finalize());
    }

    #[test]
    fn counting_read_at_coalesce_wiring() {
        let counters = Arc::new(IoCounters::default());
        let def = CountingReadAt::new(
            DummyReadAt {
                default_coalesce: Some(CoalesceConfig::object_storage()),
            },
            coalesce_override(CoalesceMode::Default, true),
            Arc::clone(&counters),
        );
        assert_eq!(
            def.coalesce_config().unwrap().distance,
            CoalesceConfig::object_storage().distance
        );
        let zg = CountingReadAt::new(
            DummyReadAt {
                default_coalesce: Some(CoalesceConfig::object_storage()),
            },
            coalesce_override(CoalesceMode::ZeroGap, true),
            counters,
        );
        assert_eq!(zg.coalesce_config().unwrap().distance, 0);
        assert_eq!(zg.coalesce_config().unwrap().max_size, 16 << 20);
    }

    #[test]
    fn query_generator_is_deterministic_and_unique() {
        let mut r1 = StdRng::seed_from_u64(42);
        let mut r2 = StdRng::seed_from_u64(42);
        let q1 = build_queries(Workload::ConcurrentRangeTake, 100_000, 32, 32, 10, &mut r1);
        let q2 = build_queries(Workload::ConcurrentRangeTake, 100_000, 32, 32, 10, &mut r2);
        assert_eq!(q1, q2);
        for batch in &q1 {
            assert_eq!(batch.len(), 32);
            let mut s = batch.clone();
            s.sort_unstable();
            s.dedup();
            assert_eq!(s.len(), 32);
        }
    }
}
