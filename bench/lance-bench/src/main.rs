use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use arrow_array::{
    Array, ArrayRef, BinaryArray, BooleanArray, FixedSizeListArray, Float32Array, Float64Array, Int32Array, Int64Array,
    LargeBinaryArray, LargeStringArray, RecordBatch, RecordBatchReader, StringArray, TimestampMicrosecondArray, UInt32Array,
    UInt64Array,
};
use arrow_schema::{ArrowError, Field, Schema, SchemaRef};
use clap::{Parser, Subcommand, ValueEnum};
use futures::stream::{self, StreamExt, TryStreamExt};
use hdrhistogram::Histogram;
use lance::blob::{blob_field, BlobArrayBuilder};
use lance::dataset::{ProjectionRequest, WriteMode, WriteParams};
use lance::Dataset;
use lance_core::cache::LanceCache;
use lance_encoding::decoder::DecoderPlugins;
use lance_file::reader::{FileReader, FileReaderOptions};
use lance_file::version::LanceFileVersion;
use lance_io::object_store::ObjectStore;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::ReadBatchParams;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::Serialize;
use sha2::{Digest, Sha256};

#[derive(Parser)]
#[command(name = "bench-lance")]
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
        #[arg(long, default_value = "2.2")]
        version: String,
        #[arg(long)]
        blob_col: Option<String>,
        #[arg(long, value_enum, default_value = "blob-v2")]
        blob_mode: BlobMode,
        #[arg(long, default_value_t = 1_048_576)]
        max_rows_per_file: usize,
        #[arg(long, default_value_t = 90_000_000_000)]
        max_bytes_per_file: usize,
    },
    Bench {
        #[arg(long)]
        path: String,
        #[arg(long, value_enum, default_value = "local")]
        storage: StorageMode,
        #[arg(long, value_enum)]
        api: LanceApi,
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
        #[arg(long, default_value_t = 65536)]
        slice_bytes: usize,
        #[arg(long)]
        label: Option<String>,
        /// Run one untimed pass over the measured queries before timing to warm
        /// the OS page cache for apples-to-apples hot local comparisons.
        #[arg(long, default_value_t = false)]
        warm_measured: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum BlobMode {
    BlobV2,
    InlineNone,
    InlineDefault,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum StorageMode {
    Local,
    Mem,
    S3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum LanceApi {
    DatasetTake,
    DatasetBlob,
    DatasetBlobBatched,
    FileTake,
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
    version: String,
    blob_mode: String,
    output: String,
    rows: usize,
    total_dir_bytes: u64,
    data_files: usize,
    blob_files: usize,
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
    payload_bytes: u64,
    payload_bytes_per_query: f64,
    rows_verified: u64,
    read_amplification: f64,
    prefix_iters: usize,
    prefix_sha256: String,
    sha256: String,
}

struct TransformReader {
    schema: SchemaRef,
    inner: Box<dyn RecordBatchReader + Send>,
    blob_col_idx: Option<usize>,
    convert_blob_v2: bool,
}

impl RecordBatchReader for TransformReader {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

impl Iterator for TransformReader {
    type Item = std::result::Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        let batch = match self.inner.next()? {
            Ok(b) => b,
            Err(e) => return Some(Err(e)),
        };
        if !self.convert_blob_v2 {
            return Some(RecordBatch::try_new(
                self.schema.clone(),
                batch.columns().to_vec(),
            ));
        }
        let Some(idx) = self.blob_col_idx else {
            return Some(RecordBatch::try_new(
                self.schema.clone(),
                batch.columns().to_vec(),
            ));
        };
        let mut cols: Vec<ArrayRef> = batch.columns().to_vec();
        let arr = &cols[idx];
        let converted = convert_to_blob_v2(arr.as_ref());
        match converted {
            Ok(v2) => {
                cols[idx] = v2;
                Some(RecordBatch::try_new(self.schema.clone(), cols))
            }
            Err(e) => Some(Err(e)),
        }
    }
}

fn convert_to_blob_v2(arr: &dyn Array) -> std::result::Result<ArrayRef, ArrowError> {
    let mut builder = BlobArrayBuilder::new(arr.len());
    if let Some(bin) = arr.as_any().downcast_ref::<LargeBinaryArray>() {
        for i in 0..bin.len() {
            if bin.is_null(i) {
                builder
                    .push_null()
                    .map_err(|e| ArrowError::ExternalError(Box::new(e)))?;
            } else {
                let b = bin.value(i);
                if b.is_empty() {
                    builder
                        .push_empty()
                        .map_err(|e| ArrowError::ExternalError(Box::new(e)))?;
                } else {
                    builder
                        .push_bytes(b)
                        .map_err(|e| ArrowError::ExternalError(Box::new(e)))?;
                }
            }
        }
    } else if let Some(bin) = arr.as_any().downcast_ref::<BinaryArray>() {
        for i in 0..bin.len() {
            if bin.is_null(i) {
                builder
                    .push_null()
                    .map_err(|e| ArrowError::ExternalError(Box::new(e)))?;
            } else {
                let b = bin.value(i);
                if b.is_empty() {
                    builder
                        .push_empty()
                        .map_err(|e| ArrowError::ExternalError(Box::new(e)))?;
                } else {
                    builder
                        .push_bytes(b)
                        .map_err(|e| ArrowError::ExternalError(Box::new(e)))?;
                }
            }
        }
    } else {
        return Err(ArrowError::InvalidArgumentError(
            "blob column must be Binary or LargeBinary".to_string(),
        ));
    }
    builder
        .finish()
        .map_err(|e| ArrowError::ExternalError(Box::new(e)))
}

fn dir_size_and_counts(root: &Path) -> Result<(u64, usize, usize)> {
    let mut total = 0u64;
    let mut data_files = 0usize;
    let mut blob_files = 0usize;
    fn walk(p: &Path, total: &mut u64, data_files: &mut usize, blob_files: &mut usize) -> Result<()> {
        for entry in std::fs::read_dir(p)? {
            let entry = entry?;
            let path = entry.path();
            let ft = entry.file_type()?;
            if ft.is_dir() {
                walk(&path, total, data_files, blob_files)?;
            } else if ft.is_file() {
                *total += entry.metadata()?.len();
                match path.extension().and_then(|s| s.to_str()) {
                    Some("lance") => *data_files += 1,
                    Some("blob") => *blob_files += 1,
                    _ => {}
                }
            }
        }
        Ok(())
    }
    walk(root, &mut total, &mut data_files, &mut blob_files)?;
    Ok((total, data_files, blob_files))
}

async fn run_ingest(
    input: PathBuf,
    output: PathBuf,
    version: String,
    blob_col: Option<String>,
    blob_mode: BlobMode,
    max_rows_per_file: usize,
    max_bytes_per_file: usize,
) -> Result<()> {
    let t0 = Instant::now();
    let in_file = File::open(&input).with_context(|| format!("open {}", input.display()))?;
    let pq_reader = ParquetRecordBatchReaderBuilder::try_new(in_file)?
        .with_batch_size(4096)
        .build()?;
    let orig_schema = pq_reader.schema();
    let blob_col_idx = blob_col
        .as_deref()
        .and_then(|c| orig_schema.index_of(c).ok());

    let mut fields: Vec<Arc<Field>> = orig_schema.fields().iter().cloned().collect();
    let convert_blob_v2 = match (blob_col_idx, blob_mode) {
        (Some(idx), BlobMode::BlobV2) => {
            let f = fields[idx].as_ref();
            fields[idx] = Arc::new(blob_field(f.name(), f.is_nullable()));
            true
        }
        (Some(idx), BlobMode::InlineNone) => {
            let f = fields[idx].as_ref();
            let mut meta = f.metadata().clone();
            meta.insert("lance-encoding:compression".to_string(), "none".to_string());
            fields[idx] = Arc::new(
                Field::new(f.name(), f.data_type().clone(), f.is_nullable()).with_metadata(meta),
            );
            false
        }
        _ => false,
    };

    let out_schema = Arc::new(Schema::new_with_metadata(
        fields,
        orig_schema.metadata().clone(),
    ));
    let reader: Box<dyn RecordBatchReader + Send> = Box::new(TransformReader {
        schema: out_schema.clone(),
        inner: Box::new(pq_reader),
        blob_col_idx,
        convert_blob_v2,
    });

    if output.exists() {
        std::fs::remove_dir_all(&output)?;
    }
    let storage_ver: LanceFileVersion = version.parse()?;
    let params = WriteParams {
        max_rows_per_file,
        max_bytes_per_file,
        mode: WriteMode::Overwrite,
        data_storage_version: Some(storage_ver),
        ..Default::default()
    };

    let uri = output.to_string_lossy().to_string();
    let ds = Dataset::write(reader, &uri, Some(params)).await?;
    let rows = ds.count_rows(None).await?;
    let write_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let (total_dir_bytes, data_files, blob_files) = dir_size_and_counts(&output)?;

    let report = IngestReport {
        engine: "lance-16.0.0-rc.1-1b78750eeb".to_string(),
        version,
        blob_mode: format!("{blob_mode:?}").to_lowercase(),
        output: output.display().to_string(),
        rows,
        total_dir_bytes,
        data_files,
        blob_files,
        write_ms,
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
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

    fn update_single_blob_opt(&mut self, data: Option<&[u8]>) {
        self.total_rows += 1;
        let h = &mut self.col_hashers[0];
        if let Some(v) = data {
            self.payload_bytes += v.len() as u64;
            h.update([1u8]);
            h.update((v.len() as u64).to_le_bytes());
            h.update(v);
        } else {
            h.update([0u8]);
        }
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
        } else if let Some(a) = col.as_any().downcast_ref::<Float64Array>() {
            payload += (a.len() - a.null_count()) as u64 * 8;
        } else if let Some(a) = col.as_any().downcast_ref::<Float32Array>() {
            payload += (a.len() - a.null_count()) as u64 * 4;
        } else if let Some(a) = col.as_any().downcast_ref::<BooleanArray>() {
            payload += (a.len() - a.null_count()) as u64;
        } else if let Some(a) = col.as_any().downcast_ref::<UInt32Array>() {
            payload += (a.len() - a.null_count()) as u64 * 4;
        } else if let Some(a) = col.as_any().downcast_ref::<FixedSizeListArray>() {
            let elem_w: u64 = match a.value_type() {
                arrow_schema::DataType::UInt32 | arrow_schema::DataType::Int32 | arrow_schema::DataType::Float32 => 4,
                arrow_schema::DataType::UInt64 | arrow_schema::DataType::Int64 | arrow_schema::DataType::Float64 => 8,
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

async fn open_single_lance_file_reader(
    dataset_or_file: &str,
    storage: StorageMode,
) -> Result<(Arc<FileReader>, Arc<ObjectStore>, usize)> {
    // Locate first .lance data file if given a dataset directory or S3 dataset prefix
    let (store, file_path) = if storage == StorageMode::Mem {
        // Load local .lance file into memory ObjectStore!
        let local_path = resolve_local_lance_file(Path::new(dataset_or_file))?;
        let raw = std::fs::read(&local_path)?;
        let (store, base) = ObjectStore::from_uri("memory://bench").await?;
        let target = base.join("data.lance");
        store.put(&target, &raw).await?;
        (store, target)
    } else if !dataset_or_file.starts_with("s3://")
        && dataset_or_file.ends_with(".lance")
        && Path::new(dataset_or_file).is_file()
    {
        let (store, path) = ObjectStore::from_uri(dataset_or_file).await?;
        (store, path)
    } else {
        // Open dataset to resolve the single data file path
        let ds = Dataset::open(dataset_or_file).await?;
        let frags = ds.get_fragments();
        if frags.len() != 1 {
            bail!(
                "file-take expects a single-fragment dataset, found {} fragments",
                frags.len()
            );
        }
        let data_file = frags[0]
            .metadata()
            .files
            .first()
            .context("fragment has no data files")?;
        let store = ds.object_store(None).await?;
        let file_path = ds.data_dir().join(data_file.path.as_str());
        (store, file_path)
    };

    let sched_cfg = SchedulerConfig::max_bandwidth(&store);
    let scan_sched = ScanScheduler::new(store.clone(), sched_cfg);
    let file_sched = scan_sched
        .open_file(&file_path, &lance_io::utils::CachedFileSize::unknown())
        .await?;
    let cache = LanceCache::with_capacity(256 * 1024 * 1024);
    let reader = FileReader::try_open(
        file_sched,
        None,
        Arc::<DecoderPlugins>::default(),
        &cache,
        FileReaderOptions::default(),
    )
    .await?;
    let num_rows = reader.metadata().num_rows as usize;
    Ok((Arc::new(reader), store, num_rows))
}

fn resolve_local_lance_file(p: &Path) -> Result<PathBuf> {
    if p.is_file() {
        return Ok(p.to_path_buf());
    }
    let data_dir = p.join("data");
    for entry in std::fs::read_dir(&data_dir)? {
        let entry = entry?;
        if entry.path().extension().and_then(|s| s.to_str()) == Some("lance") {
            return Ok(entry.path());
        }
    }
    bail!("no .lance data file found under {}", data_dir.display())
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Ingest {
            input,
            output,
            version,
            blob_col,
            blob_mode,
            max_rows_per_file,
            max_bytes_per_file,
        } => {
            run_ingest(
                input,
                output,
                version,
                blob_col,
                blob_mode,
                max_rows_per_file,
                max_bytes_per_file,
            )
            .await
        }
        Cmd::Bench {
            path,
            storage,
            api,
            workload,
            column,
            iters,
            warmup,
            batch_min,
            batch_max,
            concurrency,
            seed,
            slice_bytes,
            label,
            warm_measured,
        } => {
            let col_names: Vec<String> = column
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();

            if api == LanceApi::FileTake {
                let (reader, store, total_rows) =
                    open_single_lance_file_reader(&path, storage).await?;
                let lance_schema = reader.schema();
                let col_refs: Vec<&str> = col_names.iter().map(|s| s.as_str()).collect();
                let projection = lance_file::versions::reader_projection_from_column_names(
                    reader.metadata().version(),
                    lance_schema,
                    &col_refs,
                )?;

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
                            _ => {}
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

                let num_cols = col_names.len();
                let exec_one = |q: Vec<usize>| {
                    let reader = reader.clone();
                    let projection = projection.clone();
                    async move {
                        let mut sorted = q;
                        sorted.sort_unstable();
                        sorted.dedup();
                        let indices = UInt32Array::from(
                            sorted.iter().map(|&x| x as u32).collect::<Vec<_>>(),
                        );
                        let mut st = reader
                            .read_stream_projected(
                                ReadBatchParams::Indices(indices),
                                sorted.len().max(1) as u32,
                                16,
                                projection,
                                lance_encoding::decoder::FilterExpression::no_filter(),
                            )
                            .await?;
                        let mut verifier = ColumnVerifier::new(num_cols);
                        while let Some(batch) = st.next().await {
                            let batch = batch?;
                            verifier.update_batch(&batch, slice_opt)?;
                        }
                        let (p, r, d) = verifier.finish();
                        ensure!(
                            r == sorted.len() as u64,
                            "file-take row count mismatch: got {r}, expected {}",
                            sorted.len()
                        );
                        Ok::<(u64, u64, [u8; 32]), anyhow::Error>((p, r, d))
                    }
                };

                for q in warmup_qs {
                    let _ = exec_one(q).await?;
                }
                if warm_measured {
                    for q in &measured_qs {
                        let _ = exec_one(q.clone()).await?;
                    }
                }
                let _ = store.io_stats_incremental();

                let eff_conc = match workload {
                    Workload::ConcurrentRangeTake | Workload::ConcurrentBlob => concurrency.max(1),
                    _ => 1,
                };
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
                let stats = store.io_stats_incremental();
                let it_f = iters.max(1) as f64;
                let report = BenchReport {
                    engine: "lance-16.0.0-rc.1-1b78750eeb".to_string(),
                    label: label.unwrap_or_else(|| "lance-file-take".to_string()),
                    storage: format!("{storage:?}").to_lowercase(),
                    mode: "file-take".to_string(),
                    workload: format!("{workload:?}").to_lowercase(),
                    column,
                    rows_total: total_rows,
                    iters,
                    concurrency: eff_conc,
                    p50_ms: hist.value_at_quantile(0.50) as f64 / 1000.0,
                    p95_ms: hist.value_at_quantile(0.95) as f64 / 1000.0,
                    p99_ms: hist.value_at_quantile(0.99) as f64 / 1000.0,
                    mean_ms: hist.mean() / 1000.0,
                    wall_ms,
                    qps: iters as f64 / (wall_ms / 1000.0),
                    get_requests: stats.read_iops,
                    http_gets_per_query: stats.read_iops as f64 / it_f,
                    bytes_read: stats.read_bytes,
                    wire_bytes_per_query: stats.read_bytes as f64 / it_f,
                    payload_bytes: total_payload,
                    payload_bytes_per_query: total_payload as f64 / it_f,
                    rows_verified: total_rows_verified,
                    read_amplification: if total_payload > 0 {
                        stats.read_bytes as f64 / total_payload as f64
                    } else {
                        0.0
                    },
                    prefix_iters,
                    prefix_sha256: format!("{:x}", prefix_hasher.finalize()),
                    sha256: format!("{:x}", final_hasher.finalize()),
                };
                println!("{}", serde_json::to_string_pretty(&report)?);
                return Ok(());
            }

            // Dataset-level APIs
            let dataset = Arc::new(Dataset::open(&path).await?);
            let total_rows = dataset.count_rows(None).await?;

            let ds_store = dataset.object_store(None).await?;
            if matches!(workload, Workload::ScanMeta | Workload::ScanCol) {
                let num_cols = col_names.len();
                let run_scan = |verify: bool| {
                    let ds = dataset.clone();
                    let cols = col_names.clone();
                    async move {
                        let mut scanner = ds.scan();
                        scanner.project(&cols)?;
                        scanner.batch_size(8192);
                        let mut st = scanner.try_into_stream().await?;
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
                let _ = ds_store.io_stats_incremental();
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
                let stats = ds_store.io_stats_incremental();
                let it_f = iters.max(1) as f64;
                let report = BenchReport {
                    engine: "lance-16.0.0-rc.1-1b78750eeb".to_string(),
                    label: label.unwrap_or_else(|| format!("lance-{api:?}")),
                    storage: format!("{storage:?}").to_lowercase(),
                    mode: format!("{api:?}").to_lowercase(),
                    workload: format!("{workload:?}").to_lowercase(),
                    column,
                    rows_total: total_rows,
                    iters,
                    concurrency: 1,
                    p50_ms: hist.value_at_quantile(0.50) as f64 / 1000.0,
                    p95_ms: hist.value_at_quantile(0.95) as f64 / 1000.0,
                    p99_ms: hist.value_at_quantile(0.99) as f64 / 1000.0,
                    mean_ms: hist.mean() / 1000.0,
                    wall_ms,
                    qps: iters as f64 / (wall_ms / 1000.0),
                    get_requests: stats.read_iops,
                    http_gets_per_query: stats.read_iops as f64 / it_f,
                    bytes_read: stats.read_bytes,
                    wire_bytes_per_query: stats.read_bytes as f64 / it_f,
                    payload_bytes: total_payload,
                    payload_bytes_per_query: total_payload as f64 / it_f,
                    rows_verified: verified_rows,
                    read_amplification: if total_payload > 0 {
                        stats.read_bytes as f64 / total_payload as f64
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

            let proj_req = ProjectionRequest::from_columns(col_names.iter(), dataset.schema());
            let single_col = col_names
                .first()
                .context("at least one column required")?
                .clone();
            let slice_opt = if workload == Workload::BlobSlice {
                Some(slice_bytes)
            } else {
                None
            };

            let num_cols = col_names.len();
            let exec_one = |q: Vec<usize>| {
                let ds = dataset.clone();
                let proj_req = proj_req.clone();
                let single_col = single_col.clone();
                async move {
                    let mut sorted = q;
                    sorted.sort_unstable();
                    sorted.dedup();
                    let rows_u64: Vec<u64> = sorted.iter().map(|&x| x as u64).collect();
                    let mut verifier = ColumnVerifier::new(num_cols);

                    match api {
                        LanceApi::DatasetTake => {
                            let batch = ds.take(&rows_u64, proj_req).await?;
                            verifier.update_batch(&batch, slice_opt)?;
                        }
                        LanceApi::DatasetBlob => {
                            let blobs = ds.take_blobs_by_indices(&rows_u64, &single_col).await?;
                            if let Some(sb) = slice_opt {
                                for blob_opt in blobs {
                                    if let Some(blob) = blob_opt {
                                        let data = blob.read_up_to(sb).await?;
                                        verifier.update_single_blob_opt(Some(data.as_ref()));
                                    } else {
                                        verifier.update_single_blob_opt(None);
                                    }
                                }
                            } else {
                                let bufs = futures::future::try_join_all(blobs.iter().map(|b| async {
                                    match b {
                                        Some(blob) => Ok::<Option<bytes::Bytes>, lance::Error>(Some(blob.read().await?)),
                                        None => Ok(None),
                                    }
                                }))
                                .await?;
                                for data_opt in bufs {
                                    verifier.update_single_blob_opt(data_opt.as_deref());
                                }
                            }
                        }
                        LanceApi::DatasetBlobBatched => {
                            let bufs = ds
                                .read_blobs(&single_col)?
                                .with_row_indices(rows_u64)
                                .preserve_order(true)
                                .execute()
                                .await?;
                            for blob in bufs {
                                if let Some(data) = blob.data.as_ref() {
                                    let v = if let Some(sb) = slice_opt {
                                        &data[..data.len().min(sb)]
                                    } else {
                                        data.as_ref()
                                    };
                                    verifier.update_single_blob_opt(Some(v));
                                } else {
                                    verifier.update_single_blob_opt(None);
                                }
                            }
                        }
                        LanceApi::FileTake => unreachable!(),
                    }
                    let (p, r, d) = verifier.finish();
                    ensure!(
                        r == sorted.len() as u64,
                        "dataset-take row count mismatch: got {r}, expected {}",
                        sorted.len()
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
            if warm_measured {
                for q in &measured_qs {
                    let _ = exec_one(q.clone()).await?;
                }
            }
            let _ = ds_store.io_stats_incremental();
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
            let stats = ds_store.io_stats_incremental();
            let it_f = iters.max(1) as f64;
            let report = BenchReport {
                engine: "lance-16.0.0-rc.1-1b78750eeb".to_string(),
                label: label.unwrap_or_else(|| format!("lance-{api:?}")),
                storage: format!("{storage:?}").to_lowercase(),
                mode: format!("{api:?}").to_lowercase(),
                workload: format!("{workload:?}").to_lowercase(),
                column,
                rows_total: total_rows,
                iters,
                concurrency: eff_conc,
                p50_ms: hist.value_at_quantile(0.50) as f64 / 1000.0,
                p95_ms: hist.value_at_quantile(0.95) as f64 / 1000.0,
                p99_ms: hist.value_at_quantile(0.99) as f64 / 1000.0,
                mean_ms: hist.mean() / 1000.0,
                wall_ms,
                qps: iters as f64 / (wall_ms / 1000.0),
                get_requests: stats.read_iops,
                http_gets_per_query: stats.read_iops as f64 / it_f,
                bytes_read: stats.read_bytes,
                wire_bytes_per_query: stats.read_bytes as f64 / it_f,
                payload_bytes: total_payload,
                payload_bytes_per_query: total_payload as f64 / it_f,
                rows_verified: total_rows_verified,
                read_amplification: if total_payload > 0 {
                    stats.read_bytes as f64 / total_payload as f64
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
