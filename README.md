# Lance File Format 2.3 — Companion Benchmark Report & Raw Dataset

*Complete single-host evaluation tables, 3-round `[min–max]` ranges, raw run inventories (599 verified runs on AWS `m8g.xlarge`, `us-west-2`), and figures backing "Introducing Lance 2.3: Pushing the Pareto Frontier for Multimodal AI".*

- **Evaluated engines**: `lance-format/lance@v16.0.0-rc.1` (`1b78750eeb`, `object_store 0.14.3`, Arrow `59.3.3`), `vortex@0.97.0` (`390302a439`, `object_store 0.14.2`, Arrow `60.2.0`), and `parquet-rs 60.2.0` (`object_store 0.14.2`, Arrow `60.2.0`)
- **Raw run exports (599 verified run records on AWS `m8g.xlarge`, `us-west-2`)**:
  - **567 cross-format runs** (81/81 groups 7/7 SHA-256 verified, with per-run `warmup`, `iters`, and `encoded_bytes`): [unified-s3-vortex-parquet-lance-runs.csv](data/unified-s3-vortex-parquet-lance-runs.csv) · [unified-s3-vortex-parquet-lance-runs.jsonl](data/unified-s3-vortex-parquet-lance-runs.jsonl)
  - **32 `oxe-tensors` & `cohere-wiki-emb-1024` records** (24 measured `r0–r2` runs + 8 `r-1` warm-up runs, 32/32 exact Arrow value verified): [unified-m8g-oxe-cohere-rc1-runs.csv](data/unified-m8g-oxe-cohere-rc1-runs.csv) · [unified-m8g-oxe-cohere-rc1-runs.jsonl](data/unified-m8g-oxe-cohere-rc1-runs.jsonl)
- **Blog figures (2× Retina PNG + standalone SVG under `figures/`)**:
  - **Overview & Concept**: [Cover — 3D Pareto Frontier](figures/lance-cover-pareto-3d.png) ([SVG](figures/lance-cover-pareto-3d.svg)) · [Figure 1 — Five-Workload Upgrade Matrix](figures/lance-fig1-multimodal-matrix.png) ([SVG](figures/lance-fig1-multimodal-matrix.svg))
  - **Architecture Diagrams**: [PlanarLayout](figures/lance-diagram-planar-layout.png) ([SVG](figures/lance-diagram-planar-layout.svg)) · [Token Bitpacking](figures/lance-diagram-bitpacking.png) ([SVG](figures/lance-diagram-bitpacking.svg)) · [FullZip Tail Clustering](figures/lance-diagram-fullzip-tail.png) ([SVG](figures/lance-diagram-fullzip-tail.svg))
  - **Cross-Format Pareto & Scaling**:
    - [Figure 2 — FineWeb-Tokens-2048](figures/lance-2.3-fig1-pareto-tokens.png) ([SVG](figures/lance-2.3-fig1-pareto-tokens.svg))
    - [Figure 3 — FineWeb-835K](figures/lance-2.3-fig2-pareto-fineweb.png) ([SVG](figures/lance-2.3-fig2-pareto-fineweb.svg))
    - [Figure 4 — LAION-100K & OpenVid-1M Sample (600 MP4s)](figures/lance-2.3-fig3-pareto-media.png) ([SVG](figures/lance-2.3-fig3-pareto-media.svg))
    - [Figure 5 — S3 Concurrency Scaling (C=1–32)](figures/lance-2.3-fig4-s3-scaling.png) ([SVG](figures/lance-2.3-fig4-s3-scaling.svg))
    - [Figure 6 — NYC Yellow Taxi 2025 (Where the Trade-Offs Change)](figures/lance-2.3-fig5-pareto-taxi.png) ([SVG](figures/lance-2.3-fig5-pareto-taxi.svg))

---

## 1. `FineWeb-Tokens-2048` (268.4M `o200k_base` tokens, fixed `u32[2048]`)

| Variant | Size (GB) | S3 Full Scan p50 [min–max] | C=32 Batch-32 p50 [min–max] | C=32 p95 | C=32 Throughput (batches/s) [min–max] |
|---|---:|---:|---:|---:|---:|
| **Lance 2.3 (default)** | 0.604 | 677.4 ms [644.6–870.9] | 94.3 ms [90.0–95.4] | 140.4 ms | 322.9 [273.4–324.0] |
| Lance 2.2 | 1.074 | 1.08 s [0.93–1.84] | 80.4 ms [70.8–102.2] | 228.4 ms | 315.7 [266.1–325.1] |
| Vortex 0.97.0 Compact | 0.431 | 728.1 ms [699.9–747.0] | 318.7 ms [315.6–337.9] | 512.3 ms | 89.8 [82.6–99.1] |
| Vortex 0.97.0 Default | 0.604 | 718.8 ms [605.2–800.3] | 350.7 ms [350.5–354.0] | 578.6 ms | 82.7 [81.4–86.0] |
| Vortex 0.97.0 RA | 0.607 | 2.52 s [2.52–2.61] | 122.6 ms [119.5–128.1] | 278.0 ms | 229.1 [223.5–238.3] |
| Parquet Opt50k | 1.076 | 3.93 s [3.59–4.81] | 84.3 ms [79.9–109.2] | 195.7 ms | 271.9 [235.2–294.9] |
| Parquet Zstd | 0.504 | 6.73 s [6.67–9.01] | 1.15 s [1.09–1.18] | 2.38 s | 23.4 [22.9–23.5] |

## 2. `FineWeb-835K` (835,283 variable-length web documents)

| Variant | Size (GB) | 6-Col Metadata Scan p50 [min–max] | C=32 Batch (20–49 docs) p50 [min–max] | C=32 p95 | C=32 Throughput (batches/s) [min–max] |
|---|---:|---:|---:|---:|---:|
| **Lance 2.3 (default)** | 1.327 | 93.6 ms [90.0–111.2] | 66.9 ms [59.0–74.4] | 181.2 ms | 359.6 [258.9–414.3] |
| Lance 2.2 | 1.335 | 109.0 ms [94.8–247.4] | 71.8 ms [67.5–73.0] | 190.2 ms | 385.0 [353.5–418.1] |
| Vortex 0.97.0 Compact | 1.066 | 151.0 ms [139.9–152.3] | 1.89 s [1.78–1.91] | 2.52 s | 16.5 [16.2–16.8] |
| Vortex 0.97.0 Default | 1.224 | 222.0 ms [216.2–322.0] | 806.4 ms [769.5–825.3] | 1.49 s | 35.1 [33.8–35.2] |
| Vortex 0.97.0 RA (rbs=8) | 1.790 | 158.6 ms [154.4–231.9] | 132.9 ms [124.2–141.2] | 330.8 ms | 199.1 [198.0–202.8] |
| Parquet Opt8k | 1.261 | 208.0 ms [180.6–231.8] | 100.7 ms [97.2–101.9] | 212.2 ms | 203.0 [202.9–207.6] |
| Parquet Zstd | 1.200 | 239.5 ms [237.1–240.1] | 1.62 s [1.61–1.68] | 2.93 s | 16.0 [15.7–16.1] |

## 3. `LAION-100K` (6.3 GB inline JPEGs) & `OpenVid-1M Sample` (600 real MP4s, 1.8 GB)

| Variant | LAION k=1 p50 [min–max] | LAION C=32 p50 [min–max] | LAION C=32 p95 | LAION C=32 (batches/s) | OpenVid Meta p50 | OpenVid 64 KiB Read p50 [min–max] |
|---|---:|---:|---:|---:|---:|---:|
| **Lance 2.3 (default / Blob v2)** | 91.7 ms [91.5–92.5] | 105.3 ms [104.6–105.9] | 227.5 ms | 153.7 [149.8–153.8] | 28.1 ms | 100.2 ms [95.1–113.0] |
| Lance 2.2 (default / Blob v2) | 182.4 ms [165.0–653.3] | 104.0 ms [99.8–105.0] | 320.0 ms | 151.6 [150.3–152.6] | 25.7 ms | 98.4 ms [93.5–121.2] |
| Vortex 0.97.0 RA (rbs=1) | 98.8 ms [93.2–101.2] | 178.7 ms [178.2–179.6] | 342.3 ms | 142.7 [142.1–143.9] | 32.7 ms | 108.2 ms [106.5–130.3] |
| Vortex 0.97.0 Default | 6.53 s [5.20–6.57] | 7.25 s [7.19–26.72] | 7.79 s | 4.20 [1.12–4.28] | 23.5 ms | 19.99 s [19.48–21.17] |
| Vortex 0.97.0 Compact | 5.58 s [5.00–6.07] | 39.94 s [39.65–42.04] | 44.66 s | 0.78 [0.75–0.78] | 24.0 ms | 17.89 s [17.86–20.68] |
| Parquet Opt50k | 91.4 ms [87.6–97.2] | 208.3 ms [207.9–213.0] | 456.7 ms | 112.0 [111.4–112.3] | 57.6 ms | 124.4 ms [104.7–154.8] |
| Parquet Zstd | 117.4 ms [112.6–119.2] | 2.19 s [2.13–3.59] | 3.51 s | 13.1 [7.1–13.5] | 24.9 ms | 190.8 ms [182.9–227.3] |

## 4. Sustained S3 Concurrency Scaling (`C = 1..32`)

3-round medians in `batches/s` (p50 latency in parentheses) on AWS S3 (`m8g.xlarge`, `us-west-2`):

### 4.1 `FineWeb-Tokens-2048` (32 sequences / batch)

| Concurrency | **Lance 2.3** | Lance 2.2 | Vortex RA | Vortex Default | Vortex Compact | Parquet Opt50k | Parquet Zstd |
|---:|---:|---:|---:|---:|---:|---:|---:|
| C = 1 | **9.0** (75.8 ms) | 23.1 (35.9 ms) | 12.1 (71.0 ms) | 8.4 (97.3 ms) | 10.6 (88.3 ms) | 17.6 (45.7 ms) | 9.6 (93.2 ms) |
| C = 4 | **84.2** (38.8 ms) | 75.3 (41.6 ms) | 36.8 (79.7 ms) | 36.8 (92.7 ms) | 41.3 (87.8 ms) | 54.0 (46.5 ms) | 19.0 (186.1 ms) |
| C = 8 | **113.1** (46.9 ms) | 158.8 (44.4 ms) | 79.8 (77.4 ms) | 49.2 (124.4 ms) | 51.1 (118.7 ms) | 106.5 (53.4 ms) | 21.5 (354.3 ms) |
| C = 16 | **263.5** (53.3 ms) | 229.9 (54.6 ms) | 152.2 (77.5 ms) | 58.7 (289.0 ms) | 66.6 (254.5 ms) | 212.3 (49.3 ms) | 21.9 (650.2 ms) |
| C = 32 | **322.9** (94.3 ms) | 315.7 (80.4 ms) | 229.1 (122.6 ms) | 82.7 (350.7 ms) | 89.8 (318.7 ms) | 271.9 (84.3 ms) | 23.4 (1.15 s) |

### 4.2 `FineWeb-835K` (20–49 web documents / batch)

| Concurrency | **Lance 2.3** | Lance 2.2 | Vortex RA | Vortex Default | Vortex Compact | Parquet Opt8k | Parquet Zstd |
|---:|---:|---:|---:|---:|---:|---:|---:|
| C = 1 | **17.7** (42.4 ms) | 9.8 (60.4 ms) | 11.0 (87.4 ms) | 2.4 (379.4 ms) | 2.1 (430.6 ms) | 17.2 (41.5 ms) | 8.2 (110.5 ms) |
| C = 4 | **78.4** (39.0 ms) | 88.6 (37.6 ms) | 41.3 (86.8 ms) | 2.1 (752.1 ms) | 5.7 (597.0 ms) | 51.2 (49.3 ms) | 14.0 (257.8 ms) |
| C = 8 | **142.3** (38.0 ms) | 117.4 (40.4 ms) | 71.3 (90.9 ms) | 4.4 (909.8 ms) | 2.1 (3.09 s) | 112.5 (54.1 ms) | 14.7 (501.5 ms) |
| C = 16 | **258.1** (49.4 ms) | 263.6 (42.1 ms) | 134.0 (95.2 ms) | 19.0 (780.8 ms) | 13.2 (1.15 s) | 193.4 (54.8 ms) | 15.9 (897.5 ms) |
| C = 32 | **359.6** (66.9 ms) | 385.0 (71.8 ms) | 199.1 (132.9 ms) | 35.1 (806.4 ms) | 16.5 (1.89 s) | 203.0 (100.7 ms) | 16.0 (1.62 s) |

### 4.3 `LAION-100K` (32 inline JPEGs / batch)

| Concurrency | **Lance 2.3** | Lance 2.2 | Vortex RA | Vortex Default | Vortex Compact | Parquet Opt50k | Parquet Zstd |
|---:|---:|---:|---:|---:|---:|---:|---:|
| C = 1 | **8.4** (115.5 ms) | 5.7 (152.6 ms) | 7.2 (112.6 ms) | 0.1 (7.82 s) | 0.1 (9.22 s) | 10.5 (71.2 ms) | 4.3 (226.6 ms) |
| C = 4 | **28.8** (92.0 ms) | 46.2 (60.0 ms) | 40.0 (82.6 ms) | 0.5 (7.67 s) | 0.4 (10.20 s) | 55.2 (59.3 ms) | 11.7 (327.2 ms) |
| C = 8 | **105.4** (57.1 ms) | 99.2 (57.2 ms) | 77.1 (83.3 ms) | 0.9 (8.73 s) | 0.4 (20.48 s) | 96.1 (60.5 ms) | 12.8 (583.7 ms) |
| C = 16 | **139.2** (77.8 ms) | 144.1 (71.4 ms) | 121.8 (97.9 ms) | 2.3 (6.77 s) | 0.7 (23.61 s) | 107.2 (108.5 ms) | 13.0 (1.14 s) |
| C = 32 | **153.7** (105.3 ms) | 151.6 (104.0 ms) | 142.7 (178.7 ms) | 4.2 (7.25 s) | 0.8 (39.94 s) | 112.0 (208.3 ms) | 13.1 (2.19 s) |

## 5. `NYC Yellow Taxi 2025` (48,722,602 rows × 20 columns — Where the Trade-Offs Change)

| Variant | Size (GB) | S3 Full Scan p50 [min–max] | Local Warmed Scan p50 [min–max] | S3 k=1 p50 [min–max] | S3 C=32 Batch-32 p50 [min–max] | C=32 (batches/s) |
|---|---:|---:|---:|---:|---:|---:|
| **Lance 2.3 (default)** | 1.007 | 1.49 s [1.48–1.64] | 937.0 ms [933.4–950.8] | 116.9 ms [94.0–138.6] | 1.86 s [1.85–1.86] | 16.6 [16.4–16.6] |
| Lance 2.2 | 1.262 | 1.62 s [1.53–1.66] | 913.9 ms [912.9–926.7] | 169.0 ms [72.6–257.4] | 1.86 s [1.85–1.88] | 16.5 [16.3–16.5] |
| Vortex 0.97.0 Compact | 0.504 | 4.16 s [4.07–8.48] | 889.3 ms [834.0–931.8] | 57.2 ms [44.8–57.8] | 948.2 ms [918.5–1036.8] | 32.9 [32.0–33.7] |
| Vortex 0.97.0 Default | 0.724 | 5.98 s [3.79–10.76] | 473.6 ms [446.7–531.5] | 63.2 ms [39.1–88.8] | 1.07 s [0.95–1.16] | 28.3 [27.0–32.8] |
| Vortex 0.97.0 RA | 0.721 | 9.39 s [7.40–9.59] | 1.27 s [1.25–1.27] | 41.3 ms [37.9–50.9] | 2.25 s [2.19–2.57] | 13.5 [12.2–14.2] |
| Parquet Snappy | 1.008 | 3.40 s [3.32–3.41] | 690.2 ms [679.9–691.7] | 119.0 ms [109.7–153.5] | 4.99 s [4.93–5.01] | 5.81 [5.73–6.00] |
| Parquet Zstd | 0.819 | 3.75 s [3.69–4.42] | 901.1 ms [897.5–929.3] | 133.9 ms [132.2–161.8] | 4.89 s [4.75–5.01] | 6.02 [5.72–6.21] |

## 6. `oxe-tensors` (2,048 rows, four robot sources, sparse RGB and depth tensors) & `cohere-wiki-emb-1024` (500K × 1024d float32)

| Dataset | Backend | Variant | Size (GB) | Write [min–max] | Cold Scan [min–max] | Random `take-256` [min–max] | `take-256` Wire |
|---|---|---|---:|---:|---:|---:|---:|
| `oxe-tensors` (2,048 rows) | AWS S3 | **Lance 2.3 (default)** | 0.866 | 1.68 s [1.67–1.71] | 2.11 s [2.10–2.27] | 527.8 ms [513.8–613.7] | 110.7 MB |
| `oxe-tensors` (2,048 rows) | AWS S3 | Lance 2.2 | 3.505 | 5.36 s [5.30–5.41] | 5.23 s [5.02–5.34] | 1.58 s [1.39–1.82] | 450.3 MB |
| `oxe-tensors` (2,048 rows) | Local filesystem | **Lance 2.3 (default)** | 0.866 | 2.55 s [2.54–2.56] | 3.54 s [3.52–3.55] | 232.2 ms [229.0–236.8] | 108.6 MB |
| `oxe-tensors` (2,048 rows) | Local filesystem | Lance 2.2 | 3.505 | 12.73 s [12.70–12.73] | 13.63 s [13.62–13.86] | 1.10 s [1.04–1.13] | 438.9 MB |
| `cohere-wiki-emb-1024` (500K rows) | AWS S3 | **Lance 2.3 (default)** | 1.331 | 2.37 s [2.32–2.39] | 1.38 s [1.37–1.41] | 282.6 ms [279.4–294.4] | 18.5 MB |
| `cohere-wiki-emb-1024` (500K rows) | AWS S3 | Lance 2.2 | 2.163 | 3.43 s [3.41–3.48] | 3.07 s [2.09–6.27] | 357.6 ms [284.0–362.1] | 20.1 MB |
| `cohere-wiki-emb-1024` (500K rows) | Local filesystem | **Lance 2.3 (default)** | 1.331 | 5.34 s [5.32–5.36] | 4.13 s [4.13–4.14] | 33.2 ms [32.2–33.6] | 4.2 MB |
| `cohere-wiki-emb-1024` (500K rows) | Local filesystem | Lance 2.2 | 2.163 | 7.83 s [7.80–7.84] | 7.27 s [7.27–7.29] | 31.3 ms [30.5–32.2] | 4.6 MB |

---

## Methodology & Verification Notes

- **System & versions**: AWS `m8g.xlarge` instance (4 vCPU Graviton4, 16 GiB RAM, EBS-backed local filesystem, AWS S3 `us-west-2`), comparing `lance-format/lance@v16.0.0-rc.1` (`1b78750eeb`, `object_store 0.14.3`, Arrow `59.3.3`), `vortex@0.97.0` (`390302a439`, `object_store 0.14.2`, Arrow `60.2.0`), and `parquet-rs 60.2.0` (`object_store 0.14.2`, Arrow `60.2.0`).
- **Baseline configurations**:
  - **Lance 2.3 / 2.2**: Stock default writer (`data_storage_version="2.3"` / `"2.2"`), using `Blob v2` for multi-MB `OpenVid-1M` MP4 video streams and inline storage with compression explicitly disabled (`inline-none` / `lance-encoding:compression=none`) for already-compressed sub-MB `LAION-100K` JPEGs.
  - **Vortex 0.97.0**: `Default` (stock writer), `Compact` (compact compressor), and `RA` (random-access-tuned layouts: `rbs=1` on LAION/OpenVid, `rbs=8` on FineWeb-835K, and `row_block_size=1024`, `target_data_block_bytes=65536` on `FineWeb-Tokens-2048` and `NYC Yellow Taxi 2025`).
  - **Parquet (`parquet-rs 60.2.0`)**: `Zstd` (standard OLAP layout), `Snappy` (default Snappy on Taxi), and `Opt50k` / `Opt8k` (random-access-tuned `50 KiB` / `8 KiB` data pages paired with concurrent `OffsetIndex` byte-range reads; `FineWeb-835K` uses `--blob-is-text` on `text` and `fineweb_u64_nodict_8k.parquet` for the `bench_small_u64` control).
- **Attribution & I/O accounting**: File layout, decoding, caching, request scheduling, and range coalescing all contribute to the observed results. File sizes and wire bytes use decimal `MB` (`10^6 B`) / `GB` (`10^9 B`); page and slice sizes (`8 KiB`, `50 KiB`, `64 KiB`, `512 KiB`) use binary units (`2^10 B`). I/O counters are reported at each reader's native layer (`io_metric_scope` in the CSV/JSONL: Vortex reports `submitted_read_ranges` excluding HEAD/retries; Lance and Parquet report `object_store` / counting-store requests). The `bench_small_u64` single-column workload in the cross-format export is a fixed-width `u64` control column on `FineWeb-835K`.
- **Verification**: All reported numbers are the median of three measured rounds (`r1–r3` for cross-format runs; `r0–r2` for `oxe-tensors` and `cohere-wiki-emb-1024`, where `r-1` records are warm-up rounds excluded from Table 6 medians). On the cross-format suite, all readers executed the same seeded query sequence (`seed=42`); across all 567 cross-format runs (81/81 groups), we verified SHA-256 digests over a common prefix across all seven configurations and full-result digests for equal-iteration groups. On `oxe-tensors` and `cohere-wiki-emb-1024`, `take-256` uses a deterministic 256-row indexed selection (`cohere-wiki-emb-1024` S3 `take-256` latency is the median of 10 repetitions per round recorded in `take_median_reps` and `take_256_samples_ms`, while `take_256_wire_bytes` / `take_256_iops` record per-take I/O; published validation records pass `exact_arrow_values_passed`). Per-run `warmup`, `iters`, and `encoded_bytes` are recorded in the exported CSV/JSONL files.

---

## Reproducing the Benchmarks

### Prerequisites

- **Rust**: `rustc >= 1.98` (required by `lance@v16.0.0-rc.1`)
- **Python**: Python `>= 3.10` with `pip install -r scripts/requirements.txt` (requires `numpy>=2.0.0`)
- **AWS S3 credentials**: The Rust harnesses use `object_store` (`AmazonS3Builder::from_env()`), which reads EC2 instance roles or standard AWS environment variables (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `AWS_REGION`), not plain `~/.aws/credentials` profiles alone. If you use an AWS CLI profile, export credentials before running:

```bash
eval "$(aws configure export-credentials --format env)"
```

### 1. Verify Published Tables & Checksums (Offline)

Re-verify all 599 exported run records (field-by-field CSV/JSONL parity, 81/81 cross-format SHA-256 groups, published `exact_arrow_values_passed` fields, and Table 6 medians):

```bash
python3 scripts/verify_tables.py
```

### 2. Build the Rust Benchmark Harnesses

All four harnesses pin exact upstream release tags/versions (`lance@v16.0.0-rc.1`, `vortex@0.97.0`, `parquet-rs 60.2.0`) with committed `Cargo.lock` files:

```bash
for crate in bench/lance-bench bench/parquet-bench bench/vortex-bench bench/planar-bench; do
  (cd "$crate" && cargo build --release --locked)
done
```

### 3. Prepare Public Datasets & Run Against Your Own S3 Bucket

Install Python dependencies (`pip install -r scripts/requirements.txt`) and ensure AWS CLI credentials are configured, then set `BENCH_S3_BUCKET` (your AWS S3 bucket in `BENCH_REGION`, default `us-west-2`) and `BENCH_WORK_DIR` (default `~/bench`):

```bash
# Download public sources and build all 7 canonical datasets into $BENCH_WORK_DIR/canonical
pip install -r scripts/requirements.txt
python3 scripts/prepare_datasets.py --dataset all

# Cross-format S3 suite (ingests all 4 datasets x 7 variants, then runs single + steady + tokens)
export BENCH_S3_BUCKET="your-bucket-name"
export BENCH_REGION="us-west-2"
python3 scripts/run_cross_format.py --phase all

# NYC Yellow Taxi 2025 (48.7M rows x 20 cols, S3 + local)
python3 scripts/run_taxi.py --phase all

# OXE Sparse Tensors & Cohere 1024d Embeddings (S3 + local; 10-rep take-256 on Cohere S3)
bash scripts/run_oxe_cohere.sh
```

| Directory | Contents |
|---|---|
| [`bench/lance-bench`](bench/lance-bench) | Lance 2.2 / 2.3 cross-format `Dataset` ingest & S3/local read harness (`lance@v16.0.0-rc.1`) |
| [`bench/parquet-bench`](bench/parquet-bench) | `parquet-rs 60.2.0` ingest & concurrent `OffsetIndex` read harness |
| [`bench/vortex-bench`](bench/vortex-bench) | `vortex@0.97.0` (`Default`, `Compact`, field-level `RA`) ingest & read harness |
| [`bench/planar-bench`](bench/planar-bench) | Lance 2.2 vs. 2.3 `lance-file` harness for OXE & Cohere `write`/`scan`/`take-256` (`BENCH_MEDIAN_TAKE_REPS=10`) |
| [`scripts/`](scripts) | Dataset prep scripts, cross-format / Taxi / OXE-Cohere runners, and `verify_tables.py` |
