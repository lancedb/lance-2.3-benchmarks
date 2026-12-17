#!/usr/bin/env python3
"""Download public sources and prepare all 7 canonical Lance 2.3 benchmark datasets.

Outputs under $BENCH_WORK_DIR/canonical (default: ~/bench/canonical):
  1. laion_100k.parquet           (100,000 rows, inline JPEGs from Leonardo6/laion10m)
  2. fineweb.parquet              (835,283 rows, web documents from HuggingFaceFW/fineweb)
  3. fineweb_tokens_2048.parquet  (131,072 rows x u32[2048] o200k_base tokens)
  4. openvid_real_mp4.parquet     (600 real HD MP4 clips from nkp37/OpenVid-1M)
  5. taxi_2025.parquet            (48,722,602 rows x 20 cols, full-year 2025 NYC Yellow Taxi)
  6. oxe-tensors-2048.arrow       (2,048 rows, decoded sparse RGB/depth tensors from OpenX-Embodiment)
  7. cohere-wiki-emb-1024.arrow   (500,000 rows x f32[1024] from CohereLabs/wikipedia-2023-11-embed-multilingual-v3)
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

# Third-party dependencies (see scripts/requirements.txt) are loaded after CLI parsing
# so `--help` works in any Python 3 environment.
np = pa = pq = requests = hf_hub_download = list_repo_files = None


def _load_deps() -> None:
    global np, pa, pq, requests, hf_hub_download, list_repo_files
    import numpy as _np
    import pyarrow as _pa
    import pyarrow.parquet as _pq
    import requests as _requests
    from huggingface_hub import hf_hub_download as _hf_dl, list_repo_files as _hf_ls

    np, pa, pq, requests = _np, _pa, _pq, _requests
    hf_hub_download, list_repo_files = _hf_dl, _hf_ls


SCRIPT_DIR = Path(__file__).resolve().parent
WORK_DIR = Path(os.environ.get("BENCH_WORK_DIR", Path.home() / "bench")).expanduser().resolve()
RAW_DIR = WORK_DIR / "raw"
CANON_DIR = WORK_DIR / "canonical"


def _parquet_complete(path: Path, expected_rows: int) -> bool:
    if not path.exists():
        return False
    try:
        return pq.ParquetFile(path).metadata.num_rows == expected_rows
    except Exception:
        return False


def _arrow_complete(path: Path, expected_rows: int) -> bool:
    if not path.exists():
        return False
    try:
        with pa.memory_map(str(path), "r") as src:
            reader = pa.ipc.open_file(src)
            total = sum(reader.get_batch(i).num_rows for i in range(reader.num_record_batches))
            return total == expected_rows
    except Exception:
        return False


def add_bench_cols(table, start_id: int = 0):
    n = table.num_rows
    row_ids = pa.array(range(start_id, start_id + n), type=pa.uint64())
    small_u64 = pa.array(
        [((start_id + i) * 11400714819323198485) & ((1 << 64) - 1) for i in range(n)],
        type=pa.uint64(),
    )
    return table.append_column("bench_row_id", row_ids).append_column("bench_small_u64", small_u64)


def prep_laion() -> None:
    out = CANON_DIR / "laion_100k.parquet"
    target = 100_000
    if _parquet_complete(out, target):
        print(f"[skip] {out} ({target:,} rows verified)")
        return
    t0 = time.time()
    laion_raw = RAW_DIR / "laion10m"
    laion_raw.mkdir(parents=True, exist_ok=True)
    for shard in ("00000.tar", "00001.tar"):
        if not (laion_raw / shard).exists():
            print(f"[download] Leonardo6/laion10m {shard} ...", flush=True)
            hf_hub_download(
                repo_id="Leonardo6/laion10m",
                filename=shard,
                repo_type="dataset",
                local_dir=str(laion_raw),
            )

    tars = sorted(glob.glob(str(laion_raw / "*.tar")))
    schema = pa.schema(
        [
            ("key", pa.string()),
            ("caption", pa.string()),
            ("image", pa.large_binary()),
            ("bench_row_id", pa.uint64()),
            ("bench_small_u64", pa.uint64()),
        ]
    )
    tmp = out.with_suffix(".parquet.partial")
    writer = pq.ParquetWriter(tmp, schema, compression="none")
    batch_sz = 2000
    keys, captions, images, row_ids, small_u64s = [], [], [], [], []
    written = 0

    def flush() -> None:
        nonlocal keys, captions, images, row_ids, small_u64s
        t = pa.Table.from_arrays(
            [
                pa.array(keys, type=pa.string()),
                pa.array(captions, type=pa.string()),
                pa.array(images, type=pa.large_binary()),
                pa.array(row_ids, type=pa.uint64()),
                pa.array(small_u64s, type=pa.uint64()),
            ],
            schema=schema,
        )
        writer.write_table(t)
        keys, captions, images, row_ids, small_u64s = [], [], [], [], []

    for tar_path in tars:
        if written >= target:
            break
        cur_stem = None
        cur_cap = None
        cur_img = None
        with tarfile.open(tar_path, "r") as tf:
            for member in tf:
                if written >= target:
                    break
                if not member.isfile():
                    continue
                name = os.path.basename(member.name)
                if "." not in name:
                    continue
                stem = name.split(".", 1)[0]
                if cur_stem is not None and stem != cur_stem:
                    if cur_img is not None:
                        keys.append(cur_stem)
                        captions.append(cur_cap or "")
                        images.append(cur_img)
                        row_ids.append(written)
                        small_u64s.append((written * 11400714819323198485) & ((1 << 64) - 1))
                        written += 1
                        if len(keys) >= batch_sz:
                            flush()
                    cur_cap = None
                    cur_img = None
                cur_stem = stem
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                data = extracted.read()
                if name.endswith(".txt"):
                    cur_cap = data.decode("utf-8", errors="replace")
                elif any(name.endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".webp")):
                    cur_img = data
            if cur_stem is not None and cur_img is not None and written < target:
                keys.append(cur_stem)
                captions.append(cur_cap or "")
                images.append(cur_img)
                row_ids.append(written)
                small_u64s.append((written * 11400714819323198485) & ((1 << 64) - 1))
                written += 1
    if keys:
        flush()
    writer.close()
    assert written == target and _parquet_complete(tmp, target), f"laion_100k row count mismatch: {written}/{target}"
    tmp.replace(out)
    print(f"[ok] laion_100k: {written:,} rows, {out.stat().st_size / 1e6:.1f} MB ({time.time() - t0:.1f}s)")


def prep_fineweb() -> None:
    out = CANON_DIR / "fineweb.parquet"
    target = 835_283
    if _parquet_complete(out, target):
        print(f"[skip] {out} ({target:,} rows verified)")
        return
    t0 = time.time()
    fw_raw = RAW_DIR / "fineweb"
    src = fw_raw / "sample/10BT/000_00000.parquet"
    if not src.exists():
        print("[download] HuggingFaceFW/fineweb sample/10BT/000_00000.parquet ...", flush=True)
        hf_hub_download(
            repo_id="HuggingFaceFW/fineweb",
            filename="sample/10BT/000_00000.parquet",
            repo_type="dataset",
            local_dir=str(fw_raw),
        )
    pf = pq.ParquetFile(src)
    tmp = out.with_suffix(".parquet.partial")
    writer = None
    written = 0
    for batch in pf.iter_batches(batch_size=16384):
        if written >= target:
            break
        take = min(batch.num_rows, target - written)
        if take < batch.num_rows:
            batch = batch.slice(0, take)
        t = add_bench_cols(pa.Table.from_batches([batch]), start_id=written)
        if writer is None:
            writer = pq.ParquetWriter(tmp, t.schema, compression="zstd")
        writer.write_table(t)
        written += take
    assert writer is not None
    writer.close()
    assert written == target and _parquet_complete(tmp, target), f"fineweb row count mismatch: {written}/{target}"
    tmp.replace(out)
    print(f"[ok] fineweb: {written:,} rows, {out.stat().st_size / 1e6:.1f} MB ({time.time() - t0:.1f}s)")


def prep_tokens() -> None:
    out = CANON_DIR / "fineweb_tokens_2048.parquet"
    target_seqs = 131_072
    if _parquet_complete(out, target_seqs):
        print(f"[skip] {out} ({target_seqs:,} rows verified)")
        return
    prep_fineweb()
    import tiktoken

    t0 = time.time()
    enc = tiktoken.get_encoding("o200k_base")
    pf = pq.ParquetFile(CANON_DIR / "fineweb.parquet")
    seq_len = 2048
    schema = pa.schema(
        [
            pa.field("seq_id", pa.uint64(), nullable=False),
            pa.field("tokens", pa.list_(pa.field("element", pa.uint32()), seq_len), nullable=False),
        ]
    )
    tmp = out.with_suffix(".parquet.partial")
    writer = pq.ParquetWriter(tmp, schema, compression="zstd")
    buf: list[int] = []
    written = 0
    chunk_seqs = 4096

    for batch in pf.iter_batches(batch_size=4096, columns=["text"]):
        if written >= target_seqs:
            break
        texts = batch.column(0).to_pylist()
        for toks in enc.encode_ordinary_batch(texts):
            buf.extend(toks)
            buf.append(enc.eot_token)
            if len(buf) >= chunk_seqs * seq_len:
                n_emit = min(len(buf) // seq_len, target_seqs - written)
                arr = np.asarray(buf[: n_emit * seq_len], dtype=np.uint32)
                buf = buf[n_emit * seq_len :]
                seq_ids = pa.array(range(written, written + n_emit), type=pa.uint64())
                fsl = pa.FixedSizeListArray.from_arrays(pa.array(arr, type=pa.uint32()), seq_len)
                writer.write_table(pa.Table.from_arrays([seq_ids, fsl], schema=schema))
                written += n_emit
                if written >= target_seqs:
                    break
    if written < target_seqs and len(buf) >= seq_len:
        n_emit = min(len(buf) // seq_len, target_seqs - written)
        arr = np.asarray(buf[: n_emit * seq_len], dtype=np.uint32)
        seq_ids = pa.array(range(written, written + n_emit), type=pa.uint64())
        fsl = pa.FixedSizeListArray.from_arrays(pa.array(arr, type=pa.uint32()), seq_len)
        writer.write_table(pa.Table.from_arrays([seq_ids, fsl], schema=schema))
        written += n_emit
    writer.close()
    assert written == target_seqs and _parquet_complete(tmp, target_seqs), f"tokens row count mismatch: {written}/{target_seqs}"
    tmp.replace(out)
    print(f"[ok] fineweb_tokens_2048: {written:,} rows, {out.stat().st_size / 1e6:.1f} MB ({time.time() - t0:.1f}s)")


def prep_openvid() -> None:
    out = CANON_DIR / "openvid_real_mp4.parquet"
    target = 600
    if _parquet_complete(out, target):
        print(f"[skip] {out} ({target:,} rows verified)")
        return
    ov_raw = RAW_DIR / "openvid"
    csv_path = ov_raw / "data/train/OpenVid-1M.csv"
    if not csv_path.exists():
        print("[download] nkp37/OpenVid-1M data/train/OpenVid-1M.csv ...", flush=True)
        hf_hub_download(
            repo_id="nkp37/OpenVid-1M",
            filename="data/train/OpenVid-1M.csv",
            repo_type="dataset",
            local_dir=str(ov_raw),
        )
    tmp = out.with_suffix(".parquet.partial")
    env = os.environ.copy()
    env["BENCH_WORK_DIR"] = str(WORK_DIR)
    env["OPENVID_OUT"] = str(tmp)
    subprocess.run([sys.executable, str(SCRIPT_DIR / "prepare_real_openvid_mp4.py")], env=env, check=True)
    assert _parquet_complete(tmp, target), f"openvid_real_mp4 row count mismatch (expected {target})"
    tmp.replace(out)


def prep_taxi() -> None:
    out = CANON_DIR / "taxi_2025.parquet"
    expected_rows = 48_722_602
    if _parquet_complete(out, expected_rows):
        print(f"[skip] {out} ({expected_rows:,} rows verified)")
        return
    t0 = time.time()
    taxi_raw = RAW_DIR / "taxi_2025"
    taxi_raw.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [
            ("VendorID", pa.int32()),
            ("tpep_pickup_datetime", pa.timestamp("us")),
            ("tpep_dropoff_datetime", pa.timestamp("us")),
            ("passenger_count", pa.int64()),
            ("trip_distance", pa.float64()),
            ("RatecodeID", pa.int64()),
            ("store_and_fwd_flag", pa.large_string()),
            ("PULocationID", pa.int32()),
            ("DOLocationID", pa.int32()),
            ("payment_type", pa.int64()),
            ("fare_amount", pa.float64()),
            ("extra", pa.float64()),
            ("mta_tax", pa.float64()),
            ("tip_amount", pa.float64()),
            ("tolls_amount", pa.float64()),
            ("improvement_surcharge", pa.float64()),
            ("total_amount", pa.float64()),
            ("congestion_surcharge", pa.float64()),
            ("Airport_fee", pa.float64()),
            ("cbd_congestion_fee", pa.float64()),
        ]
    )
    tmp = out.with_suffix(".parquet.partial")
    writer = pq.ParquetWriter(tmp, schema, compression="zstd")
    total_rows = 0
    for month in range(1, 13):
        fn = f"yellow_tripdata_2025-{month:02d}.parquet"
        local = taxi_raw / fn
        if not local.exists():
            url = f"https://d37ci6vzurychx.cloudfront.net/trip-data/{fn}"
            print(f"[download] {url} ...", flush=True)
            part = local.with_suffix(".partial")
            with requests.get(url, stream=True, timeout=(30, 180)) as resp:
                resp.raise_for_status()
                with part.open("wb") as fh:
                    for chunk in resp.iter_content(1024 * 1024):
                        fh.write(chunk)
            part.rename(local)
        pf = pq.ParquetFile(local)
        for batch in pf.iter_batches(batch_size=131072):
            tbl = pa.Table.from_batches([batch])
            cols = [tbl.column(f.name).cast(f.type) for f in schema]
            writer.write_table(pa.Table.from_arrays(cols, schema=schema))
            total_rows += batch.num_rows
    writer.close()
    assert total_rows == expected_rows and _parquet_complete(tmp, expected_rows), f"taxi_2025 row count mismatch: {total_rows}/{expected_rows}"
    tmp.replace(out)
    print(f"[ok] taxi_2025: {total_rows:,} rows, {out.stat().st_size / 1e6:.1f} MB ({time.time() - t0:.1f}s)")


def prep_oxe() -> None:
    out = CANON_DIR / "oxe-tensors-2048.arrow"
    target = 2048
    if _arrow_complete(out, target):
        print(f"[skip] {out} ({target:,} rows verified)")
        return
    oxe_work = RAW_DIR / "oxe_work"
    (oxe_work / "data").mkdir(parents=True, exist_ok=True)
    (oxe_work / "results").mkdir(parents=True, exist_ok=True)
    if not _arrow_complete(oxe_work / "data/oxe.arrow", 32768):
        subprocess.run([sys.executable, str(SCRIPT_DIR / "prepare_oxe.py")], cwd=str(oxe_work), check=True)
    tmp = out.with_suffix(".arrow.partial")
    env = os.environ.copy()
    env["OXE_ROWS"] = str(target)
    env["OXE_INPUT"] = str((oxe_work / "data/oxe.arrow").resolve())
    env["OXE_OUTPUT"] = str(tmp.resolve())
    subprocess.run([sys.executable, str(SCRIPT_DIR / "prepare_oxe_tensors.py")], cwd=str(oxe_work), env=env, check=True)
    assert _arrow_complete(tmp, target), f"oxe-tensors-2048 row count mismatch (expected {target})"
    tmp.replace(out)


def prep_cohere() -> None:
    out = CANON_DIR / "cohere-wiki-emb-1024.arrow"
    target = 500_000
    if _arrow_complete(out, target):
        print(f"[skip] {out} ({target:,} rows verified)")
        return
    t0 = time.time()
    repo_id = "CohereLabs/wikipedia-2023-11-embed-multilingual-v3"
    cohere_raw = RAW_DIR / "cohere_wiki"
    cohere_raw.mkdir(parents=True, exist_ok=True)
    shards = sorted(f for f in list_repo_files(repo_id, repo_type="dataset") if f.startswith("en/") and f.endswith(".parquet"))
    schema = pa.schema(
        [
            pa.field("id", pa.string(), nullable=False),
            pa.field("title", pa.string(), nullable=False),
            pa.field("text", pa.string(), nullable=False),
            pa.field("emb", pa.list_(pa.field("item", pa.float32()), 1024), nullable=False),
        ]
    )
    tmp = out.with_suffix(".arrow.partial")
    written = 0
    with pa.OSFile(str(tmp), "wb") as sink, pa.ipc.new_file(sink, schema) as writer:
        for shard in shards:
            if written >= target:
                break
            local = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=shard,
                    repo_type="dataset",
                    local_dir=str(cohere_raw),
                )
            )
            pf = pq.ParquetFile(local)
            for batch in pf.iter_batches(batch_size=8192, columns=["_id", "title", "text", "emb"]):
                if written >= target:
                    break
                take = min(batch.num_rows, target - written)
                if take < batch.num_rows:
                    batch = batch.slice(0, take)
                ids = batch.column("_id").cast(pa.string())
                titles = batch.column("title").cast(pa.string())
                texts = batch.column("text").cast(pa.string())
                embs_np = np.asarray(batch.column("emb").to_pylist(), dtype=np.float32)
                assert embs_np.shape == (take, 1024)
                embs = pa.FixedSizeListArray.from_arrays(pa.array(embs_np.ravel(), type=pa.float32()), 1024)
                writer.write_batch(pa.RecordBatch.from_arrays([ids, titles, texts, embs], schema=schema))
                written += take
    assert written == target and _arrow_complete(tmp, target), f"cohere row count mismatch: {written}/{target}"
    tmp.replace(out)
    print(f"[ok] cohere-wiki-emb-1024: {written:,} rows, {out.stat().st_size / 1e6:.1f} MB ({time.time() - t0:.1f}s)")


BUILDERS = {
    "laion": prep_laion,
    "fineweb": prep_fineweb,
    "tokens": prep_tokens,
    "openvid": prep_openvid,
    "taxi": prep_taxi,
    "oxe": prep_oxe,
    "cohere": prep_cohere,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare canonical Lance 2.3 benchmark datasets.")
    parser.add_argument(
        "--dataset",
        default="all",
        choices=["all", *BUILDERS.keys()],
        help="Dataset to prepare (default: all)",
    )
    args = parser.parse_args()
    _load_deps()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CANON_DIR.mkdir(parents=True, exist_ok=True)
    targets = list(BUILDERS.keys()) if args.dataset == "all" else [args.dataset]
    for name in targets:
        print(f"=== Preparing {name} ===", flush=True)
        BUILDERS[name]()


if __name__ == "__main__":
    main()
