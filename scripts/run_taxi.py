#!/usr/bin/env python3
"""Unified m8g.xlarge NYC Yellow Taxi 2025 (48.7M rows x 20 cols) benchmark.

Runs on AWS m8g.xlarge against AWS S3 and the local EBS-backed filesystem, measuring:
  1. Storage size (exact local == S3 byte size)
  2. S3 Full Scan (20 columns, warmup=1, iters=5, 3 balanced-group rotated rounds)
  3. Local Warmed Full Scan (20 columns, warmup=1, iters=5, 3 balanced-group rotated rounds)
  4. S3 k=1 point lookup and C=32 Batch-32 concurrent random access

Enforces exact row count (48,722,602) and 7/7 cross-format bit-for-bit SHA-256 parity
across all variants on every round and across S3 vs Local.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

BUCKET = os.environ.get("BENCH_S3_BUCKET", "your-benchmark-bucket")
REGION = os.environ.get("BENCH_REGION", "us-west-2")
os.environ["AWS_REGION"] = REGION
os.environ["AWS_DEFAULT_REGION"] = REGION
EXPECTED_ROWS = 48_722_602

TAXI_COLS = (
    "VendorID,tpep_pickup_datetime,tpep_dropoff_datetime,passenger_count,"
    "trip_distance,RatecodeID,store_and_fwd_flag,PULocationID,DOLocationID,"
    "payment_type,fare_amount,extra,mta_tax,tip_amount,tolls_amount,"
    "improvement_surcharge,total_amount,congestion_surcharge,Airport_fee,"
    "cbd_congestion_fee"
)

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = Path(os.environ.get("BENCH_WORK_DIR", Path.home() / "bench"))
CANONICAL_PARQUET = BENCH_DIR / "canonical" / "taxi_2025.parquet"
LOCAL_DATA_DIR = BENCH_DIR / "taxi_local"
OUT_DIR = Path(os.environ.get("BENCH_OUT_DIR", BENCH_DIR / "results" / "taxi"))

BIN_LANCE = Path(os.environ.get("BENCH_LN_BIN", REPO_ROOT / "bench/lance-bench/target/release/bench-lance-23final"))
BIN_PARQUET = Path(os.environ.get("BENCH_PQ_BIN", REPO_ROOT / "bench/parquet-bench/target/release/bench-parquet"))
BIN_VORTEX = Path(os.environ.get("BENCH_VX_BIN", REPO_ROOT / "bench/vortex-bench/target/release/vortex-track-b-bench"))

VARIANTS: dict[str, dict[str, Any]] = {
    "ln_v22": {
        "group": "lance",
        "local": LOCAL_DATA_DIR / "taxi_2025_v22.lance",
        "s3": f"s3://{BUCKET}/lance/taxi_2025_v22.lance",
        "is_dir": True,
    },
    "ln_v23": {
        "group": "lance",
        "local": LOCAL_DATA_DIR / "taxi_2025_v23.lance",
        "s3": f"s3://{BUCKET}/lance/taxi_2025_v23.lance",
        "is_dir": True,
    },
    "pq_zstd": {
        "group": "parquet",
        "local": LOCAL_DATA_DIR / "taxi_2025_zstd.parquet",
        "s3": f"s3://{BUCKET}/parquet/taxi_2025_zstd.parquet",
        "is_dir": False,
    },
    "pq_snappy": {
        "group": "parquet",
        "local": LOCAL_DATA_DIR / "taxi_2025_snappy.parquet",
        "s3": f"s3://{BUCKET}/parquet/taxi_2025_snappy.parquet",
        "is_dir": False,
    },
    "vx_def": {
        "group": "vortex",
        "local": LOCAL_DATA_DIR / "taxi_2025_default.vortex",
        "s3": f"s3://{BUCKET}/vortex/taxi_2025_default.vortex",
        "is_dir": False,
    },
    "vx_cmp": {
        "group": "vortex",
        "local": LOCAL_DATA_DIR / "taxi_2025_compact.vortex",
        "s3": f"s3://{BUCKET}/vortex/taxi_2025_compact.vortex",
        "is_dir": False,
    },
    "vx_ra": {
        "group": "vortex",
        "local": LOCAL_DATA_DIR / "taxi_2025_ra.vortex",
        "s3": f"s3://{BUCKET}/vortex/taxi_2025_ra.vortex",
        "is_dir": False,
    },
}

# 3 balanced-group rotated rounds (each format group takes turns at 1st / 2nd / 3rd,
# and internal order within each group rotates across rounds).
ROUND_ORDERS: dict[int, list[str]] = {
    1: ["ln_v22", "ln_v23", "pq_zstd", "pq_snappy", "vx_def", "vx_cmp", "vx_ra"],
    2: ["pq_snappy", "pq_zstd", "vx_cmp", "vx_ra", "vx_def", "ln_v23", "ln_v22"],
    3: ["vx_ra", "vx_def", "vx_cmp", "ln_v22", "ln_v23", "pq_zstd", "pq_snappy"],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def dir_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            total += (Path(root) / fn).stat().st_size
    return total


def s3_size_bytes(s3_uri: str, is_dir: bool) -> int:
    prefix = s3_uri.rstrip("/") + ("/" if is_dir else "")
    cmd = ["aws", "s3", "ls", "--summarize", "--recursive", prefix]
    out = subprocess.check_output(cmd, text=True)
    for line in reversed(out.splitlines()):
        line = line.strip()
        if line.startswith("Total Size:"):
            return int(line.split(":", 1)[1].strip())
    raise RuntimeError(f"Could not parse Total Size for {s3_uri}:\n{out}")


def run_cmd(cmd: list[str], capture_json: bool = False) -> Any:
    print(f"+ {' '.join(cmd)}", flush=True)
    t0 = time.monotonic()
    if not capture_json:
        subprocess.run(cmd, check=True)
        print(f"  done in {time.monotonic() - t0:.1f}s", flush=True)
        return None
    proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    dt = time.monotonic() - t0
    if proc.stderr.strip():
        print(f"  [stderr] {proc.stderr.strip()[:400]}", flush=True)
    text = proc.stdout.strip()
    start = text.find("{")
    if start < 0:
        raise RuntimeError(f"No JSON object in stdout:\n{text[:500]}")
    data = json.loads(text[start:])
    print(
        f"  done in {dt:.1f}s | p50={data.get('p50_ms', 0):.1f}ms rows={data.get('rows_verified')} sha={str(data.get('sha256', ''))[:12]}",
        flush=True,
    )
    return data


def phase_ingest(force: bool) -> None:
    LOCAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    assert CANONICAL_PARQUET.exists(), f"Missing canonical parquet: {CANONICAL_PARQUET}"

    ingest_cmds: dict[str, list[str]] = {
        "ln_v22": [
            str(BIN_LANCE),
            "ingest",
            "--input",
            str(CANONICAL_PARQUET),
            "--output",
            str(VARIANTS["ln_v22"]["local"]),
            "--version",
            "2.2",
            "--max-rows-per-file",
            "100000000",
        ],
        "ln_v23": [
            str(BIN_LANCE),
            "ingest",
            "--input",
            str(CANONICAL_PARQUET),
            "--output",
            str(VARIANTS["ln_v23"]["local"]),
            "--version",
            "2.3",
            "--max-rows-per-file",
            "100000000",
        ],
        "pq_zstd": [
            str(BIN_PARQUET),
            "ingest",
            "--input",
            str(CANONICAL_PARQUET),
            "--output",
            str(VARIANTS["pq_zstd"]["local"]),
            "--profile",
            "zstd",
        ],
        "pq_snappy": [
            str(BIN_PARQUET),
            "ingest",
            "--input",
            str(CANONICAL_PARQUET),
            "--output",
            str(VARIANTS["pq_snappy"]["local"]),
            "--profile",
            "snappy",
        ],
        "vx_def": [
            str(BIN_VORTEX),
            "ingest",
            "--input",
            str(CANONICAL_PARQUET),
            "--output",
            str(VARIANTS["vx_def"]["local"]),
            "--profile",
            "default",
        ],
        "vx_cmp": [
            str(BIN_VORTEX),
            "ingest",
            "--input",
            str(CANONICAL_PARQUET),
            "--output",
            str(VARIANTS["vx_cmp"]["local"]),
            "--profile",
            "compact",
        ],
        "vx_ra": [
            str(BIN_VORTEX),
            "ingest",
            "--input",
            str(CANONICAL_PARQUET),
            "--output",
            str(VARIANTS["vx_ra"]["local"]),
            "--profile",
            "ra",
            "--row-block-size",
            "1024",
            "--data-block-target-bytes",
            "65536",
        ],
    }

    sizes: dict[str, dict[str, int]] = {}
    for vid, spec in VARIANTS.items():
        local_path: Path = spec["local"]
        s3_uri: str = spec["s3"]
        is_dir: bool = spec["is_dir"]
        ingest_report = OUT_DIR / f"ingest_{vid}.json"

        if force or not local_path.exists() or not ingest_report.exists():
            if local_path.exists():
                if local_path.is_dir():
                    subprocess.run(["rm", "-rf", str(local_path)], check=True)
                else:
                    local_path.unlink()
            print(f"\n=== Ingest {vid} ===", flush=True)
            data = run_cmd(ingest_cmds[vid], capture_json=True)
            ingest_report.write_text(json.dumps(data, indent=2) + "\n")

            if is_dir:
                run_cmd(["aws", "s3", "rm", "--recursive", s3_uri])
                run_cmd(["aws", "s3", "sync", str(local_path), s3_uri, "--only-show-errors"])
            else:
                run_cmd(["aws", "s3", "cp", str(local_path), s3_uri, "--only-show-errors"])
        else:
            print(f"=== Ingest {vid}: cached locally ===", flush=True)

        local_sz = dir_size_bytes(local_path)
        s3_sz = s3_size_bytes(s3_uri, is_dir)
        if local_sz != s3_sz:
            print(f"  size mismatch for {vid}: local={local_sz} != s3={s3_sz}, re-uploading...", flush=True)
            if is_dir:
                run_cmd(["aws", "s3", "rm", "--recursive", s3_uri])
                run_cmd(["aws", "s3", "sync", str(local_path), s3_uri, "--only-show-errors"])
            else:
                run_cmd(["aws", "s3", "cp", str(local_path), s3_uri, "--only-show-errors"])
            s3_sz = s3_size_bytes(s3_uri, is_dir)
            assert local_sz == s3_sz, f"Size still mismatched for {vid}: local={local_sz}, s3={s3_sz}"

        sizes[vid] = {"local_bytes": local_sz, "s3_bytes": s3_sz}
        print(f"  {vid}: {local_sz / (1024**3):.4f} GiB ({local_sz:,} bytes) [local == S3 verified]", flush=True)

    (OUT_DIR / "taxi_sizes.json").write_text(json.dumps(sizes, indent=2) + "\n")
    print("\n=== ALL 7 TAXI VARIANTS INGESTED & SYNCED ===", flush=True)


def build_scan_cmd(vid: str, storage: str, iters: int, warmup: int) -> list[str]:
    spec = VARIANTS[vid]
    path = spec["s3"] if storage == "s3" else str(spec["local"])
    label = f"taxi_{storage}_{vid}"
    group = spec["group"]
    if group == "lance":
        return [
            str(BIN_LANCE),
            "bench",
            "--path",
            path,
            "--storage",
            storage,
            "--api",
            "dataset-take",
            "--workload",
            "scan-meta",
            "--column",
            TAXI_COLS,
            "--iters",
            str(iters),
            "--warmup",
            str(warmup),
            "--label",
            label,
        ]
    if group == "parquet":
        return [
            str(BIN_PARQUET),
            "bench",
            "--path",
            path,
            "--storage",
            storage,
            "--mode",
            "default",
            "--workload",
            "scan-meta",
            "--column",
            TAXI_COLS,
            "--iters",
            str(iters),
            "--warmup",
            str(warmup),
            "--scan-concurrency",
            "8",
            "--region",
            REGION,
            "--label",
            label,
        ]
    if group == "vortex":
        return [
            str(BIN_VORTEX),
            "bench",
            "--path",
            path,
            "--storage",
            storage,
            "--coalesce",
            "default",
            "--workload",
            "scan-meta",
            "--column",
            TAXI_COLS,
            "--iters",
            str(iters),
            "--warmup",
            str(warmup),
            "--region",
            REGION,
            "--label",
            label,
        ]
    raise ValueError(f"Unknown group {group}")


def phase_bench(rounds: list[int], storages: list[str], iters: int, warmup: int, resume: bool) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bin_shas = {
        "lance": sha256_file(BIN_LANCE),
        "parquet": sha256_file(BIN_PARQUET),
        "vortex": sha256_file(BIN_VORTEX),
    }

    expected_sha: str | None = None
    for rnd in rounds:
        order = ROUND_ORDERS[rnd]
        for storage in storages:
            print(f"\n================ ROUND {rnd} · {storage.upper()} FULL SCAN ================", flush=True)
            round_shas: dict[str, str] = {}
            for vid in order:
                out_file = OUT_DIR / f"r{rnd}_taxi_{storage}_{vid}.json"
                expected_bin_sha = bin_shas[VARIANTS[vid]["group"]]
                data = None
                if resume and out_file.exists():
                    try:
                        cand = json.loads(out_file.read_text())
                        meta = cand.get("_meta", {})
                        if (
                            meta.get("binary_sha256") == expected_bin_sha
                            and meta.get("iters") == iters
                            and meta.get("warmup") == warmup
                            and cand.get("rows_total") == EXPECTED_ROWS
                            and cand.get("rows_verified") == EXPECTED_ROWS
                            and len(str(cand.get("sha256", ""))) == 64
                        ):
                            data = cand
                            print(
                                f"  [resume] {out_file.name}: p50={data['p50_ms']:.1f}ms sha={data['sha256'][:12]}",
                                flush=True,
                            )
                    except Exception:
                        data = None

                if data is None:
                    cmd = build_scan_cmd(vid, storage, iters=iters, warmup=warmup)
                    data = run_cmd(cmd, capture_json=True)
                    assert data["rows_total"] == EXPECTED_ROWS, f"rows_total mismatch: {data['rows_total']}"
                    assert data["rows_verified"] == EXPECTED_ROWS, f"rows_verified mismatch: {data['rows_verified']}"
                    data["_meta"] = {
                        "round": rnd,
                        "variant": vid,
                        "storage": storage,
                        "iters": iters,
                        "warmup": warmup,
                        "binary_sha256": expected_bin_sha,
                        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    }
                    out_file.write_text(json.dumps(data, indent=2) + "\n")

                sha = data["sha256"]
                round_shas[vid] = sha
                if expected_sha is None:
                    expected_sha = sha
                elif sha != expected_sha:
                    raise RuntimeError(
                        f"SHA-256 MISMATCH on r{rnd} {storage} {vid}: got {sha}, expected {expected_sha}"
                    )

            print(
                f"  [PARITY OK] Round {rnd} {storage.upper()}: 7/7 identical SHA-256 = {expected_sha}",
                flush=True,
            )

    print("\n=== ALL TAXI SCAN ROUNDS COMPLETE (100% 7/7 SHA-256 PARITY) ===", flush=True)


def build_ra_cmd(vid: str, workload_kind: str, iters: int, warmup: int, seed: int) -> list[str]:
    spec = VARIANTS[vid]
    path = spec["s3"]
    group = spec["group"]
    label = f"taxi_{workload_kind}_{vid}"
    if workload_kind == "k1":
        wl_args = ["--workload", "random-take"]
    elif workload_kind == "b32_c32":
        wl_args = [
            "--workload",
            "concurrent-range-take",
            "--batch-min",
            "32",
            "--batch-max",
            "32",
            "--concurrency",
            "32",
        ]
    else:
        raise ValueError(f"Unknown workload_kind {workload_kind}")

    common = [
        "--path",
        path,
        "--storage",
        "s3",
        *wl_args,
        "--column",
        TAXI_COLS,
        "--iters",
        str(iters),
        "--warmup",
        str(warmup),
        "--seed",
        str(seed),
        "--label",
        label,
    ]
    if group == "lance":
        return [str(BIN_LANCE), "bench", "--api", "dataset-take", *common]
    if group == "parquet":
        return [str(BIN_PARQUET), "bench", "--mode", "zstd-oi", "--region", REGION, *common]
    if group == "vortex":
        co = "zero-gap" if vid == "vx_ra" else "default"
        return [str(BIN_VORTEX), "bench", "--coalesce", co, "--region", REGION, *common]
    raise ValueError(f"Unknown group {group}")


def phase_ra(rounds: list[int], resume: bool) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bin_shas = {
        "lance": sha256_file(BIN_LANCE),
        "parquet": sha256_file(BIN_PARQUET),
        "vortex": sha256_file(BIN_VORTEX),
    }
    specs = [
        ("k1", 40, 8, 42, 40),
        ("b32_c32", 160, 32, 42, 160 * 32),
    ]
    for workload_kind, iters, warmup, seed, expected_rows_verified in specs:
        expected_sha: str | None = None
        for rnd in rounds:
            order = ROUND_ORDERS[rnd]
            print(f"\n================ ROUND {rnd} · TAXI S3 {workload_kind.upper()} ================", flush=True)
            for vid in order:
                out_file = OUT_DIR / f"r{rnd}_taxi_{workload_kind}_{vid}.json"
                expected_bin_sha = bin_shas[VARIANTS[vid]["group"]]
                data = None
                if resume and out_file.exists():
                    try:
                        cand = json.loads(out_file.read_text())
                        meta = cand.get("_meta", {})
                        if (
                            meta.get("binary_sha256") == expected_bin_sha
                            and meta.get("iters") == iters
                            and meta.get("warmup") == warmup
                            and meta.get("seed") == seed
                            and cand.get("rows_total") == EXPECTED_ROWS
                            and cand.get("rows_verified") == expected_rows_verified
                            and len(str(cand.get("sha256", ""))) == 64
                        ):
                            data = cand
                            print(
                                f"  [resume] {out_file.name}: p50={data['p50_ms']:.1f}ms qps={data['qps']:.1f} sha={data['sha256'][:12]}",
                                flush=True,
                            )
                    except Exception:
                        data = None

                if data is None:
                    cmd = build_ra_cmd(vid, workload_kind, iters=iters, warmup=warmup, seed=seed)
                    data = run_cmd(cmd, capture_json=True)
                    assert data["rows_total"] == EXPECTED_ROWS, f"rows_total mismatch: {data['rows_total']}"
                    assert (
                        data["rows_verified"] == expected_rows_verified
                    ), f"rows_verified mismatch: {data['rows_verified']} != {expected_rows_verified}"
                    data["_meta"] = {
                        "round": rnd,
                        "variant": vid,
                        "workload_kind": workload_kind,
                        "iters": iters,
                        "warmup": warmup,
                        "seed": seed,
                        "binary_sha256": expected_bin_sha,
                        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    }
                    out_file.write_text(json.dumps(data, indent=2) + "\n")

                sha = data["sha256"]
                if expected_sha is None:
                    expected_sha = sha
                elif sha != expected_sha:
                    raise RuntimeError(
                        f"SHA-256 MISMATCH on r{rnd} {workload_kind} {vid}: got {sha}, expected {expected_sha}"
                    )

            print(
                f"  [PARITY OK] Round {rnd} {workload_kind.upper()}: 7/7 identical SHA-256 = {expected_sha}",
                flush=True,
            )

    print("\n=== ALL TAXI S3 RA ROUNDS COMPLETE (100% 7/7 SHA-256 PARITY) ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["ingest", "bench", "ra", "all"], default="all")
    ap.add_argument("--rounds", default="1,2,3")
    ap.add_argument("--storages", default="s3,local")
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--force-ingest", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    rounds = [int(x.strip()) for x in args.rounds.split(",") if x.strip()]
    storages = [x.strip() for x in args.storages.split(",") if x.strip()]

    if args.phase in ("ingest", "all"):
        phase_ingest(force=args.force_ingest)
    if args.phase in ("bench", "all"):
        phase_bench(rounds=rounds, storages=storages, iters=args.iters, warmup=args.warmup, resume=args.resume)
    if args.phase in ("ra", "all"):
        phase_ra(rounds=rounds, resume=args.resume)


if __name__ == "__main__":
    main()
