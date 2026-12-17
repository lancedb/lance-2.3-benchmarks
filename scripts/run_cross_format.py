#!/usr/bin/env python3
"""Cross-Format S3 Multimodal & Concurrent Dataloader Benchmark Runner.

Runs same-window, 3-round balanced-group rotated S3 comparisons across:
  - Lance 2.3 (stock default) & Lance 2.2 (on FineWeb-Tokens-2048)
  - Parquet (Zstd + RA-tuned Opt50k/Opt8k)
  - Vortex 0.97.0 (Default + Compact + field-level RA-tuned with zero-gap coalescing)

Datasets (all real public production workloads on m8g.xlarge, AWS S3 us-west-2):
  1. LAION-100K (6.3 GB real JPEGs): metadata scan, single-image k=1, Batch-32, C=1..32
  2. FineWeb-835K (1.3 GB real web docs): metadata scan, u64 point lookup, Batch 20-49, C=1..32
  3. OpenVid-1M (1.8 GB real MP4 streams): metadata scan, 64 KiB clip prefix slice
  4. FineWeb-Tokens-2048 (1.07 GB pure fixed-width u32[2048] LLM tokens): full scan, Batch-32, C=1..32

Enforces build provenance, S3 input ETag/size tracking, atomic candidate acceptance,
symmetric failure/SIGKILL accounting across all formats, exact row-count validation,
and cross-format prefix_sha256 (all variants) + full sha256 (equal-iter groups) parity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = Path(os.environ.get("BENCH_WORK_DIR", Path.home() / "bench"))
REGION = os.environ.get("BENCH_REGION", "us-west-2")
os.environ["AWS_REGION"] = REGION
os.environ["AWS_DEFAULT_REGION"] = REGION
S3_BUCKET = f"s3://{os.environ.get('BENCH_S3_BUCKET', 'your-benchmark-bucket')}"
S3_LN = f"{S3_BUCKET}/lance"
S3_PQ = f"{S3_BUCKET}/parquet"
S3_VX = f"{S3_BUCKET}/vortex"

CANON_DIR = Path(os.environ.get("BENCH_CANON_DIR", BENCH_DIR / "canonical"))
LN_BIN = Path(os.environ.get("BENCH_LN_BIN", REPO_ROOT / "bench/lance-bench/target/release/bench-lance-23final"))
PQ_BIN = Path(os.environ.get("BENCH_PQ_BIN", REPO_ROOT / "bench/parquet-bench/target/release/bench-parquet"))
VX_BIN = Path(
    os.environ.get(
        "BENCH_VX_BIN",
        REPO_ROOT / "bench/vortex-bench/target/release/vortex-track-b-bench",
    )
)
OUT_DIR = Path(
    os.environ.get("BENCH_OUT_DIR", BENCH_DIR / "results" / "cross_format")
)

EXPECTED_VORTEX_SOURCE = (
    "git+https://github.com/vortex-data/vortex.git?tag=0.97.0#390302a43979701c9f59c015291237ea6e85da44"
)
EXPECTED_OBJECT_STORE_VERSION = "0.14.2"
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

LAION_META = "key,caption,bench_small_u64"
FW_META = "id,date,language,language_score,token_count,bench_small_u64"
OVMP4_META = "video_id,caption,aesthetic_score,motion_score,camera_motion,frames,fps,duration_s,size_bytes"

# Vortex ingest matrix: (ds_key, canon_parquet, profile, blob_col, row_block_size, data_block_target_bytes, no_target)
# RA uses field-level WriteStrategyBuilder::with_field_writer on media/text payload columns so
# metadata columns retain fast 8192-row analytical blocks while random payload reads hit minimal segments:
#   - LAION-100K: 1 JPEG per segment (rbs=1, no_target=True on `image`)
#   - FineWeb-835K: 8 docs (~12 KiB) per segment (rbs=8, no_target=True on `text`, matching Parquet Opt8k)
#   - OpenVid-1M: 1 MP4 per segment (rbs=1, no_target=True on `video_blob`)
#   - FineWeb-Tokens-2048: fixed-width 8 KiB/row -> target 64 KiB gives effective 8 rows/segment (~36 KiB compressed)
VX_INGEST_MATRIX = [
    ("laion_100k", "laion_100k.parquet", "default", None, None, None, False),
    ("laion_100k", "laion_100k.parquet", "compact", None, None, None, False),
    ("laion_100k", "laion_100k.parquet", "ra", "image", 1, None, True),
    ("fineweb", "fineweb.parquet", "default", None, None, None, False),
    ("fineweb", "fineweb.parquet", "compact", None, None, None, False),
    ("fineweb", "fineweb.parquet", "ra", "text", 8, None, True),
    ("openvid_real_mp4", "openvid_real_mp4.parquet", "default", None, None, None, False),
    ("openvid_real_mp4", "openvid_real_mp4.parquet", "compact", None, None, None, False),
    ("openvid_real_mp4", "openvid_real_mp4.parquet", "ra", "video_blob", 1, None, True),
    ("fineweb_tokens_2048", "fineweb_tokens_2048.parquet", "default", None, None, None, False),
    ("fineweb_tokens_2048", "fineweb_tokens_2048.parquet", "compact", None, None, None, False),
    ("fineweb_tokens_2048", "fineweb_tokens_2048.parquet", "ra", None, 1024, 65536, False),
]

CONCS = [1, 4, 8, 16, 32]
# Sustained ~15-25s measurement windows on m8g.xlarge us-west-2.
# Because warmup_rng and measured_rng are independent across ALL 3 binaries, measured_qs[0..20]
# (and therefore `prefix_sha256`) is bit-for-bit identical across ALL variants at every C!
LAION_FAST_W = [12, 80, 500, 1400, 1800]
LAION_FAST_I = [60, 250, 1000, 2400, 3000]
LAION_SLOW_W = [12, 20, 40, 64, 64]
LAION_SLOW_I = [60, 80, 120, 160, 160]
# For default/compact Vortex on 6.3 GB LAION (~5.8 GB/query -> ~8s/query), use >=20 measured
# queries at C=1 where feasible or calibrated wave counts (marked steady_state_reached if iters >= 3*C).
LAION_VSLOW_W = [2, 4, 8, 16, 32]
LAION_VSLOW_I = [20, 20, 24, 48, 96]

FW_FAST_W = [20, 150, 800, 2200, 2800]
FW_FAST_I = [80, 450, 1600, 3600, 5000]
FW_SLOW_W = [20, 40, 60, 80, 96]
FW_SLOW_I = [80, 160, 220, 240, 240]
FW_VSLOW_W = [10, 16, 24, 32, 32]
FW_VSLOW_I = [40, 64, 96, 128, 128]

TOK_FAST_W = [15, 100, 400, 1000, 1500]
TOK_FAST_I = [60, 300, 900, 2000, 3000]
TOK_SLOW_W = [15, 24, 48, 64, 64]
TOK_SLOW_I = [60, 100, 160, 200, 200]


class RunSummary:
    def __init__(self):
        self.completed = 0
        self.oom_confirmed = []
        self.killed_unknown = []
        self.failed = []
        self.unverified_groups = []
        self.sha_verified_groups = 0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


_S3_ID_CACHE: dict[str, str] = {}


def s3_object_identity(uri: str) -> str:
    if uri in _S3_ID_CACHE:
        return _S3_ID_CACHE[uri]
    if uri.endswith(".lance") or uri.endswith(".lance/"):
        prefix = uri.rstrip("/") + "/"
        proc = subprocess.run(
            ["aws", "s3", "ls", prefix, "--recursive"],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            raise RuntimeError(f"S3 dataset missing or unreadable: {uri}")
        ident = hashlib.sha256(proc.stdout.encode()).hexdigest()[:24]
    else:
        rest = uri.removeprefix("s3://")
        bucket, key = rest.split("/", 1)
        proc = subprocess.run(
            ["aws", "s3api", "head-object", "--bucket", bucket, "--key", key],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"S3 object missing: {uri}: {proc.stderr.strip()}")
        head = json.loads(proc.stdout)
        etag = str(head.get("ETag", "")).strip('"')
        ident = f"size={head.get('ContentLength')}:etag={etag}"
    _S3_ID_CACHE[uri] = ident
    return ident


def check_kernel_oom_for_pid(pid: int) -> bool:
    for dmesg_cmd in (["sudo", "-n", "dmesg", "-T"], ["dmesg", "-T"]):
        proc = subprocess.run(dmesg_cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            needle = f"Killed process {pid} "
            tail = "\n".join(proc.stdout.splitlines()[-80:])
            return needle in tail
    return False


def _is_finite_pos(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0


def _is_nonneg_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def verify_bench_json(
    data: dict,
    expected_label: str,
    expected_workload: str,
    expected_column: str,
    expected_iters: int,
    expected_conc: int,
    expected_rows_verified: int | None,
    is_vortex: bool,
    expected_vx_sha: str | None,
) -> list[str]:
    errs = []
    if data.get("label") != expected_label:
        errs.append(f"label={data.get('label')!r} != {expected_label!r}")
    if data.get("workload") != expected_workload:
        errs.append(f"workload={data.get('workload')!r} != {expected_workload!r}")
    if data.get("column") != expected_column:
        errs.append(f"column={data.get('column')!r} != {expected_column!r}")
    if data.get("iters") != expected_iters:
        errs.append(f"iters={data.get('iters')!r} != {expected_iters}")
    if data.get("concurrency") != expected_conc:
        errs.append(f"concurrency={data.get('concurrency')!r} != {expected_conc}")
    for k in ("p50_ms", "p95_ms", "p99_ms", "mean_ms", "wall_ms", "qps"):
        if not _is_finite_pos(data.get(k)):
            errs.append(f"{k}={data.get(k)!r} invalid")
    rv = data.get("rows_verified")
    if not _is_nonneg_int(rv) or rv <= 0:
        errs.append(f"rows_verified={rv!r} invalid")
    elif expected_rows_verified is not None and rv != expected_rows_verified:
        errs.append(f"rows_verified={rv} != expected {expected_rows_verified}")
    elif expected_workload in ("scanmeta", "scancol"):
        rt = data.get("rows_total")
        if rv != rt:
            errs.append(f"scan rows_verified={rv} != rows_total={rt}")

    for sha_key in ("sha256", "prefix_sha256"):
        sha = data.get(sha_key)
        if not isinstance(sha, str) or not HEX64_RE.match(sha):
            errs.append(f"{sha_key}={sha!r} is not 64-char lowercase hex")

    if is_vortex:
        if data.get("build_profile") != "release" or data.get("build_profile_dir") != "release":
            errs.append(
                f"vortex build profile mismatch: {data.get('build_profile')}/{data.get('build_profile_dir')}"
            )
        if data.get("build_opt_level") != "3" or data.get("build_debug") != "false":
            errs.append(
                f"vortex opt/debug mismatch: {data.get('build_opt_level')}/{data.get('build_debug')}"
            )
        if expected_vx_sha and data.get("binary_sha256") != expected_vx_sha:
            errs.append("vortex binary_sha256 mismatch")
        if data.get("vortex_locked_source") != EXPECTED_VORTEX_SOURCE:
            errs.append(f"vortex_locked_source={data.get('vortex_locked_source')!r} mismatch")
        if data.get("object_store_locked_version") != EXPECTED_OBJECT_STORE_VERSION:
            errs.append(
                f"object_store_locked_version={data.get('object_store_locked_version')!r} mismatch"
            )
        if data.get("io_metric_scope") != "vortex_submitted_read_at_ranges_excl_head_and_retries":
            errs.append(f"io_metric_scope={data.get('io_metric_scope')!r} mismatch")
        if not _is_nonneg_int(data.get("submitted_read_ranges")):
            errs.append(f"submitted_read_ranges={data.get('submitted_read_ranges')!r} invalid")
        if not _is_nonneg_int(data.get("submitted_range_bytes")):
            errs.append(f"submitted_range_bytes={data.get('submitted_range_bytes')!r} invalid")
        # Note: compact/small columns near the file tail may legitimately be served from Vortex's
        # initial footer read with 0 post-open submitted_read_ranges; correctness is enforced by
        # exact rows_verified + cross-format SHA-256 / prefix_sha256 parity.
    return errs


def s3_exists(uri: str) -> bool:
    proc = subprocess.run(["aws", "s3", "ls", uri], capture_output=True, text=True)
    return proc.returncode == 0 and bool(proc.stdout.strip())


def run_bench_cmd(
    out_dir: Path,
    name: str,
    cmd: list[str],
    s3_input_uri: str,
    bin_sha: str,
    expected_workload: str,
    expected_column: str,
    expected_iters: int,
    expected_conc: int,
    expected_rows_verified: int | None,
    is_vortex: bool,
    expected_vx_sha: str | None,
    resume: bool,
    summary: RunSummary,
) -> dict:
    out_json = out_dir / f"{name}.json"
    meta_json = out_dir / f"{name}.meta.json"
    cand_json = out_dir / f"{name}.json.cand"
    err_json = out_dir / f"{name}.error.json"
    err_log = out_dir / f"{name}.stderr.log"

    input_ident = s3_object_identity(s3_input_uri)
    expected_meta = {
        "name": name,
        "cmd": cmd,
        "binary_sha256": bin_sha,
        "s3_input_uri": s3_input_uri,
        "s3_input_identity": input_ident,
        "steady_state_reached": (expected_conc == 1) or (expected_iters >= 3 * expected_conc),
    }

    if resume and out_json.exists() and meta_json.exists() and not err_json.exists():
        try:
            existing = json.loads(out_json.read_text())
            existing_meta = json.loads(meta_json.read_text())
            errs = []
            if existing_meta != expected_meta:
                errs.append("provenance meta mismatch (binary/args/input changed)")
            errs.extend(
                verify_bench_json(
                    existing,
                    name,
                    expected_workload,
                    expected_column,
                    expected_iters,
                    expected_conc,
                    expected_rows_verified,
                    is_vortex,
                    expected_vx_sha,
                )
            )
        except Exception as exc:
            errs = [f"parse error: {exc}"]
        if not errs:
            print(f"  SKIP {name} (verified)", flush=True)
            summary.completed += 1
            return existing
        print(f"  RERUN {name} (existing invalid: {errs})", flush=True)

    if cand_json.exists():
        cand_json.unlink()

    env = os.environ.copy()
    env["AWS_DEFAULT_REGION"] = REGION
    env["AWS_REGION"] = REGION

    print(f"  RUN  {name} ...", flush=True)
    t0 = time.monotonic()
    p_child = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    child_pid = p_child.pid
    stdout_txt, stderr_txt = p_child.communicate()
    rc = p_child.returncode
    dt = time.monotonic() - t0
    if stderr_txt:
        err_log.write_text(stderr_txt)

    if rc != 0:
        if out_json.exists():
            out_json.unlink()
        if meta_json.exists():
            meta_json.unlink()
        is_sigkill = rc in (-9, 137)
        oom_confirmed = is_sigkill and check_kernel_oom_for_pid(child_pid)
        status = (
            "oom_confirmed"
            if oom_confirmed
            else ("killed_unknown" if is_sigkill else "failed")
        )
        err_payload = {
            "name": name,
            "status": status,
            "pid": child_pid,
            "returncode": rc,
            "oom_confirmed": oom_confirmed,
            "elapsed_s": dt,
            "stderr": stderr_txt[-2000:],
            "stdout": stdout_txt[-1000:],
            "meta": expected_meta,
        }
        err_json.write_text(json.dumps(err_payload, indent=2))
        if status == "oom_confirmed":
            summary.oom_confirmed.append(name)
            print(f"  OOM  {name} pid={child_pid} rc={rc} ({dt:.1f}s) — kernel OOM confirmed", flush=True)
            return err_payload
        if status == "killed_unknown":
            summary.killed_unknown.append(name)
            print(f"  KILL {name} pid={child_pid} rc={rc} ({dt:.1f}s) — SIGKILL (no dmesg OOM for pid)", flush=True)
            return err_payload
        summary.failed.append(name)
        raise RuntimeError(f"FAIL {name} rc={rc}: {stderr_txt[-400:]}")

    cand_json.write_text(stdout_txt)
    data = json.loads(stdout_txt)
    errs = verify_bench_json(
        data,
        name,
        expected_workload,
        expected_column,
        expected_iters,
        expected_conc,
        expected_rows_verified,
        is_vortex,
        expected_vx_sha,
    )
    if errs:
        cand_json.unlink()
        if out_json.exists():
            out_json.unlink()
        if meta_json.exists():
            meta_json.unlink()
        err_json.write_text(json.dumps({"name": name, "parity_errors": errs}, indent=2))
        summary.failed.append(name)
        raise RuntimeError(f"PARITY FAIL {name}: {errs}")

    os.replace(cand_json, out_json)
    meta_json.write_text(json.dumps(expected_meta, indent=2))
    if err_json.exists():
        err_json.unlink()
    summary.completed += 1

    qps = data["qps"]
    p50 = data["p50_ms"]
    b_per_q = (
        data["submitted_bytes_per_query"] if is_vortex else data["wire_bytes_per_query"]
    ) / 1e6
    r_per_q = (
        data["submitted_ranges_per_query"] if is_vortex else data["http_gets_per_query"]
    )
    rss_mb = data.get("process_peak_rss_kib", 0) / 1024.0
    print(
        f"  OK   {name} ({dt:.1f}s): qps={qps:.2f} | p50={p50:.1f}ms | "
        f"io={b_per_q:.2f}MB/q ({r_per_q:.1f} rng/q) | rss={rss_mb:.0f}MB | "
        f"pfx={data['prefix_sha256'][:10]} sha={data['sha256'][:10]}",
        flush=True,
    )
    return data


def balanced_order(groups: list[list[str]], round_idx: int) -> list[str]:
    """Rotate format groups by round_idx AND rotate variants inside each group so no
    format or intra-format variant consistently runs first or last."""
    n = len(groups)
    g_shift = round_idx % n
    rot_groups = groups[g_shift:] + groups[:g_shift]
    out = []
    for g in rot_groups:
        s = round_idx % len(g)
        out.extend(g[s:] + g[:s])
    return out


def check_sha_group(group_name: str, results: dict[str, dict], summary: RunSummary, use_prefix: bool = False):
    key = "prefix_sha256" if use_prefix else "sha256"
    valid = {k: v for k, v in results.items() if "status" not in v}
    if len(valid) < len(results):
        summary.unverified_groups.append(
            f"{group_name} ({key}: only {len(valid)}/{len(results)} completed)"
        )
    if len(valid) < 2:
        return
    shas = {k: v[key] for k, v in valid.items()}
    unique = set(shas.values())
    if len(unique) != 1:
        raise RuntimeError(f"SHA MISMATCH ({key}) in {group_name}: {shas}")
    summary.sha_verified_groups += 1
    print(f"  [SHA OK] {group_name} ({key}): {next(iter(unique))[:12]} across {len(shas)}/{len(results)}", flush=True)


def phase_ingest(out_dir: Path, force: bool, bin_shas: dict[str, str]):
    print("================ PHASE: INGEST ================", flush=True)
    ingest_dir = out_dir / "ingest"
    ingest_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["AWS_DEFAULT_REGION"] = REGION
    env["AWS_REGION"] = REGION

    # 1. Vortex 0.97.0 direct streaming ingest to S3 for all 4 datasets
    for ds_key, canon_name, profile, blob_col, rbs, target_b, no_target in VX_INGEST_MATRIX:
        canon_path = CANON_DIR / canon_name
        if not canon_path.is_file():
            raise SystemExit(f"ERROR: canonical file missing: {canon_path}")
        s3_uri = f"{S3_VX}/{ds_key}_{profile}.vortex"
        rep_path = ingest_dir / f"ingest_{ds_key}_vx_{profile}.json"
        meta_path = ingest_dir / f"ingest_{ds_key}_vx_{profile}.meta.json"
        cmd = [
            str(VX_BIN),
            "ingest",
            "--input",
            str(canon_path),
            "--output",
            s3_uri,
            "--profile",
            profile,
            "--region",
            REGION,
        ]
        if blob_col is not None:
            cmd += ["--blob-col", blob_col]
        if rbs is not None:
            cmd += ["--row-block-size", str(rbs)]
        if target_b is not None:
            cmd += ["--data-block-target-bytes", str(target_b)]
        if no_target:
            cmd += ["--no-data-block-target"]

        exp_meta = {"cmd": cmd, "binary_sha256": bin_shas["vx"], "s3_uri": s3_uri}
        if not force and rep_path.exists() and meta_path.exists() and s3_exists(s3_uri):
            try:
                if json.loads(meta_path.read_text()) == exp_meta:
                    d = json.loads(rep_path.read_text())
                    if f"size={d['encoded_bytes']}:" in s3_object_identity(s3_uri):
                        print(f"  SKIP ingest {ds_key} vx_{profile} (verified on S3)", flush=True)
                        continue
            except Exception:
                pass
        print(f"  INGEST {ds_key} vx_{profile} -> {s3_uri} ...", flush=True)
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Vortex ingest failed for {ds_key}_{profile}: {proc.stderr[-600:]}"
            )
        d = json.loads(proc.stdout)
        _S3_ID_CACHE.pop(s3_uri, None)
        ident = s3_object_identity(s3_uri)
        if f"size={d['encoded_bytes']}:" not in ident:
            raise RuntimeError(f"S3 size mismatch after ingest {s3_uri}: {ident} vs {d['encoded_bytes']}")
        rep_path.write_text(proc.stdout)
        meta_path.write_text(json.dumps(exp_meta, indent=2))
        print(
            f"  OK     {ds_key} vx_{profile}: rows={d['rows']} size={d['encoded_bytes']/1e6:.1f}MB "
            f"write={d['write_ms']/1000:.1f}s",
            flush=True,
        )

    # 2. Lance 2.2 / 2.3 and Parquet Zstd / Opt ingest for all 4 cross-format datasets
    stage = BENCH_DIR / "stage"
    stage.mkdir(parents=True, exist_ok=True)

    lance_ingest_matrix = [
        ("laion_v22_inline", "laion_100k.parquet", "2.2", ["--blob-col", "image", "--blob-mode", "inline-none"]),
        ("laion_v23_inline", "laion_100k.parquet", "2.3", ["--blob-col", "image", "--blob-mode", "inline-none"]),
        ("fineweb_v22", "fineweb.parquet", "2.2", []),
        ("fineweb_v23", "fineweb.parquet", "2.3", []),
        ("openvid_real_mp4_v22_blob", "openvid_real_mp4.parquet", "2.2", ["--blob-col", "video_blob", "--blob-mode", "blob-v2"]),
        ("openvid_real_mp4_v23_blob", "openvid_real_mp4.parquet", "2.3", ["--blob-col", "video_blob", "--blob-mode", "blob-v2"]),
        ("fineweb_tokens_v22", "fineweb_tokens_2048.parquet", "2.2", []),
        ("fineweb_tokens_v23", "fineweb_tokens_2048.parquet", "2.3", []),
    ]
    for name, canon_name, ver, extra in lance_ingest_matrix:
        canon_path = CANON_DIR / canon_name
        s3_uri = f"{S3_LN}/{name}.lance/"
        rep_path = ingest_dir / f"ingest_{name}.json"
        meta_path = ingest_dir / f"ingest_{name}.meta.json"
        exp_meta = {"ver": ver, "extra": extra, "binary_sha256": bin_shas["ln"], "s3_uri": s3_uri}
        if not force and rep_path.exists() and meta_path.exists() and s3_exists(s3_uri):
            try:
                if json.loads(meta_path.read_text()) == exp_meta:
                    print(f"  SKIP ingest {name} (verified)", flush=True)
                    continue
            except Exception:
                pass
        local_out = stage / f"{name}.lance"
        cmd = [
            str(LN_BIN),
            "ingest",
            "--input",
            str(canon_path),
            "--output",
            str(local_out),
            "--version",
            ver,
        ] + extra
        print(f"  INGEST {name} ...", flush=True)
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Lance ingest failed ({name}): {proc.stderr[-600:]}")
        subprocess.run(
            ["aws", "s3", "sync", str(local_out), s3_uri, "--delete", "--only-show-errors"],
            check=True,
        )
        subprocess.run(["rm", "-rf", str(local_out)], check=True)
        _S3_ID_CACHE.pop(s3_uri, None)
        _ = s3_object_identity(s3_uri)
        rep_path.write_text(proc.stdout)
        meta_path.write_text(json.dumps(exp_meta, indent=2))
        d = json.loads(proc.stdout)
        print(
            f"  OK     {name}: rows={d['rows']} size={d['total_dir_bytes']/1e6:.1f}MB",
            flush=True,
        )

    parquet_ingest_matrix = [
        ("laion_zstd", "laion_100k.parquet", "zstd", ["--blob-col", "image"]),
        ("laion_opt50k", "laion_100k.parquet", "opt", ["--blob-col", "image", "--page-size", "51200"]),
        ("fineweb_zstd", "fineweb.parquet", "zstd", ["--blob-col", "text"]),
        ("fineweb_opt8k", "fineweb.parquet", "opt", ["--blob-col", "text", "--blob-is-text", "--page-size", "8192"]),
        ("fineweb_u64_nodict_8k", "fineweb.parquet", "opt", ["--blob-col", "bench_small_u64", "--page-size", "8192"]),
        ("openvid_real_mp4_zstd", "openvid_real_mp4.parquet", "zstd", ["--blob-col", "video_blob"]),
        ("openvid_real_mp4_opt50k", "openvid_real_mp4.parquet", "opt", ["--blob-col", "video_blob", "--page-size", "51200"]),
        ("fineweb_tokens_zstd", "fineweb_tokens_2048.parquet", "zstd", []),
        ("fineweb_tokens_opt50k", "fineweb_tokens_2048.parquet", "opt", ["--blob-col", "tokens", "--page-size", "51200"]),
    ]
    for name, canon_name, prof, extra in parquet_ingest_matrix:
        canon_path = CANON_DIR / canon_name
        s3_uri = f"{S3_PQ}/{name}.parquet"
        rep_path = ingest_dir / f"ingest_{name}.json"
        meta_path = ingest_dir / f"ingest_{name}.meta.json"
        exp_meta = {"prof": prof, "extra": extra, "binary_sha256": bin_shas["pq"], "s3_uri": s3_uri}
        if not force and rep_path.exists() and meta_path.exists() and s3_exists(s3_uri):
            try:
                if json.loads(meta_path.read_text()) == exp_meta:
                    d = json.loads(rep_path.read_text())
                    if f"size={d['file_size_bytes']}:" in s3_object_identity(s3_uri):
                        print(f"  SKIP ingest {name} (verified)", flush=True)
                        continue
            except Exception:
                pass
        local_out = stage / f"{name}.parquet"
        cmd = [
            str(PQ_BIN),
            "ingest",
            "--input",
            str(canon_path),
            "--output",
            str(local_out),
            "--profile",
            prof,
        ] + extra
        print(f"  INGEST {name} ...", flush=True)
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Parquet ingest failed ({name}): {proc.stderr[-600:]}")
        subprocess.run(
            ["aws", "s3", "cp", str(local_out), s3_uri, "--only-show-errors"],
            check=True,
        )
        local_out.unlink()
        d = json.loads(proc.stdout)
        _S3_ID_CACHE.pop(s3_uri, None)
        ident = s3_object_identity(s3_uri)
        if f"size={d['file_size_bytes']}:" not in ident:
            raise RuntimeError(f"S3 size mismatch after Parquet ingest {s3_uri}")
        rep_path.write_text(proc.stdout)
        meta_path.write_text(json.dumps(exp_meta, indent=2))
        print(
            f"  OK     {name}: rows={d['rows']} size={d['file_size_bytes']/1e6:.1f}MB "
            f"blob_pages={d.get('blob_page_count')} avg_page={d.get('avg_blob_page_bytes', 0):.0f}B",
            flush=True,
        )


def _variant_spec(ds: str, v: str, bin_shas: dict[str, str], for_slice: bool = False, for_u64: bool = False):
    is_vx = v.startswith("vx_")
    if ds == "laion":
        if v in ("ln_v22", "ln_v23"):
            tag = "v22" if v == "ln_v22" else "v23"
            uri = f"{S3_LN}/laion_{tag}_inline.lance"
            return [str(LN_BIN), "bench", "--path", uri, "--storage", "s3", "--api", "dataset-take"], uri, bin_shas["ln"], False
        if v == "pq_opt50k":
            uri = f"{S3_PQ}/laion_opt50k.parquet"
            return [str(PQ_BIN), "bench", "--path", uri, "--storage", "s3", "--mode", "opt-concurrent", "--region", REGION], uri, bin_shas["pq"], False
        if v == "pq_zstd":
            uri = f"{S3_PQ}/laion_zstd.parquet"
            return [str(PQ_BIN), "bench", "--path", uri, "--storage", "s3", "--mode", "zstd-oi", "--region", REGION], uri, bin_shas["pq"], False
        prof = {"vx_def": "default", "vx_cmp": "compact", "vx_ra": "ra"}[v]
        cc = "zero-gap" if v == "vx_ra" else "default"
        uri = f"{S3_VX}/laion_100k_{prof}.vortex"
        return [str(VX_BIN), "bench", "--path", uri, "--storage", "s3", "--coalesce", cc, "--region", REGION], uri, bin_shas["vx"], True
    if ds == "fw":
        if v in ("ln_v22", "ln_v23"):
            tag = "v22" if v == "ln_v22" else "v23"
            uri = f"{S3_LN}/fineweb_{tag}.lance"
            return [str(LN_BIN), "bench", "--path", uri, "--storage", "s3", "--api", "dataset-take"], uri, bin_shas["ln"], False
        if v == "pq_opt8k":
            uri = f"{S3_PQ}/fineweb_u64_nodict_8k.parquet" if for_u64 else f"{S3_PQ}/fineweb_opt8k.parquet"
            return [str(PQ_BIN), "bench", "--path", uri, "--storage", "s3", "--mode", "opt-concurrent", "--region", REGION], uri, bin_shas["pq"], False
        if v == "pq_zstd":
            uri = f"{S3_PQ}/fineweb_zstd.parquet"
            return [str(PQ_BIN), "bench", "--path", uri, "--storage", "s3", "--mode", "zstd-oi", "--region", REGION], uri, bin_shas["pq"], False
        prof = {"vx_def": "default", "vx_cmp": "compact", "vx_ra": "ra"}[v]
        cc = "zero-gap" if v == "vx_ra" else "default"
        uri = f"{S3_VX}/fineweb_{prof}.vortex"
        return [str(VX_BIN), "bench", "--path", uri, "--storage", "s3", "--coalesce", cc, "--region", REGION], uri, bin_shas["vx"], True
    if ds == "ovmp4":
        if v in ("ln_v22", "ln_v23"):
            tag = "v22" if v == "ln_v22" else "v23"
            uri = f"{S3_LN}/openvid_real_mp4_{tag}_blob.lance"
            api = "dataset-blob" if for_slice else "dataset-take"
            return [str(LN_BIN), "bench", "--path", uri, "--storage", "s3", "--api", api], uri, bin_shas["ln"], False
        if v == "pq_opt50k":
            uri = f"{S3_PQ}/openvid_real_mp4_opt50k.parquet"
            return [str(PQ_BIN), "bench", "--path", uri, "--storage", "s3", "--mode", "opt-concurrent", "--region", REGION], uri, bin_shas["pq"], False
        if v == "pq_zstd":
            uri = f"{S3_PQ}/openvid_real_mp4_zstd.parquet"
            return [str(PQ_BIN), "bench", "--path", uri, "--storage", "s3", "--mode", "zstd-oi", "--region", REGION], uri, bin_shas["pq"], False
        prof = {"vx_def": "default", "vx_cmp": "compact", "vx_ra": "ra"}[v]
        cc = "zero-gap" if v == "vx_ra" else "default"
        uri = f"{S3_VX}/openvid_real_mp4_{prof}.vortex"
        return [str(VX_BIN), "bench", "--path", uri, "--storage", "s3", "--coalesce", cc, "--region", REGION], uri, bin_shas["vx"], True
    if ds == "tok":
        if v in ("ln_v22", "ln_v23"):
            tag = "v22" if v == "ln_v22" else "v23"
            uri = f"{S3_LN}/fineweb_tokens_{tag}.lance"
            return [str(LN_BIN), "bench", "--path", uri, "--storage", "s3", "--api", "dataset-take"], uri, bin_shas["ln"], False
        if v == "pq_opt50k":
            uri = f"{S3_PQ}/fineweb_tokens_opt50k.parquet"
            return [str(PQ_BIN), "bench", "--path", uri, "--storage", "s3", "--mode", "opt-concurrent", "--region", REGION], uri, bin_shas["pq"], False
        if v == "pq_zstd":
            uri = f"{S3_PQ}/fineweb_tokens_zstd.parquet"
            return [str(PQ_BIN), "bench", "--path", uri, "--storage", "s3", "--mode", "zstd-oi", "--region", REGION], uri, bin_shas["pq"], False
        prof = {"vx_def": "default", "vx_cmp": "compact", "vx_ra": "ra"}[v]
        cc = "zero-gap" if v == "vx_ra" else "default"
        uri = f"{S3_VX}/fineweb_tokens_2048_{prof}.vortex"
        return [str(VX_BIN), "bench", "--path", uri, "--storage", "s3", "--coalesce", cc, "--region", REGION], uri, bin_shas["vx"], True
    raise ValueError(f"unknown ds={ds} v={v}")


def phase_single(out_dir: Path, rounds: list[int], bin_shas: dict[str, str], resume: bool, summary: RunSummary):
    print("================ PHASE: SINGLE-WORKER S3 (LAION, FINEWEB, OPENVID) ================", flush=True)
    sdir = out_dir / "single"
    sdir.mkdir(parents=True, exist_ok=True)

    for r in rounds:
        r_idx = r - 1
        print(f"--- SINGLE ROUND {r} ---", flush=True)

        # 1. LAION-100K (Batch-32 C=1 is measured in phase_steady as r{r}_laion_b32_c1_{v})
        laion_vars = balanced_order([["ln_v22", "ln_v23"], ["pq_opt50k", "pq_zstd"], ["vx_def", "vx_cmp", "vx_ra"]], r_idx)
        laion_meta_res, laion_s1_res = {}, {}
        for v in laion_vars:
            base, uri, bsha, is_vx = _variant_spec("laion", v, bin_shas)
            meta_extra = ["--scan-concurrency", "8"] if v.startswith("pq_") else []
            laion_meta_res[v] = run_bench_cmd(
                sdir, f"r{r}_laion_meta_{v}",
                base + ["--workload", "scan-meta", "--column", LAION_META, "--iters", "10", "--warmup", "2", "--label", f"r{r}_laion_meta_{v}"] + meta_extra,
                uri, bsha, "scanmeta", LAION_META, 10, 1, 100000, is_vx, bin_shas["vx"], resume, summary,
            )
            s1_it, s1_w = (20, 2) if v in ("vx_def", "vx_cmp") else (50, 5)
            laion_s1_res[v] = run_bench_cmd(
                sdir, f"r{r}_laion_s1_{v}",
                base + ["--workload", "random-blob", "--column", "image", "--iters", str(s1_it), "--warmup", str(s1_w), "--seed", "42", "--label", f"r{r}_laion_s1_{v}"],
                uri, bsha, "randomblob", "image", s1_it, 1, s1_it, is_vx, bin_shas["vx"], resume, summary,
            )
        check_sha_group(f"r{r}_laion_meta", laion_meta_res, summary)
        check_sha_group(f"r{r}_laion_s1_all", laion_s1_res, summary, use_prefix=True)
        check_sha_group(f"r{r}_laion_s1_fast", {k: laion_s1_res[k] for k in ("ln_v22", "ln_v23", "pq_opt50k", "pq_zstd", "vx_ra")}, summary)
        check_sha_group(f"r{r}_laion_s1_vslow", {k: laion_s1_res[k] for k in ("vx_def", "vx_cmp")}, summary)

        # 2. FineWeb-835K
        fw_vars = balanced_order([["ln_v22", "ln_v23"], ["pq_opt8k", "pq_zstd"], ["vx_def", "vx_cmp", "vx_ra"]], r_idx)
        fw_meta_res, fw_batch_res, fw_u64_res = {}, {}, {}
        for v in fw_vars:
            base, uri, bsha, is_vx = _variant_spec("fw", v, bin_shas)
            meta_extra = ["--scan-concurrency", "8"] if v.startswith("pq_") else []
            fw_meta_res[v] = run_bench_cmd(
                sdir, f"r{r}_fw_meta_{v}",
                base + ["--workload", "scan-meta", "--column", FW_META, "--iters", "10", "--warmup", "2", "--label", f"r{r}_fw_meta_{v}"] + meta_extra,
                uri, bsha, "scanmeta", FW_META, 10, 1, 835283, is_vx, bin_shas["vx"], resume, summary,
            )
            fw_batch_res[v] = run_bench_cmd(
                sdir, f"r{r}_fw_batch_{v}",
                base + ["--workload", "range-take", "--column", "text", "--batch-min", "20", "--batch-max", "49", "--iters", "30", "--warmup", "5", "--seed", "42", "--label", f"r{r}_fw_batch_{v}"],
                uri, bsha, "rangetake", "text", 30, 1, None, is_vx, bin_shas["vx"], resume, summary,
            )
            u_base, u_uri, u_sha, u_vx = _variant_spec("fw", v, bin_shas, for_u64=True)
            fw_u64_res[v] = run_bench_cmd(
                sdir, f"r{r}_fw_u64_{v}",
                u_base + ["--workload", "random-take", "--column", "bench_small_u64", "--iters", "50", "--warmup", "5", "--seed", "42", "--label", f"r{r}_fw_u64_{v}"],
                u_uri, u_sha, "randomtake", "bench_small_u64", 50, 1, 50, u_vx, bin_shas["vx"], resume, summary,
            )
        check_sha_group(f"r{r}_fw_meta", fw_meta_res, summary)
        check_sha_group(f"r{r}_fw_batch", fw_batch_res, summary)
        check_sha_group(f"r{r}_fw_u64", fw_u64_res, summary)

        # 3. OpenVid-1M Real MP4
        ov_vars = balanced_order([["ln_v22", "ln_v23"], ["pq_opt50k", "pq_zstd"], ["vx_def", "vx_cmp", "vx_ra"]], r_idx)
        ov_meta_res, ov_slice_res = {}, {}
        for v in ov_vars:
            m_base, m_uri, m_sha, m_vx = _variant_spec("ovmp4", v, bin_shas, for_slice=False)
            s_base, s_uri, s_sha, s_vx = _variant_spec("ovmp4", v, bin_shas, for_slice=True)
            meta_extra = ["--scan-concurrency", "8"] if v.startswith("pq_") else []
            ov_meta_res[v] = run_bench_cmd(
                sdir, f"r{r}_ovmp4_meta_{v}",
                m_base + ["--workload", "scan-meta", "--column", OVMP4_META, "--iters", "10", "--warmup", "2", "--label", f"r{r}_ovmp4_meta_{v}"] + meta_extra,
                m_uri, m_sha, "scanmeta", OVMP4_META, 10, 1, 600, m_vx, bin_shas["vx"], resume, summary,
            )
            ov_w = 1 if v in ("vx_def", "vx_cmp") else 2
            ov_slice_res[v] = run_bench_cmd(
                sdir, f"r{r}_ovmp4_slice_{v}",
                s_base + ["--workload", "blob-slice", "--column", "video_blob", "--slice-bytes", "65536", "--iters", "10", "--warmup", str(ov_w), "--seed", "42", "--label", f"r{r}_ovmp4_slice_{v}"],
                s_uri, s_sha, "blobslice", "video_blob", 10, 1, 10, s_vx, bin_shas["vx"], resume, summary,
            )
        check_sha_group(f"r{r}_ovmp4_meta", ov_meta_res, summary)
        check_sha_group(f"r{r}_ovmp4_slice", ov_slice_res, summary)


def phase_steady(out_dir: Path, rounds: list[int], bin_shas: dict[str, str], resume: bool, summary: RunSummary):
    print("================ PHASE: STEADY-STATE S3 C=1..32 (LAION + FINEWEB) ================", flush=True)
    st_dir = out_dir / "steady"
    st_dir.mkdir(parents=True, exist_ok=True)

    for r in rounds:
        r_idx = r - 1
        print(f"--- STEADY ROUND {r} ---", flush=True)

        # 1. LAION-100K Batch-32 C=1..32
        laion_vars = balanced_order([["ln_v22", "ln_v23"], ["pq_opt50k", "pq_zstd"], ["vx_def", "vx_cmp", "vx_ra"]], r_idx)
        for c_idx, c in enumerate(CONCS):
            c_res = {}
            for v in laion_vars:
                if v in ("ln_v22", "ln_v23", "pq_opt50k", "vx_ra"):
                    w, it = LAION_FAST_W[c_idx], LAION_FAST_I[c_idx]
                elif v == "pq_zstd":
                    w, it = LAION_SLOW_W[c_idx], LAION_SLOW_I[c_idx]
                else:
                    w, it = LAION_VSLOW_W[c_idx], LAION_VSLOW_I[c_idx]

                base, uri, bsha, is_vx = _variant_spec("laion", v, bin_shas)
                name = f"r{r}_laion_b32_c{c}_{v}"
                c_res[v] = run_bench_cmd(
                    st_dir, name,
                    base + ["--workload", "concurrent-range-take", "--column", "image", "--batch-min", "32", "--batch-max", "32", "--concurrency", str(c), "--iters", str(it), "--warmup", str(w), "--seed", "42", "--label", name],
                    uri, bsha, "concurrentrangetake", "image", it, c, it * 32, is_vx, bin_shas["vx"], resume, summary,
                )
            # Every single variant at every C shares identical measured_qs[0..20] -> prefix_sha256 MUST match!
            check_sha_group(f"r{r}_laion_b32_c{c}_all", c_res, summary, use_prefix=True)
            check_sha_group(f"r{r}_laion_b32_c{c}_fast", {k: c_res[k] for k in ("ln_v22", "ln_v23", "pq_opt50k", "vx_ra")}, summary)
            check_sha_group(f"r{r}_laion_b32_c{c}_vslow", {k: c_res[k] for k in ("vx_def", "vx_cmp")}, summary)

        # 2. FineWeb-835K Batch (20-49) C=1..32
        fw_vars = balanced_order([["ln_v22", "ln_v23"], ["pq_opt8k", "pq_zstd"], ["vx_def", "vx_cmp", "vx_ra"]], r_idx)
        for c_idx, c in enumerate(CONCS):
            c_res = {}
            for v in fw_vars:
                if v in ("ln_v22", "ln_v23", "pq_opt8k", "vx_ra"):
                    w, it = FW_FAST_W[c_idx], FW_FAST_I[c_idx]
                elif v == "pq_zstd":
                    w, it = FW_SLOW_W[c_idx], FW_SLOW_I[c_idx]
                else:
                    w, it = FW_VSLOW_W[c_idx], FW_VSLOW_I[c_idx]

                base, uri, bsha, is_vx = _variant_spec("fw", v, bin_shas)
                name = f"r{r}_fw_batch_c{c}_{v}"
                c_res[v] = run_bench_cmd(
                    st_dir, name,
                    base + ["--workload", "concurrent-range-take", "--column", "text", "--batch-min", "20", "--batch-max", "49", "--concurrency", str(c), "--iters", str(it), "--warmup", str(w), "--seed", "42", "--label", name],
                    uri, bsha, "concurrentrangetake", "text", it, c, None, is_vx, bin_shas["vx"], resume, summary,
                )
            check_sha_group(f"r{r}_fw_batch_c{c}_all", c_res, summary, use_prefix=True)
            check_sha_group(f"r{r}_fw_batch_c{c}_fast", {k: c_res[k] for k in ("ln_v22", "ln_v23", "pq_opt8k", "vx_ra")}, summary)
            check_sha_group(f"r{r}_fw_batch_c{c}_vslow", {k: c_res[k] for k in ("vx_def", "vx_cmp")}, summary)


def phase_tokens(out_dir: Path, rounds: list[int], bin_shas: dict[str, str], resume: bool, summary: RunSummary):
    print("================ PHASE: FIXED-WIDTH FINEWEB-TOKENS-2048 (SCAN + C=1..32) ================", flush=True)
    tk_dir = out_dir / "tokens"
    tk_dir.mkdir(parents=True, exist_ok=True)

    for r in rounds:
        r_idx = r - 1
        print(f"--- TOKENS ROUND {r} ---", flush=True)
        ordered = balanced_order([["ln_v22", "ln_v23"], ["pq_opt50k", "pq_zstd"], ["vx_def", "vx_cmp", "vx_ra"]], r_idx)

        # 1. Warmed repeated full scan (`seq_id,tokens`)
        scan_res = {}
        for v in ordered:
            base, uri, bsha, is_vx = _variant_spec("tok", v, bin_shas)
            extra = ["--scan-concurrency", "8"] if v.startswith("pq_") else []
            name = f"r{r}_tok_scan_{v}"
            scan_res[v] = run_bench_cmd(
                tk_dir, name,
                base + ["--workload", "scan-meta", "--column", "seq_id,tokens", "--iters", "5", "--warmup", "1", "--label", name] + extra,
                uri, bsha, "scanmeta", "seq_id,tokens", 5, 1, 131072, is_vx, bin_shas["vx"], resume, summary,
            )
        check_sha_group(f"r{r}_tok_scan", scan_res, summary)

        # 2. Steady-State Concurrent Batch-32 S3 Dataloader C=1..32
        for c_idx, c in enumerate(CONCS):
            c_res = {}
            for v in ordered:
                base, uri, bsha, is_vx = _variant_spec("tok", v, bin_shas)
                if v in ("ln_v22", "ln_v23", "pq_opt50k", "vx_ra"):
                    w, it = TOK_FAST_W[c_idx], TOK_FAST_I[c_idx]
                else:
                    w, it = TOK_SLOW_W[c_idx], TOK_SLOW_I[c_idx]
                name = f"r{r}_tok_b32_c{c}_{v}"
                c_res[v] = run_bench_cmd(
                    tk_dir, name,
                    base + ["--workload", "concurrent-range-take", "--column", "tokens", "--batch-min", "32", "--batch-max", "32", "--concurrency", str(c), "--iters", str(it), "--warmup", str(w), "--seed", "42", "--label", name],
                    uri, bsha, "concurrentrangetake", "tokens", it, c, it * 32, is_vx, bin_shas["vx"], resume, summary,
                )
            check_sha_group(f"r{r}_tok_b32_c{c}_all", c_res, summary, use_prefix=True)
            check_sha_group(f"r{r}_tok_b32_c{c}_fast", {k: c_res[k] for k in ("ln_v22", "ln_v23", "pq_opt50k", "vx_ra")}, summary)
            check_sha_group(f"r{r}_tok_b32_c{c}_slow", {k: c_res[k] for k in ("pq_zstd", "vx_def", "vx_cmp")}, summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["ingest", "single", "steady", "tokens", "all"], default="all")
    ap.add_argument("--rounds", default="1,2,3")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--force-ingest", action="store_true")
    args = ap.parse_args()

    rounds = [int(x.strip()) for x in args.rounds.split(",") if x.strip()]
    if not rounds or any(r not in (1, 2, 3) for r in rounds):
        raise SystemExit(f"ERROR: invalid --rounds {args.rounds!r} (valid: 1,2,3)")

    for b in (VX_BIN, LN_BIN, PQ_BIN):
        if not b.is_file():
            raise SystemExit(f"ERROR: required binary missing: {b}")
    bin_shas = {
        "vx": sha256_file(VX_BIN),
        "ln": sha256_file(LN_BIN),
        "pq": sha256_file(PQ_BIN),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(
        f"OUT_DIR={OUT_DIR} | VX={bin_shas['vx'][:12]} LN={bin_shas['ln'][:12]} PQ={bin_shas['pq'][:12]} | "
        f"phase={args.phase} | rounds={rounds}",
        flush=True,
    )

    summary = RunSummary()
    if args.phase in ("ingest", "all"):
        phase_ingest(OUT_DIR, args.force_ingest, bin_shas)
    if args.phase in ("single", "all"):
        phase_single(OUT_DIR, rounds, bin_shas, args.resume, summary)
    if args.phase in ("steady", "all"):
        phase_steady(OUT_DIR, rounds, bin_shas, args.resume, summary)
    if args.phase in ("tokens", "all"):
        phase_tokens(OUT_DIR, rounds, bin_shas, args.resume, summary)

    print(
        f"\nSUMMARY: completed={summary.completed} sha_verified_groups={summary.sha_verified_groups} "
        f"oom_confirmed={len(summary.oom_confirmed)} killed_unknown={len(summary.killed_unknown)} "
        f"failed={len(summary.failed)} unverified_groups={len(summary.unverified_groups)}",
        flush=True,
    )
    if summary.oom_confirmed:
        print("  oom_confirmed:", ", ".join(summary.oom_confirmed), flush=True)
    if summary.killed_unknown:
        print("  killed_unknown:", ", ".join(summary.killed_unknown), flush=True)
    if summary.unverified_groups:
        print("  unverified_groups:", ", ".join(summary.unverified_groups), flush=True)
    if summary.failed or summary.killed_unknown or summary.oom_confirmed or summary.unverified_groups:
        if summary.failed:
            print("  failed:", ", ".join(summary.failed), flush=True)
        print("INCOMPLETE RUN: failures, kernel kills, or unverified groups occurred (see summary above).", flush=True)
        sys.exit(1)
    print("ALL REQUESTED PHASES COMPLETED CLEANLY WITH FULL SHA PARITY!", flush=True)


if __name__ == "__main__":
    main()
