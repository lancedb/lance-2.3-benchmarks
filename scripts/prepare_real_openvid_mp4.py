#!/usr/bin/env python3
"""
Stream 600 real HD MP4 videos (~2.0-2.2 GB) from HuggingFace nkp37/OpenVid-1M
(OpenVid_part0.zip) via HTTP range requests (remotezip), join real captions &
quality metrics from OpenVid-1M.csv, and write canonical Parquet for
S3 benchmarking (Meta Scan + 64 KiB Sub-Blob Slice + 100% SHA-256 verification).
"""
import csv
import hashlib
import json
import os
import random
import statistics
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_url
from remotezip import RemoteZip

WORK_DIR = Path(os.environ.get("BENCH_WORK_DIR", Path.home() / "bench"))
CSV_PATH = Path(os.environ.get("OPENVID_CSV", WORK_DIR / "raw/openvid/data/train/OpenVid-1M.csv"))
OUT_PARQUET = Path(os.environ.get("OPENVID_OUT", WORK_DIR / "canonical/openvid_real_mp4.parquet"))
PROV_PATH = Path(os.environ.get("OPENVID_PROV", WORK_DIR / "results/openvid_real_mp4_provenance.json"))
TARGET_CLIPS = 600
MIN_BYTES = 1_800_000   # >= 1.8 MB real HD clip
MAX_BYTES = 6_500_000   # <= 6.5 MB so total stays cleanly ~2.0-2.2 GB (fits local staging)
SEED = 42


def main():
    t0 = time.time()
    print("=== Loading OpenVid-1M.csv metadata ===", flush=True)
    meta_by_name = {}
    with open(CSV_PATH, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        print("CSV columns:", reader.fieldnames, flush=True)
        for row in reader:
            vid = row.get("video") or row.get("video_id") or ""
            if vid:
                meta_by_name[os.path.basename(vid)] = row
    print(f"Indexed {len(meta_by_name):,} CSV rows in {time.time() - t0:.1f}s", flush=True)

    url = hf_hub_url("nkp37/OpenVid-1M", "OpenVid_part0.zip", repo_type="dataset")
    print(f"=== Inspecting remote ZIP central directory: {url} ===", flush=True)
    with RemoteZip(url) as z:
        candidates = []
        for info in z.infolist():
            if not info.filename.endswith(".mp4"):
                continue
            if MIN_BYTES <= info.file_size <= MAX_BYTES:
                base = os.path.basename(info.filename)
                if base in meta_by_name:
                    candidates.append(info)
        print(f"Found {len(candidates):,} matched real MP4 clips in [{MIN_BYTES/1e6:.1f}, {MAX_BYTES/1e6:.1f}] MB", flush=True)
        rng = random.Random(SEED)
        candidates.sort(key=lambda x: x.filename)
        rng.shuffle(candidates)
        selected = candidates[:TARGET_CLIPS]
        selected.sort(key=lambda x: x.filename)

        total_expected = sum(i.file_size for i in selected)
        print(
            f"Selected {len(selected)} real MP4 clips: total={total_expected/1e6:.1f} MB "
            f"median={statistics.median(i.file_size for i in selected)/1e6:.2f} MB",
            flush=True,
        )

        schema = pa.schema(
            [
                pa.field("video_id", pa.string(), nullable=False),
                pa.field("caption", pa.string(), nullable=False),
                pa.field("aesthetic_score", pa.float64(), nullable=False),
                pa.field("motion_score", pa.float64(), nullable=False),
                pa.field("camera_motion", pa.string(), nullable=False),
                pa.field("frames", pa.int32(), nullable=False),
                pa.field("fps", pa.float64(), nullable=False),
                pa.field("duration_s", pa.float64(), nullable=False),
                pa.field("size_bytes", pa.int64(), nullable=False),
                pa.field("video_blob", pa.large_binary(), nullable=False),
            ]
        )

        OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
        PROV_PATH.parent.mkdir(parents=True, exist_ok=True)
        writer = pq.ParquetWriter(str(OUT_PARQUET), schema, compression="NONE")

        batch_rows = 20
        sizes = []
        mp4_magic_ok = 0
        t1 = time.time()

        cols = {name: [] for name in schema.names}
        for idx, info in enumerate(selected, 1):
            raw = z.read(info)
            assert len(raw) == info.file_size
            # Verify ISO BMFF / MP4 magic box ("ftyp" at offset 4)
            if len(raw) >= 12 and raw[4:8] == b"ftyp":
                mp4_magic_ok += 1
            base = os.path.basename(info.filename)
            m = meta_by_name[base]
            frames = int(float(m.get("frame") or 0))
            fps = float(m.get("fps") or 0.0)
            dur = float(m.get("seconds") or (frames / fps if fps > 0 else 0.0))
            cols["video_id"].append(base)
            cols["caption"].append(m.get("caption") or "")
            cols["aesthetic_score"].append(float(m.get("aesthetic score") or 0.0))
            cols["motion_score"].append(float(m.get("motion score") or 0.0))
            cols["camera_motion"].append(m.get("camera motion") or "unknown")
            cols["frames"].append(frames)
            cols["fps"].append(fps)
            cols["duration_s"].append(dur)
            cols["size_bytes"].append(len(raw))
            cols["video_blob"].append(raw)
            sizes.append(len(raw))

            if len(cols["video_id"]) >= batch_rows or idx == len(selected):
                arrays = [
                    pa.array(cols["video_id"], type=pa.string()),
                    pa.array(cols["caption"], type=pa.string()),
                    pa.array(cols["aesthetic_score"], type=pa.float64()),
                    pa.array(cols["motion_score"], type=pa.float64()),
                    pa.array(cols["camera_motion"], type=pa.string()),
                    pa.array(cols["frames"], type=pa.int32()),
                    pa.array(cols["fps"], type=pa.float64()),
                    pa.array(cols["duration_s"], type=pa.float64()),
                    pa.array(cols["size_bytes"], type=pa.int64()),
                    pa.array(cols["video_blob"], type=pa.large_binary()),
                ]
                writer.write_table(pa.Table.from_arrays(arrays, schema=schema))
                cols = {name: [] for name in schema.names}
                if idx % 100 == 0 or idx == len(selected):
                    print(f"  fetched {idx}/{len(selected)} clips ({sum(sizes)/1e6:.1f} MB) in {time.time()-t1:.1f}s", flush=True)

        writer.close()

    prov = {
        "dataset": "openvid_real_mp4",
        "source": "nkp37/OpenVid-1M:OpenVid_part0.zip + data/train/OpenVid-1M.csv",
        "rows": len(sizes),
        "mp4_ftyp_verified": mp4_magic_ok,
        "total_blob_bytes": sum(sizes),
        "min_clip_bytes": min(sizes),
        "median_clip_bytes": int(statistics.median(sizes)),
        "p90_clip_bytes": int(sorted(sizes)[int(len(sizes) * 0.9)]),
        "max_clip_bytes": max(sizes),
        "canonical_parquet_bytes": OUT_PARQUET.stat().st_size,
        "seed": SEED,
    }
    PROV_PATH.write_text(json.dumps(prov, indent=2))
    print("TRACK_B_REAL_OPENVID_READY:", json.dumps(prov, indent=2), flush=True)


if __name__ == "__main__":
    main()
