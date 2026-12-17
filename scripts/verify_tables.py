#!/usr/bin/env python3
"""Verify exported raw benchmark data (599 records) and recompute summary medians."""

from __future__ import annotations

import collections
import csv
import json
import pathlib
import re
import statistics
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"

CROSS_CSV = DATA_DIR / "unified-s3-vortex-parquet-lance-runs.csv"
CROSS_JSONL = DATA_DIR / "unified-s3-vortex-parquet-lance-runs.jsonl"
OXE_CSV = DATA_DIR / "unified-m8g-oxe-cohere-rc1-runs.csv"
OXE_JSONL = DATA_DIR / "unified-m8g-oxe-cohere-rc1-runs.jsonl"
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _values_equal(csv_val: str, json_val: Any) -> bool:
    if json_val is None:
        return csv_val == ""
    if isinstance(json_val, bool):
        return csv_val.lower() == str(json_val).lower()
    if isinstance(json_val, int):
        return csv_val != "" and int(csv_val) == json_val
    if isinstance(json_val, float):
        return csv_val != "" and abs(float(csv_val) - json_val) <= 1e-9 * max(1.0, abs(json_val))
    return csv_val == str(json_val)


def _assert_csv_jsonl_match(csv_rows: list[dict[str, str]], jsonl_rows: list[dict[str, Any]], extra_jsonl_keys: set[str] = set()) -> None:
    assert len(csv_rows) == len(jsonl_rows), f"row count mismatch: CSV={len(csv_rows)} JSONL={len(jsonl_rows)}"
    csv_cols = set(csv_rows[0].keys())
    for i, (r, jr) in enumerate(zip(csv_rows, jsonl_rows)):
        jkeys = set(jr.keys()) - extra_jsonl_keys
        assert jkeys == csv_cols, f"row {i}: column mismatch CSV={csv_cols - jkeys} JSONL={jkeys - csv_cols}"
        for col in csv_cols:
            assert _values_equal(r[col], jr[col]), f"row {i} col={col}: CSV={r[col]!r} != JSONL={jr[col]!r}"


def verify_cross_format() -> list[dict[str, str]]:
    csv_rows = list(csv.DictReader(CROSS_CSV.open()))
    jsonl_rows = [json.loads(line) for line in CROSS_JSONL.read_text().splitlines() if line.strip()]
    assert len(csv_rows) == 567, f"expected 567 cross-format CSV rows, got {len(csv_rows)}"
    _assert_csv_jsonl_match(csv_rows, jsonl_rows)

    groups: dict[tuple[str, str, str, int, str], list[tuple[str, dict[str, str]]]] = collections.defaultdict(list)
    for r in csv_rows:
        assert r["warmup"] != "" and int(r["warmup"]) >= 0, f"invalid warmup in {r['run_id']}"
        assert r["iters"] != "" and int(r["iters"]) > 0, f"invalid iters in {r['run_id']}"
        assert r["encoded_bytes"] != "" and int(r["encoded_bytes"]) > 0, f"invalid encoded_bytes in {r['run_id']}"
        assert HEX64_RE.match(r["prefix_sha256"]), f"invalid prefix_sha256 in {r['run_id']}"
        assert HEX64_RE.match(r["sha256"]), f"invalid sha256 in {r['run_id']}"
        parts = r["run_id"].split("_")
        round_tag = parts[0]
        assert round_tag in ("r1", "r2", "r3"), f"unexpected round tag in {r['run_id']}"
        variant = "_".join(parts[-2:])
        workload_key = "_".join(parts[1:-2])
        groups[(r["phase"], round_tag, r["workload"], int(r["concurrency"]), workload_key)].append((variant, r))

    assert len(groups) == 81, f"expected 81 cross-format groups, got {len(groups)}"
    for key, members in groups.items():
        variants = [v for v, _ in members]
        assert len(members) == 7 and len(set(variants)) == 7, f"group {key} has variants={variants} (expected 7 distinct)"
        prefixes = {m["prefix_sha256"] for _, m in members}
        assert len(prefixes) == 1, f"prefix SHA-256 mismatch in {key}: {prefixes}"
        by_iters: dict[str, set[str]] = collections.defaultdict(set)
        for _, m in members:
            by_iters[m["iters"]].add(m["sha256"])
        for iters, shas in by_iters.items():
            assert len(shas) == 1, f"full SHA-256 mismatch in {key} (iters={iters}): {shas}"

    print("[OK] Cross-format: 567/567 field-by-field CSV==JSONL, 567/567 warmup+encoded_bytes, 81/81 groups 7/7 SHA-256 verified")
    return csv_rows


def verify_oxe_cohere() -> list[dict[str, str]]:
    csv_rows = list(csv.DictReader(OXE_CSV.open()))
    jsonl_rows = [json.loads(line) for line in OXE_JSONL.read_text().splitlines() if line.strip()]
    assert len(csv_rows) == 32, f"expected 32 OXE/Cohere CSV rows, got {len(csv_rows)}"
    _assert_csv_jsonl_match(csv_rows, jsonl_rows, extra_jsonl_keys={"take_256_samples_ms"})

    for r, jr in zip(csv_rows, jsonl_rows):
        assert r["validation"] == "exact_arrow_values_passed"
        assert r["round"] in ("r-1", "r0", "r1", "r2")
        assert int(r["encoded_bytes"]) > 0
        if r["dataset"] == "cohere-wiki-emb-1024" and r["backend"] == "s3":
            assert int(r["take_median_reps"]) == 10
            samples = jr["take_256_samples_ms"]
            assert len(samples) == 10
            assert abs(statistics.median(samples) - float(r["take_256_ms"])) < 0.05

    print("[OK] OXE/Cohere:   32/32 field-by-field CSV==JSONL (24 measured r0-r2 + 8 warm-up r-1), all published validation fields == exact_arrow_values_passed")
    return csv_rows


def print_summary(oxe_rows: list[dict[str, str]]) -> None:
    print("\n=== Table 6 Summary (3-round r0-r2 medians) ===")
    for ds in ["oxe-tensors", "cohere-wiki-emb-1024"]:
        for be in ["s3", "local"]:
            for var in ["main-2.3", "main-2.2"]:
                sub = [
                    r for r in oxe_rows
                    if r["dataset"] == ds and r["backend"] == be and r["variant"] == var and r["round"] in ("r0", "r1", "r2")
                ]
                assert len(sub) == 3
                gb = int(sub[0]["encoded_bytes"]) / 1e9
                wr = [float(r["write_s"]) for r in sub]
                sc = [float(r["scan_cold_s"]) for r in sub]
                tk = [float(r["take_256_ms"]) for r in sub]
                wire = statistics.median(int(r["take_256_wire_bytes"]) for r in sub) / 1e6
                print(
                    f"  {ds:22s} {be:5s} {var:8s} | {gb:.3f} GB | "
                    f"write {statistics.median(wr):.2f}s [{min(wr):.2f}-{max(wr):.2f}] | "
                    f"scan {statistics.median(sc):.2f}s [{min(sc):.2f}-{max(sc):.2f}] | "
                    f"take {statistics.median(tk):.1f}ms [{min(tk):.1f}-{max(tk):.1f}] | wire {wire:.1f}MB"
                )


def main() -> None:
    verify_cross_format()
    oxe_rows = verify_oxe_cohere()
    print_summary(oxe_rows)


if __name__ == "__main__":
    main()
