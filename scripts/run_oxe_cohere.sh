#!/usr/bin/env bash
set -euo pipefail

# Reproducible runner for oxe-tensors (2,048 rows) & cohere-wiki-emb-1024 (500K rows)
# on AWS S3 and local filesystem using bench/planar-bench.
#
# Required environment variables:
#   BENCH_S3_BUCKET  Target S3 bucket name (without s3:// prefix)
# Optional environment variables:
#   BENCH_REGION     AWS region (default: us-west-2)
#   BENCH_WORK_DIR   Working directory containing canonical/*.arrow (default: ~/bench)
#   BENCH_OUT_DIR    Output directory for JSON results (default: $BENCH_WORK_DIR/results/oxe_cohere)
#   PLANAR_BIN       Path to compiled planar-bench binary

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${BENCH_WORK_DIR:-$HOME/bench}"
OUT_DIR="${BENCH_OUT_DIR:-$WORK_DIR/results/oxe_cohere}"
STAGE_DIR="$WORK_DIR/stage_oxe_cohere"
S3_BUCKET="${BENCH_S3_BUCKET:?Set BENCH_S3_BUCKET to your S3 bucket name}"
AWS_REGION="${BENCH_REGION:-us-west-2}"
PLANAR_BIN="${PLANAR_BIN:-$REPO_ROOT/bench/planar-bench/target/release/planar-bench}"

mkdir -p "$OUT_DIR" "$STAGE_DIR"
export AWS_REGION="$AWS_REGION"
export AWS_DEFAULT_REGION="$AWS_REGION"
export LANCE_CPU_THREADS="${LANCE_CPU_THREADS:-4}"

run_suite() {
  local ds_name="$1"
  local input_arrow="$2"
  local backend="$3"
  local proj_csv="$4"
  local take_reps="$5"

  for round in r-1 r0 r1 r2; do
    for ver in 2.2 2.3; do
      local tag="main-${ver}"
      local out_json="$OUT_DIR/${ds_name}-${backend}-${round}-${tag}.json"
      local uri
      if [[ "$backend" == "s3" ]]; then
        uri="s3://${S3_BUCKET}/oxe_cohere/${ds_name}-${round}-${tag}"
      else
        uri="${STAGE_DIR}/${ds_name}-${round}-${tag}"
        rm -rf "$uri"
        mkdir -p "$uri"
      fi

      echo "=== ${ds_name} | ${backend} | ${round} | Lance ${ver} (take_reps=${take_reps}) ==="
      BENCH_MEDIAN_TAKE_REPS="$take_reps" \
        "$PLANAR_BIN" \
        "$input_arrow" \
        "$uri" \
        "$ver" \
        "$out_json" \
        "$proj_csv"
    done
  done
}

run_suite "oxe-tensors" "$WORK_DIR/canonical/oxe-tensors-2048.arrow" "s3" "source,episode_index,step_index" 1
run_suite "oxe-tensors" "$WORK_DIR/canonical/oxe-tensors-2048.arrow" "local" "source,episode_index,step_index" 1
run_suite "cohere-wiki-emb-1024" "$WORK_DIR/canonical/cohere-wiki-emb-1024.arrow" "s3" "id,title" 10
run_suite "cohere-wiki-emb-1024" "$WORK_DIR/canonical/cohere-wiki-emb-1024.arrow" "local" "id,title" 1

echo "Done. Results written to $OUT_DIR"
