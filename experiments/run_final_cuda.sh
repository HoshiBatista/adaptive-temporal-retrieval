#!/usr/bin/env bash
# FC launcher: secondary transfer/validation jobs first, the single-use test447 job last.
# Refuses to run on a dirty tree or on a HEAD that is not pushed to origin/main, so the
# frozen protocol (docs/final_cuda_protocol.md) provably precedes every FC inference.
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG=configs/experiments/cuda_20261201/final_cuda_fc.json
ROOT=artifacts/cuda_20261201/final_cuda_v1

if [ -n "$(git status --porcelain)" ]; then
  echo "refusing: working tree is not clean" >&2; exit 1
fi
git fetch -q origin
if [ "$(git rev-parse HEAD)" != "$(git rev-parse origin/main)" ]; then
  echo "refusing: HEAD is not origin/main (push the protocol first)" >&2; exit 1
fi
if [ -e "$ROOT" ]; then
  echo "refusing: $ROOT already exists (one run per job)" >&2; exit 1
fi
mkdir -p "$ROOT"
git rev-parse HEAD > "$ROOT/source_commit.txt"

run() {
  local job=$1 out=$2; shift 2
  echo "[$(date -u +%H:%M:%S)] start $job" | tee -a "$ROOT/queue.log"
  uv run --frozen python -m temporalproof.evaluation.final_cuda \
    --config "$CONFIG" --job "$job" --output-dir "$ROOT/$out" "$@" \
    > "$ROOT/$out.stdout" 2>&1
  echo "[$(date -u +%H:%M:%S)] done  $job" | tee -a "$ROOT/queue.log"
}

run transfer:university transfer_university
run transfer:terms_of_service transfer_terms_of_service
run transfer:law transfer_law
run validation validation
run test test --confirm-single-use
echo "FC queue finished" | tee -a "$ROOT/queue.log"
