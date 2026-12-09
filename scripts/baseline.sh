#!/bin/sh
# Baseline: the official verifiers on the official sample submissions.
# gx10 (aarch64) uses kickmix 1.0.0 built from source; data in ~/.datasets/google-vqcc/.
# GB10 rule (AGENTS.md): each run's total allocation stays <= 4 GiB, except the dqi
# verifier, which loads the whole 886 MB circuit (about 9.3 GB) and may use up to 12 GB
# (user exception, 2026-12-09): one worker, one run at a time, check `free -g` first.
# Usage: scripts/baseline.sh [invsqrt|dqi|dfthcsos ...]   (default: all three)
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
V=~/.datasets/google-vqcc/data/verifiers
S=~/.datasets/google-vqcc/data/sample_submission
OUT="$ROOT/results/baseline"
PY="$ROOT/.venv/bin/python"
mkdir -p "$OUT"
export OPENBLAS_NUM_THREADS=4
cd "$V"
run() {
  name=$1; shift
  echo "== $name: $*"
  /usr/bin/time -v "$PY" "$@" > "$OUT/$name.json" 2> "$OUT/$name.err"
  echo "exit=$? $(grep -E 'Elapsed|Maximum resident' "$OUT/$name.err" | tr -s ' ' | tr '\n' ' ')"
}
for task in ${*:-invsqrt dqi dfthcsos}; do
  case $task in
    invsqrt) run invsqrt invsqrt/verify_submission_invsqrt.py "$S/invsqrt.kmb" --max-workers 8 ;;
    dqi) run dqi dqi/verify_submission_dqi.py "$S/dqi.kmb" --max-workers 1 ;;
    dfthcsos) run dfthcsos dfthcsos/verify.py "$S/dfthcsos/" ;;
    *) echo "unknown task $task"; exit 64 ;;
  esac
done
