#!/bin/sh
# 一個量化結果 → 完整提交 → 官方驗證（兩個 salt）。
# 用法：tools/dfthcsos/e2e/run_point.sh <名字> <squant 輸出 npz> [compile 種子數，預設 4]
# 產物都在 out/e2e/<名字>/：table.npz（finish）、loaders/（compile_tri）、sub/（build，提交資料夾）、verify_s1|s2/
set -eu
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$ROOT"
name=$1; q=$2; seeds=${3:-4}
D=out/e2e/$name
mkdir -p "$D"
PY=.venv/bin/python
echo "== finish $(date +%T)"
$PY -u tools/dfthcsos/e2e/finish.py --q "$q" --out "$D/table.npz" > "$D/finish.log" 2>&1
tail -1 "$D/finish.log"
echo "== compile $(date +%T)"
$PY -u tools/dfthcsos/loader2/compile_tri.py --words "$D/table.npz" --out "$D/loaders" --seeds "$seeds" --procs 8 \
  > "$D/compile.log" 2>&1
tail -1 "$D/compile.log"
echo "== build $(date +%T)"
shape=$($PY -c "import numpy as np,sys; print(*np.load(sys.argv[1])['W'].shape)" "$D/table.npz")
$PY -u tools/dfthcsos/build.py --loaders "$D/loaders" --weights "$D/table.npz" --shape $shape --out "$D/sub" > "$D/build.log" 2>&1 || {
  tail -3 "$D/build.log"; exit 1; }
tail -1 "$D/build.log"
for s in 1 2; do
  echo "== verify salt e2e$s $(date +%T)"
  VERIFY_OUT=$D/verify_s$s scripts/verify.sh dfthcsos "$D/sub" --salt "e2e$s" | head -2
done
echo "== done $(date +%T)"
