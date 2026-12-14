#!/bin/sh
# 快速迴圈的檢查步驟：對一份 dqi.kmb 重播三組輸入，印出 qubit、每發 Toffoli、失敗數。
#   1. 官方抽樣的前 8 批（2,048 發，預設 salt）
#   2. 已知會讓 d856 失敗的 50 個輸入 + weight 16–35 各 5 發（out/dqi_gen/shots/fails.npz）
#   3. weight 0–24 各 10 發（out/dqi_gen/shots/lowweights.npz），看低 weight 的門檻在哪
# 用法：tools/dqi_gen/quick_check.sh <dqi.kmb> <名稱>      （結果在 out/dqi_gen/replay/<名稱>_*）
# 記憶體：約 300 MiB；時間：約 20 秒。
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
PY="$ROOT/.venv/bin/python"
KMB=$1; NAME=$2
OUT="$ROOT/out/dqi_gen/replay"
SH="$ROOT/out/dqi_gen/shots"
"$PY" "$ROOT/tools/dqi_replay.py" "$KMB" --out "$OUT/${NAME}_s0" --batches 0-7 --group 8 > /dev/null 2>&1
"$PY" "$ROOT/tools/dqi_replay.py" "$KMB" --out "$OUT/${NAME}_fails" --shots-npz "$SH/fails.npz" --group 8 > /dev/null 2>&1
"$PY" "$ROOT/tools/dqi_replay.py" "$KMB" --out "$OUT/${NAME}_low" --shots-npz "$SH/lowweights.npz" --group 8 > /dev/null 2>&1
"$PY" - "$KMB" "$OUT" "$NAME" <<'PYEOF'
import collections, json, sys
sys.path.insert(0, __import__('os').path.join(sys.argv[2], '..', '..', '..', 'tools'))
from kmb_stream import Kmb
kmb, out, name = sys.argv[1:4]
h = Kmb(kmb).header
print(f"{name}: qubits={h['num_qubits']} static_T={h['num_3q']}")
for tag, label in (('s0', '官方 2,048 發'), ('fails', 'd856 失敗輸入 + w16–35'), ('low', 'weight 0–24')):
    r = json.load(open(f'{out}/{name}_{tag}/replay.json'))
    c = collections.Counter(f['weight'] for f in r['failures'])
    print(f"  {label}: shots={r['shots']} value_err={r['value_errors']} phase_err={r['phase_errors']} "
          f"mean_T={r['mean_toffoli']:.2f} 失敗的 weight={sorted(c.items())}")
PYEOF
