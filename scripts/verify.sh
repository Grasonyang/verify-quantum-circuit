#!/bin/sh
# 用官方驗證程式驗一份提交，印出 status 與 score（score 越低越好）。
#
# 用法：scripts/verify.sh <invsqrt|dqi|dfthcsos> [提交檔或資料夾] [官方驗證程式的額外參數...]
#   不給提交檔時，驗官方範例提交。
#   結果寫到 out/verify/<題目>.json，驗證程式的訊息與記憶體用量寫到同名 .err。
#   環境變數 VERIFY_OUT 可改輸出資料夾。
#
# 例：scripts/verify.sh invsqrt out/invsqrt.kmb
#     scripts/verify.sh invsqrt out/invsqrt.kmb --salt abc     （換一組量測結果的亂數）
#
# GB10 規則（AGENTS.md）：dqi 驗證會把整個電路載入記憶體（約 9.3 GB），
# 所以 dqi 固定 --max-workers 1，並經過 scripts/dqi_queue.sh 排隊：一次只跑一個，
# 可用記憶體不足 16 GB 時先等。
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DATA=~/.datasets/google-vqcc/data
V=$DATA/verifiers
S=$DATA/sample_submission
PY="$ROOT/.venv/bin/python"
OUT=${VERIFY_OUT:-$ROOT/out/verify}

usage() { sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 64; }
[ $# -ge 1 ] || usage
task=$1; shift

case $task in
  invsqrt)  default=$S/invsqrt.kmb ;;
  dqi)      default=$S/dqi.kmb ;;
  dfthcsos) default=$S/dfthcsos ;;
  *) echo "不認識的題目：$task" >&2; usage ;;
esac

# 第一個參數不是 -- 開頭，就當成提交檔；否則用官方範例。
sub=$default
if [ $# -ge 1 ]; then
  case $1 in
    -*) ;;
    *) sub=$1; shift ;;
  esac
fi
[ -e "$sub" ] || { echo "找不到提交：$sub" >&2; exit 66; }
sub=$(realpath "$sub")

if [ "$task" = dqi ]; then
  # 還沒排隊就先去 dqi 佇列排隊，拿到鎖後佇列會重新執行這個腳本。
  if [ -z "${VQCC_DQI_LOCKED:-}" ]; then
    exec "$ROOT/scripts/dqi_queue.sh" "$ROOT/scripts/verify.sh" dqi "$sub" "$@"
  fi
  if pgrep -f '^[^ ]*python[0-9.]* [^ ]*verify_submission_dqi.py' > /dev/null; then
    echo "已經有一個 dqi 驗證在跑，一次只能跑一個。" >&2; exit 75
  fi
  avail=$(free -g | awk '/^Mem:/ {print $7}')
  if [ "$avail" -lt 16 ]; then
    echo "可用記憶體只有 ${avail} GB，不到 16 GB，不跑 dqi 驗證。" >&2; exit 75
  fi
fi

mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)  # 轉成絕對路徑，下面會 cd 到驗證程式的資料夾
export OPENBLAS_NUM_THREADS=4
cd "$V" || exit 1
echo "== $task: $sub"
case $task in
  invsqrt)  set -- invsqrt/verify_submission_invsqrt.py "$sub" --max-workers 8 "$@" ;;
  dqi)      set -- dqi/verify_submission_dqi.py "$sub" "$@" --max-workers 1 ;;
  dfthcsos) set -- dfthcsos/verify.py "$sub" "$@" ;;
esac
/usr/bin/time -v "$PY" "$@" > "$OUT/$task.json" 2> "$OUT/$task.err"
code=$?

"$PY" - "$OUT/$task.json" <<'EOF' || tail -n 30 "$OUT/$task.err" | grep -v '^\s'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"status={d['status']}  score={d.get('score')}")
if "error" in d:
    print("error:", d["error"])
EOF
echo "exit=$code $(grep -E 'Elapsed|Maximum resident' "$OUT/$task.err" | tr -s ' \t' ' ' | tr '\n' ' ')"
echo "詳細結果：$OUT/$task.json"
exit $code
