#!/bin/sh
# 排隊執行一個會載入 dqi 電路的指令：同一時間只會有一個在跑。
#
# 用法：scripts/dqi_queue.sh <指令> [參數...]
#   例：scripts/dqi_queue.sh scripts/verify.sh dqi out/dqi.kmb --salt abc
#   scripts/verify.sh dqi 與 scripts/smoke.py dqi 會自己走這個佇列，不必手動包。
#
# 步驟：
#   1. 用 flock 鎖住 ~/.cache/vqcc/dqi.lock（所有 worktree 共用同一個鎖），
#      已經有人拿著鎖就排隊等。
#   2. 拿到鎖之後，如果還有沒經過佇列的 dqi 驗證在跑，或可用記憶體不到
#      16 GB，就每 30 秒再看一次；等超過 DQI_WAIT_MIN 分鐘就放棄（exit 75）。
#   3. 執行指令。指令結束（行程結束）才會放開鎖。
#
# 環境變數：DQI_LOCK（鎖檔）、DQI_MIN_AVAIL_GB（預設 16）、DQI_WAIT_MIN（預設 120）。
#
# 為什麼要排隊：GB10 的 CPU 與 GPU 共用記憶體，完整的 dqi 驗證約 9.3 GB，
# 兩個同時跑就可能把機器記憶體用光而死機（AGENTS.md）。
set -u
LOCK=${DQI_LOCK:-$HOME/.cache/vqcc/dqi.lock}
NEED_GB=${DQI_MIN_AVAIL_GB:-16}
WAIT_MIN=${DQI_WAIT_MIN:-120}

if [ $# -lt 1 ]; then
  sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'
  exit 64
fi

mkdir -p "$(dirname "$LOCK")"
# 檔案描述子 9 打開鎖檔；flock 鎖住它。exec 換成指令後 9 仍開著，鎖就一直在。
exec 9>>"$LOCK"
if ! flock -n 9; then
  echo "[dqi 佇列] 另一個 dqi 工作拿著鎖，排隊等待…（$(date +%T)）" >&2
  flock 9
fi
echo "[dqi 佇列] 拿到鎖（$(date +%T)，pid $$）" >&2

waited=0
while :; do
  avail=$(free -g | awk '/^Mem:/ {print $7}')
  if pgrep -f '^[^ ]*python[0-9.]* [^ ]*verify_submission_dqi.py' > /dev/null; then
    reason="已經有一個 dqi 驗證在跑（不是經過佇列啟動的）"
  elif [ "$avail" -lt "$NEED_GB" ]; then
    reason="可用記憶體只有 ${avail} GB，不到 ${NEED_GB} GB"
  else
    break
  fi
  if [ "$waited" -ge $((WAIT_MIN * 60)) ]; then
    echo "[dqi 佇列] 等了 ${WAIT_MIN} 分鐘仍不能跑：$reason。放棄。" >&2
    exit 75
  fi
  echo "[dqi 佇列] 等待中：$reason" >&2
  sleep 30
  waited=$((waited + 30))
done

# 告訴下層的 verify.sh／smoke.py：鎖已經拿到了，不要再排一次隊。
VQCC_DQI_LOCKED=1
export VQCC_DQI_LOCKED
exec "$@"
