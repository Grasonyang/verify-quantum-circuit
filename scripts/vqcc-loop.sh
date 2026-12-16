#!/usr/bin/env bash
# Basic Memory 工單自動輪詢：定時看 vqcc 專案有沒有派給 Claude 的工單，有才喚醒 Claude CLI。
#
# 用法：scripts/vqcc-loop.sh [--once] [--interval <秒>] [--dry-run] [--timeout <秒>] [--order <WO-NNN>]
#   --once            只跑一輪就退出（測試、cron、systemd timer 用）
#   --interval <秒>   持續迴圈模式，兩輪之間的間隔（預設 300）
#   --dry-run         只印掃描結果與會執行的指令，不啟動 Claude CLI、不寫任何檔案
#   --timeout <秒>    單張工單的執行上限（預設 2700 = 45 分鐘）
#   --order <WO-NNN>  只處理指定編號的那一張待辦工單（編號須符合 ^WO-[0-9]{3}$），其他工單一律不碰；
#                     隱含單輪語意（沒帶 --once 也只跑一輪）。符合條件：檔名是 <WO-NNN>.md 或以
#                     <WO-NNN>- 開頭的 .md，或 frontmatter 的 order_id 等於 <WO-NNN>；且仍是待辦狀態
#
# 背景常駐啟動範例（在 repo 根目錄執行）：
#   nohup scripts/vqcc-loop.sh --interval 300 >>logs/vqcc-loop/daemon.log 2>&1 &
#   tmux new -d -s vqcc-loop 'scripts/vqcc-loop.sh --interval 300'
#
# 每一輪的步驟：
#   1. 純本機掃描工單目錄的 .md frontmatter，找 type: work-order、owner: claude、
#      status 為 queued（待執行）或 approved（總指揮核准、待合併）的工單。
#      這一步不啟動 claude，不耗 token。
#   2. 沒有符合的工單就結束這一輪。
#   3. 有的話依路徑排序取最早的一張，切到 repo 後用 claude -p 執行（queued 與 approved
#      的 prompt 不同），完整輸出寫到 logs/vqcc-loop/<時間>-<工單>.log。
#   4. claude 非正常退出、逾時、撿到 queued 的工單結束後仍是 queued、或撿到 approved 的工單
#      結束後 owner 仍是 claude，都算一次失敗。
#      同一張工單連續失敗 2 次就不再撿。何時重新計數，依撿到時的 status 不同：
#        queued：工單內容有改動（sha256 變了）就重新計數。
#        approved：內容改動不會歸零（避免主 Agent 改寫內文卻沒改 owner 而無限重撿），
#                  只有 owner 不再是 claude，或總指揮把 status 改回 queued，才會清零。
#
# 同一時間只會有一個實例：用 flock 鎖 /tmp/vqcc-loop.lock，搶不到鎖就直接退出。
#
# 環境變數（都有預設值）：
#   VQCC_ORDERS_DIR       工單目錄（預設 ~/services/basic-memory/knowledge/vqcc/orders）
#   VQCC_LOOP_LOCK        鎖檔（預設 /tmp/vqcc-loop.lock）
#   VQCC_LOOP_STATE       失敗次數紀錄目錄（預設 ~/.cache/vqcc/loop）
#   VQCC_LOOP_LOG_DIR    log 目錄（預設 <repo>/logs/vqcc-loop）
#   VQCC_LOOP_MAX_FAILS   連續失敗幾次後停止撿該張單（預設 2）
#   VQCC_CLAUDE_BIN       claude 執行檔（預設 claude）
#   VQCC_MODEL            模型（預設 fable）；effort 固定 medium，不提供覆寫
#   VQCC_PERMISSION_MODE  權限模式（預設 auto）
#   VQCC_OUTPUT_FORMAT    claude 輸出格式 text | json | stream-json（預設 text）
#
# 結束碼：0 正常（含「沒有待辦工單」；不帶 --order 時「已有實例在跑」也是 0）；
#         1 這一輪工單執行失敗（僅 --once 或 --order）；
#         2 帶 --order 但目標工單找不到、不在待辦狀態（status 不是 queued／approved 或 owner 不是 claude）、
#           或已達失敗上限被跳過；
#         64 參數錯誤（含 --order 缺值或格式不符）；69 找不到必要指令；
#         75 帶 --order 但搶不到鎖（已有實例在跑，呼叫端可稍後重試）。
set -u

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ORDERS_DIR=${VQCC_ORDERS_DIR:-$HOME/services/basic-memory/knowledge/vqcc/orders}
LOCK=${VQCC_LOOP_LOCK:-/tmp/vqcc-loop.lock}
STATE_DIR=${VQCC_LOOP_STATE:-$HOME/.cache/vqcc/loop}
MAX_FAILS=${VQCC_LOOP_MAX_FAILS:-2}
CLAUDE_BIN=${VQCC_CLAUDE_BIN:-claude}
MODEL=${VQCC_MODEL:-fable}
PERMISSION_MODE=${VQCC_PERMISSION_MODE:-auto}
OUTPUT_FORMAT=${VQCC_OUTPUT_FORMAT:-text}
LOG_DIR=${VQCC_LOOP_LOG_DIR:-$REPO/logs/vqcc-loop}
PROTOCOL_NOTE='decisions/無人值守指揮鏈與派工協定.md'

ONCE=0
DRY_RUN=0
INTERVAL=300
TIMEOUT=2700
ORDER='' # --order 指定的工單編號；空字串代表不限定，維持原本「撿最早一張」的行為

usage() { sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; }
log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }
is_pos_int() { case $1 in '' | *[!0-9]* | 0*) return 1 ;; *) return 0 ;; esac; }

while [ $# -gt 0 ]; do
  case $1 in
    --once) ONCE=1 ;;
    --dry-run) DRY_RUN=1 ;;
    --interval | --timeout)
      if [ $# -lt 2 ] || ! is_pos_int "$2"; then
        echo "$1 需要一個正整數（秒）" >&2
        exit 64
      fi
      if [ "$1" = --interval ]; then INTERVAL=$2; else TIMEOUT=$2; fi
      shift
      ;;
    --order)
      if [ $# -lt 2 ] || ! [[ $2 =~ ^WO-[0-9]{3}$ ]]; then
        echo "--order 需要一個格式為 WO-NNN（三位數字）的工單編號" >&2
        exit 64
      fi
      ORDER=$2
      ONCE=1 # --order 隱含單輪語意
      shift
      ;;
    -h | --help) usage; exit 0 ;;
    *) echo "不認得的參數：$1" >&2; usage >&2; exit 64 ;;
  esac
  shift
done

for tool in flock timeout awk sha256sum "$CLAUDE_BIN"; do
  # dry-run 不會啟動 claude，所以沒裝也讓它過
  if ! command -v "$tool" >/dev/null 2>&1 && ! { [ "$DRY_RUN" = 1 ] && [ "$tool" = "$CLAUDE_BIN" ]; }; then
    echo "找不到指令：$tool" >&2
    exit 69
  fi
done

# ---- 工單掃描（純本機，不耗 token）----

# 讀 frontmatter 的一個欄位值（去掉引號與行尾空白）；沒有 frontmatter 或沒有該欄位就印空字串。
fm_field() { # <檔案> <欄位>
  awk -v key="$2" '
    NR == 1 { if ($0 !~ /^---[ \t\r]*$/) exit; next }
    /^---[ \t\r]*$/ { exit }
    index($0, key ":") == 1 {
      v = substr($0, length(key) + 2)
      sub(/^[ \t]+/, "", v); sub(/[ \t\r]+$/, "", v)
      gsub(/^["\047]|["\047]$/, "", v)
      print v; exit
    }' "$1" 2>/dev/null
}

is_pending_for_claude() { # <檔案>；queued（待執行）或 approved（總指揮核准、待合併）都算
  local status
  status=$(fm_field "$1" status)
  [ "$(fm_field "$1" type)" = work-order ] &&
    { [ "$status" = queued ] || [ "$status" = approved ]; } &&
    [ "$(fm_field "$1" owner)" = claude ]
}

# 該檔是否屬於 --order 指定的工單：檔名是 <ORDER>.md 或以 <ORDER>- 開頭的 .md，或 frontmatter order_id 等於 <ORDER>。
matches_order() { # <檔案>
  local base
  base=$(basename "$1")
  [ "$base" = "$ORDER.md" ] && return 0
  case $base in "$ORDER"-*.md) return 0 ;; esac
  [ "$(fm_field "$1" order_id)" = "$ORDER" ]
}

order_slug() { # <檔案> → 可當檔名用的工單代號
  basename "$1" .md | tr -c 'A-Za-z0-9._\n-' '_' | sed 's/^_*//; s/_*$//'
}

# ---- 失敗次數（檔案內容：<次數> <key>）----
# key 由 fail_key 決定：queued 工單用當時的 sha256（內容改動就重計）；
# approved 工單用固定字串 approved（內容改動不歸零，只有 owner 不再是 claude 或退回 queued 才清零）。

fail_file() { printf '%s/fail/%s' "$STATE_DIR" "$(order_slug "$1")-$(printf '%s' "$1" | sha256sum | cut -c1-8)"; }
order_hash() { sha256sum "$1" 2>/dev/null | cut -d' ' -f1; }

fail_key() { # <檔案>；approved 印固定字串 approved，其他狀態印工單內容的 sha256
  if [ "$(fm_field "$1" status)" = approved ]; then
    echo approved
  else
    order_hash "$1"
  fi
}

fail_count() { # <檔案>；key 變了就從 0 算起（queued：內容有改；approved：被改回 queued）
  local f count key
  f=$(fail_file "$1")
  [ -f "$f" ] || { echo 0; return; }
  read -r count key <"$f" || true
  if [ "$key" = "$(fail_key "$1")" ] && is_pos_int "${count:-}"; then echo "$count"; else echo 0; fi
}

record_failure() { # <檔案> → 印出新的次數
  local n
  n=$(($(fail_count "$1") + 1))
  mkdir -p "$STATE_DIR/fail"
  printf '%s %s\n' "$n" "$(fail_key "$1")" >"$(fail_file "$1")"
  echo "$n"
}

clear_failure() { rm -f "$(fail_file "$1")"; }

# 工單已不在待辦（例如 approved 工單的 owner 被改掉）時，清掉它留下的 approved 失敗紀錄。
# queued 的紀錄不動：它綁 sha256，內容一改自然失效。
clear_stale_approved() { # <檔案>
  local f count key
  f=$(fail_file "$1")
  [ -f "$f" ] || return 0
  read -r count key <"$f" || true
  if [ "${key:-}" = approved ]; then
    rm -f "$f"
  fi
  return 0
}

# ---- 執行一張工單 ----

build_prompt() { # <工單相對於 vqcc 專案的路徑> <工單目前的 status：queued | approved>
  if [ "$2" = approved ]; then
    cat <<EOF
你是 VQCC 無人值守 loop 的主 Agent，這是一次性的非互動執行，使用者不在線上，不要提問等待回覆。

請處理 Basic Memory 專案 \`vqcc\` 的這張工單：\`$1\`

步驟：
1. 用 Basic Memory 工具讀取 \`vqcc\` 專案的 \`$PROTOCOL_NOTE\` 與上面這張工單，全程遵守該協定與本 repo 的 AGENTS.md。
2. 確認工單：讀工單時記下 checksum；若 status 不是 approved 或 owner 不是 claude，
   什麼都不要做，說明原因後直接結束。
3. 檢查工單 frontmatter \`branch\` 指定的分支存在，在該分支上重跑驗證：
   工單有寫驗收指令就照工單的驗收指令複驗，否則跑 \`scripts/verify.sh\`；親自跑，不沿用舊戰報的數字。
4. 驗證通過就把該分支併回 \`main-ai\`；不要 git push、不要提交 Kaggle。
5. 用 bm_edit 帶 checksum 更新工單：補寫合併 commit hash，並把 owner 改成 none（status 維持 approved）。
6. 驗證失敗、合併衝突或遇到規格外問題：不要合併、不要強制覆蓋，把 status 改成 blocked、owner 改成 gemini，
   在工單或戰報寫明原因與原始錯誤訊息（戰報寫進 \`vqcc\` 專案的 \`reports/\`，
   要內嵌指令與原始輸出，不能只寫本機路徑）。
無論結果如何，結束前工單的 owner 都不能還是 claude。
EOF
  else
    cat <<EOF
你是 VQCC 無人值守 loop 的主 Agent，這是一次性的非互動執行，使用者不在線上，不要提問等待回覆。

請處理 Basic Memory 專案 \`vqcc\` 的這張工單：\`$1\`

步驟：
1. 用 Basic Memory 工具讀取 \`vqcc\` 專案的 \`$PROTOCOL_NOTE\` 與上面這張工單，全程遵守該協定與本 repo 的 AGENTS.md。
2. 認領工單：讀工單時記下 checksum，用 bm_edit 帶 checksum 把 frontmatter 的 status 從 queued 改成 in_progress。
   如果 status 已經不是 queued、owner 不是 claude，或 checksum 不符（有人同時改過），就什麼都不要做，說明原因後直接結束。
3. 依工單內容完成工作。子 agent 依協定分級派工；不要自行發起 council 或 deep research；
   不要 git push、不要提交 Kaggle；遇到規格外問題或停損條件就停手改走第 5 步的 blocked。
4. 把戰報寫進 \`vqcc\` 專案的 \`reports/\`：包含關鍵程式碼或 git diff、實際執行的驗證指令與原始輸出，
   不能只寫本機檔案路徑（總指揮讀不到本機檔案）。
5. 最後更新工單 frontmatter（同樣帶 checksum）：
   - 完成：status 改成 awaiting_review、owner 改成 gemini，並連結戰報。
   - 做不下去：status 改成 blocked、同時 owner 改成 gemini，在工單或戰報寫明原因與原始錯誤訊息。
   無論結果如何，結束前工單都不能停在 queued 或 in_progress。
EOF
  fi
}

CHILD_PID=''
on_signal() {
  log "收到中止訊號，結束輪詢"
  [ -n "$CHILD_PID" ] && kill "$CHILD_PID" 2>/dev/null
  exit 130
}

run_order() { # <工單檔案>；回傳 0 成功、1 失敗
  local file=$1 slug rel prompt log_file rc status owner n started picked
  slug=$(order_slug "$file")
  rel=orders/${file#"$ORDERS_DIR"/}
  picked=$(fm_field "$file" status) # 撿到時的狀態（queued 或 approved），決定 prompt 與結束檢查
  prompt=$(build_prompt "$rel" "$picked")
  log_file=$LOG_DIR/$(date '+%Y%m%d-%H%M%S')-$slug.log
  [ -e "$log_file" ] && log_file=${log_file%.log}-$$.log # 同一秒內重跑時不要蓋掉前一份

  local -a cmd=(timeout --kill-after=30 "$TIMEOUT" "$CLAUDE_BIN" -p "$prompt"
    --model "$MODEL" --effort medium --permission-mode "$PERMISSION_MODE"
    --output-format "$OUTPUT_FORMAT" --name "vqcc-loop-$slug")
  # stream-json 在 -p 模式下要搭配 --verbose
  [ "$OUTPUT_FORMAT" = stream-json ] && cmd+=(--verbose)

  if [ "$DRY_RUN" = 1 ]; then
    log "[dry-run] 會撿這張工單：$rel"
    log "[dry-run] 工單狀態：$picked"
    log "[dry-run] 工作目錄：$REPO"
    log "[dry-run] log 檔：$log_file"
    local -a shown=("${cmd[@]}")
    shown[5]='<PROMPT>'
    log "[dry-run] 指令：${shown[*]}"
    printf -- '----- PROMPT -----\n%s\n------------------\n' "$prompt"
    return 0
  fi

  mkdir -p "$LOG_DIR"
  {
    echo "# vqcc-loop 工單執行紀錄"
    echo "# 工單：$rel"
    echo "# 開始：$(date '+%F %T')"
    echo "# 逾時上限：${TIMEOUT}s　模型：$MODEL（effort medium）　權限模式：$PERMISSION_MODE"
    echo "# ---- claude 輸出 ----"
  } >"$log_file"

  log "執行工單 $rel（上限 ${TIMEOUT}s），log：$log_file"
  started=$(date +%s)
  # 9>&- ：不讓 claude 與它的子行程繼承鎖檔，免得腳本結束後鎖還被佔著
  (cd "$REPO" && exec "${cmd[@]}" </dev/null >>"$log_file" 2>&1 9>&-) &
  CHILD_PID=$!
  wait "$CHILD_PID"
  rc=$?
  CHILD_PID=''

  status=$(fm_field "$file" status)
  owner=$(fm_field "$file" owner)
  local reason=''
  if [ "$rc" = 124 ] || [ "$rc" = 137 ]; then
    reason="逾時（超過 ${TIMEOUT}s，已強制結束）"
  elif [ "$rc" != 0 ]; then
    reason="claude 非正常退出（exit $rc）"
  elif [ "$picked" = queued ] && [ "$status" = queued ]; then
    reason="claude 正常結束但工單仍是 queued（沒有被認領）"
  elif [ "$picked" = approved ] && [ "$owner" = claude ]; then
    reason="claude 正常結束但 approved 工單的 owner 仍是 claude（沒有完成合併收尾）"
  fi

  {
    echo "# ---- 結束 ----"
    echo "# 結束：$(date '+%F %T')　耗時：$(($(date +%s) - started))s　exit：$rc　工單狀態：${status:-<讀不到>}　owner：${owner:-<讀不到>}"
    [ -n "$reason" ] && echo "# 失敗：$reason"
  } >>"$log_file"

  if [ -n "$reason" ]; then
    n=$(record_failure "$file")
    log "錯誤：工單 $rel 失敗（第 $n 次）：$reason。工單狀態：${status:-<讀不到>}，owner：${owner:-<讀不到>}"
    if [ "$n" -ge "$MAX_FAILS" ]; then
      if [ "$picked" = approved ]; then
        log "警告：工單 $rel 已連續失敗 $n 次，之後不再撿這張單（approved 工單改動內容不會重新計數，要把 owner 改掉或退回 queued 才會重計）"
      else
        log "警告：工單 $rel 已連續失敗 $n 次，之後不再撿這張單（改動工單內容後會重新計數）"
      fi
    fi
    return 1
  fi

  clear_failure "$file"
  log "工單 $rel 執行完畢，目前狀態：$status，owner：${owner:-<讀不到>}"
  [ "$status" = in_progress ] && log "警告：工單 $rel 還停在 in_progress，claude 沒有收尾，請人工確認"
  return 0
}

# ---- 一輪 ----

run_round() { # 回傳 0：沒事或成功；1：工單執行失敗；2：（僅 --order）目標工單找不到、不在待辦或已達失敗上限
  local -a files=() queued=()
  local f n scanned

  if [ ! -d "$ORDERS_DIR" ]; then
    if [ -n "$ORDER" ]; then
      log "錯誤：工單目錄不存在（$ORDERS_DIR），找不到指定的工單 $ORDER"
      return 2
    fi
    log "工單目錄不存在（$ORDERS_DIR），視為沒有待辦工單"
    return 0
  fi

  mapfile -d '' files < <(find "$ORDERS_DIR" -type f -name '*.md' -print0 | LC_ALL=C sort -z)
  scanned=${#files[@]}
  if [ -n "$ORDER" ]; then
    # 只留下屬於指定工單的檔案，其他工單一律不碰（包含不清它們的失敗紀錄）
    local -a matched=()
    for f in "${files[@]}"; do
      matches_order "$f" && matched+=("$f")
    done
    files=("${matched[@]}")
    if [ ${#files[@]} -eq 0 ]; then
      log "錯誤：找不到指定的工單 $ORDER（掃描 $scanned 個 .md，沒有檔名或 order_id 符合的）"
      return 2
    fi
  fi
  for f in "${files[@]}"; do
    if is_pending_for_claude "$f"; then
      queued+=("$f")
    elif [ "$DRY_RUN" = 0 ]; then
      clear_stale_approved "$f" # dry-run 不寫任何檔案，所以不清
    fi
  done

  if [ ${#queued[@]} -eq 0 ]; then
    if [ -n "$ORDER" ]; then
      log "錯誤：工單 $ORDER 不在待辦狀態（需要 type: work-order、owner: claude、status 為 queued 或 approved），符合編號的檔案：${files[*]#"$ORDERS_DIR"/}"
      return 2
    fi
    log "沒有待辦工單（掃描 ${#files[@]} 個 .md）"
    return 0
  fi
  log "找到 ${#queued[@]} 張待辦工單（掃描 $scanned 個 .md）"

  for f in "${queued[@]}"; do
    n=$(fail_count "$f")
    if [ "$n" -ge "$MAX_FAILS" ]; then
      log "警告：跳過 orders/${f#"$ORDERS_DIR"/}（已連續失敗 $n 次，需人工處理）"
      continue
    fi
    run_order "$f"
    return $?
  done

  log "待辦工單都已達失敗上限，這一輪不啟動 claude"
  [ -n "$ORDER" ] && return 2
  return 0
}

# ---- 主流程 ----

if [ "$DRY_RUN" = 0 ]; then
  exec 9>"$LOCK"
  if ! flock -n 9; then
    log "已有另一個 vqcc-loop 在執行（$LOCK），這次不啟動"
    [ -n "$ORDER" ] && exit 75 # 指定工單時讓呼叫端知道沒跑成，可稍後重試
    exit 0
  fi
fi
trap on_signal INT TERM

if [ "$ONCE" = 1 ]; then
  run_round
  exit $?
fi

log "開始輪詢：每 ${INTERVAL}s 一輪，單張工單上限 ${TIMEOUT}s$([ "$DRY_RUN" = 1 ] && echo '（dry-run）')"
while :; do
  run_round || true
  sleep "$INTERVAL" 9>&- &
  CHILD_PID=$!
  wait "$CHILD_PID"
  CHILD_PID=''
done
