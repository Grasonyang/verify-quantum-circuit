#!/usr/bin/env bash
# scripts/vqcc-loop.sh --order <WO-NNN> 的實測：全部在 mktemp -d 內，用假工單與假 claude，
# 不碰真實的工單目錄、鎖檔、狀態目錄，也不會啟動真的 claude。
#
# 用法：bash tests/test_vqcc_loop_order.sh
# 結束碼：全部 PASS 為 0；有任何 FAIL 為 1。
set -u

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
LOOP=$REPO/scripts/vqcc-loop.sh
ROOT=$(mktemp -d)
LOCK_PID=''
cleanup() {
  [ -n "$LOCK_PID" ] && kill "$LOCK_PID" 2>/dev/null
  rm -rf "$ROOT"
}
trap cleanup EXIT

PASS=0
FAIL=0
ok() { PASS=$((PASS + 1)); echo "PASS: $1"; }
bad() { FAIL=$((FAIL + 1)); echo "FAIL: $1"; }
check() { # <描述> <期望> <實際>
  if [ "$2" = "$3" ]; then ok "$1"; else bad "$1（期望 $2，實際 $3）"; fi
}

# 假 claude：把收到的 prompt 記進 $FAKE_LOG；FAKE_MODE=ok 時把 prompt 指到的工單改成 awaiting_review，
# FAKE_MODE=fail 時直接 exit 1。
cat >"$ROOT/fake-claude" <<'EOF'
#!/usr/bin/env bash
[ "$1" = -p ] || exit 90
printf '%s\n=====\n' "$2" >>"$FAKE_LOG"
if [ "${FAKE_MODE:-ok}" = fail ]; then exit 1; fi
rel=$(printf '%s' "$2" | grep -o 'orders/[^` ]*\.md' | head -1)
sed -i 's/^status: .*/status: awaiting_review/; s/^owner: .*/owner: gemini/' "$FAKE_ORDERS/${rel#orders/}"
exit 0
EOF
chmod +x "$ROOT/fake-claude"

CASE=0
OUT=''
RC=0
setup() { # 每個案例一個全新的目錄；之後用 mkorder 建工單
  CASE=$((CASE + 1))
  D=$ROOT/case$CASE
  mkdir -p "$D/orders" "$D/state" "$D/logs"
  export VQCC_ORDERS_DIR=$D/orders VQCC_LOOP_LOCK=$D/lock VQCC_LOOP_STATE=$D/state
  export VQCC_LOOP_LOG_DIR=$D/logs VQCC_CLAUDE_BIN=$ROOT/fake-claude
  export FAKE_LOG=$D/claude-calls.log FAKE_ORDERS=$D/orders FAKE_MODE=ok
  : >"$FAKE_LOG"
}
mkorder() { # <檔名> [status] [owner] [額外 frontmatter 行]
  cat >"$VQCC_ORDERS_DIR/$1" <<EOF
---
type: work-order
status: ${2:-queued}
owner: ${3:-claude}
${4:-}
---
# 工單 $1
EOF
}
loop() { OUT=$(bash "$LOOP" "$@" 2>&1); RC=$?; }
calls() { grep -c '^=====$' "$FAKE_LOG"; }

# 1. 格式不符 → 64
setup
mkorder WO-005-x.md
for bad_id in WO-5 wo-005 WO-0005 'WO-005 ' 'WO-005x'; do
  loop --once --order "$bad_id"
  check "1 --order '$bad_id' 格式不符 exit 64" 64 "$RC"
done
loop --once --order
check "1 --order 缺值 exit 64" 64 "$RC"
loop --order --once
check "1 --order 後面接旗標（缺值）exit 64" 64 "$RC"
check "1 格式錯誤時沒有呼叫 claude" 0 "$(calls)"

# 2. 同時有 WO-003 與 WO-005：--order WO-005 只執行 WO-005
setup
mkorder WO-003-aaa.md
mkorder WO-005-bbb.md
before=$(sha256sum "$VQCC_ORDERS_DIR/WO-003-aaa.md" | cut -d' ' -f1)
loop --once --order WO-005
check "2 --order WO-005 exit 0" 0 "$RC"
check "2 claude 只被呼叫 1 次" 1 "$(calls)"
grep -q 'orders/WO-005-bbb.md' "$FAKE_LOG" && ok "2 prompt 含 WO-005 路徑" || bad "2 prompt 含 WO-005 路徑"
grep -q 'WO-003' "$FAKE_LOG" && bad "2 prompt 不該含 WO-003" || ok "2 prompt 不含 WO-003"
check "2 WO-003 檔案內容不變" "$before" "$(sha256sum "$VQCC_ORDERS_DIR/WO-003-aaa.md" | cut -d' ' -f1)"
check "2 WO-005 被改成 awaiting_review" awaiting_review "$(awk -F': ' '$1=="status"{print $2; exit}' "$VQCC_ORDERS_DIR/WO-005-bbb.md")"
# 沒帶 --once 的 --order 也只跑一輪（若不隱含單輪，這裡會永遠 sleep 不退出，由 timeout 攔下）
setup
mkorder WO-005-bbb.md
OUT=$(timeout 20 bash "$LOOP" --order WO-005 2>&1)
RC=$?
check "2 --order 不帶 --once 也只跑一輪就退出 exit 0" 0 "$RC"

# 3. 不存在的工單 → 2，claude 沒被呼叫
setup
mkorder WO-003-aaa.md
loop --once --order WO-009
check "3 --order WO-009（不存在）exit 2" 2 "$RC"
check "3 claude 沒被呼叫" 0 "$(calls)"
case $OUT in *找不到指定的工單*WO-009*) ok "3 log 說明找不到工單" ;; *) bad "3 log 說明找不到工單：$OUT" ;; esac
# 工單目錄不存在也是 2
setup
rmdir "$VQCC_ORDERS_DIR"
loop --once --order WO-009
check "3 工單目錄不存在 exit 2" 2 "$RC"

# 4. 存在但不在待辦
setup
mkorder WO-004-x.md in_progress claude
loop --once --order WO-004
check "4 status: in_progress exit 2" 2 "$RC"
case $OUT in *不在待辦*) ok "4 log 說明不在待辦" ;; *) bad "4 log 說明不在待辦：$OUT" ;; esac
check "4 claude 沒被呼叫" 0 "$(calls)"
setup
mkorder WO-004-x.md queued gemini
loop --once --order WO-004
check "4 owner: gemini exit 2" 2 "$RC"
check "4 claude 沒被呼叫" 0 "$(calls)"
# 不帶 --order 時，同樣的目錄只是「沒有待辦」exit 0（既有行為）
loop --once
check "4 不帶 --order 同情境 exit 0" 0 "$RC"

# 5. 已達失敗上限 → 2（9：同時驗證 claude 失敗時 exit 1）
setup
mkorder WO-005-bbb.md
export FAKE_MODE=fail VQCC_LOOP_MAX_FAILS=2
loop --once --order WO-005
check "9 假 claude 失敗時 --order exit 1（第 1 次）" 1 "$RC"
loop --once --order WO-005
check "9 假 claude 失敗時 --order exit 1（第 2 次）" 1 "$RC"
loop --once --order WO-005
check "5 已達失敗上限 --order exit 2" 2 "$RC"
case $OUT in *失敗*) ok "5 log 說明已達失敗上限" ;; *) bad "5 log 說明已達失敗上限：$OUT" ;; esac
check "5 達上限後 claude 只被呼叫過 2 次" 2 "$(calls)"
unset VQCC_LOOP_MAX_FAILS
export FAKE_MODE=ok

# 6. 鎖被別人握住
setup
mkorder WO-005-bbb.md
flock "$VQCC_LOOP_LOCK" sleep 30 &
LOCK_PID=$!
sleep 0.5
loop --once --order WO-005
check "6 鎖被占用時 --order exit 75" 75 "$RC"
check "6 claude 沒被呼叫" 0 "$(calls)"
loop --once
check "6 同情境不帶 --order exit 0（既有行為）" 0 "$RC"
check "6 不帶 --order 搶不到鎖時 claude 也沒被呼叫" 0 "$(calls)"
kill "$LOCK_PID" 2>/dev/null
wait "$LOCK_PID" 2>/dev/null
LOCK_PID=''

# 7. frontmatter order_id 命中，檔名不含編號
setup
mkorder notes-misc.md queued claude 'order_id: WO-007'
mkorder WO-003-aaa.md
loop --once --order WO-007
check "7 order_id 命中 exit 0" 0 "$RC"
grep -q 'orders/notes-misc.md' "$FAKE_LOG" && ok "7 prompt 指到 notes-misc.md" || bad "7 prompt 指到 notes-misc.md"
grep -q 'WO-003' "$FAKE_LOG" && bad "7 prompt 不該含 WO-003" || ok "7 prompt 不含 WO-003"

# 8. dry-run
setup
mkorder WO-003-aaa.md
mkorder WO-005-bbb.md
loop --once --dry-run --order WO-005
check "8 --once --dry-run --order WO-005 exit 0" 0 "$RC"
case $OUT in *WO-005-bbb.md*) ok "8 輸出含 WO-005" ;; *) bad "8 輸出含 WO-005：$OUT" ;; esac
case $OUT in *WO-003*) bad "8 輸出不該含 WO-003" ;; *) ok "8 輸出不含 WO-003" ;; esac
check "8 dry-run 沒呼叫 claude" 0 "$(calls)"
check "8 dry-run 沒建立 log 目錄內容" 0 "$(find "$VQCC_LOOP_LOG_DIR" -type f | wc -l)"
loop --once --dry-run --order WO-009
check "8 dry-run 找不到目標單 exit 2" 2 "$RC"
loop --once --dry-run
check "8 不帶 --order 的 --once --dry-run exit 0" 0 "$RC"
case $OUT in *orders/WO-003-aaa.md*) ok "8 不帶 --order 仍撿路徑最早的 WO-003" ;; *) bad "8 不帶 --order 仍撿最早的：$OUT" ;; esac

echo "----"
echo "總數：$((PASS + FAIL))　PASS：$PASS　FAIL：$FAIL"
[ "$FAIL" -eq 0 ]
