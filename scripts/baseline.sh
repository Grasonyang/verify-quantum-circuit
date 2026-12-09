#!/bin/sh
# 基準：官方驗證程式跑官方範例提交，結果寫到 results/baseline/。
# 用法：scripts/baseline.sh [invsqrt|dqi|dfthcsos ...]   （預設三題都跑）
# 記憶體規則與每題的參數都在 scripts/verify.sh。
ROOT=$(cd "$(dirname "$0")/.." && pwd)
export VERIFY_OUT="$ROOT/results/baseline"
for task in ${*:-invsqrt dqi dfthcsos}; do
  "$ROOT/scripts/verify.sh" "$task"
done
