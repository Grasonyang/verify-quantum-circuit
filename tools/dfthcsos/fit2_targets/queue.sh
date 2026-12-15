#!/usr/bin/env bash
# 依序執行佇列檔裡的指令（一行一個），一次只跑一個，確保同時只有一個 GPU 行程。
# 用法：setsid nohup tools/dfthcsos/fit2_targets/queue.sh out/fit2_targets/queue.txt &
#   之後把新指令附加到佇列檔即可；寫入一行 STOP 讓它結束。指令在本資料夾（fit2_targets）下執行。
#   已經跑過的行數記在 <佇列檔>.done，重啟後會接著跑。
set -u
Q=$(readlink -f "$1")
cd "$(dirname "$(readlink -f "$0")")"
touch "$Q" "$Q.done"
while true; do
  n=$(wc -l < "$Q.done")
  line=$(sed -n "$((n + 1))p" "$Q")
  if [ -z "$line" ]; then sleep 10; continue; fi
  if [ "$line" = "STOP" ]; then echo "$(date +%T) STOP" >> "$Q.log"; break; fi
  free_gb=$(free -g | awk 'NR==2{print $7}')
  if [ "$free_gb" -lt 12 ]; then echo "$(date +%T) 可用記憶體只有 ${free_gb} GB，等一下" >> "$Q.log"; sleep 60; continue; fi
  echo "$(date +%T) 開始：$line" >> "$Q.log"
  bash -c "$line"
  echo "$(date +%T) 結束（exit $?）：$line" >> "$Q.log"
  echo "$line" >> "$Q.done"
done
