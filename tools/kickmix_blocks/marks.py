"""照 @enter/@exit 標記（builder.mark）把電路的 Toffoli 分段統計。

逐行讀 .kmx 文字，不把整個電路放進記憶體。
Toffoli 類 = CCX、CCZ、CSWAP；「條件」= 行尾有 `if bN` 或在 PUSH_CONDITION 區塊內
（這類閘只在條件成立的 shot 才算，所以每 shot 平均會比靜態少）。
"""
from __future__ import annotations

import collections
import json
import sys

TOF = ('CCX', 'CCZ', 'CSWAP')


def count(lines, depth=2):
    stack: list[str] = []
    cond_depth = 0
    tot = collections.Counter()   # 路徑 -> 靜態 Toffoli
    cond = collections.Counter()  # 路徑 -> 其中有條件的
    hmr = collections.Counter()
    leaf = collections.Counter()  # 最內層標記（多半是函式庫積木自己的標籤）-> Toffoli
    for line in lines:
        line = line.strip()
        if not line:
            continue
        op = line.split(' ', 1)[0]
        if op == 'INFO_TAG':
            tag = line.split('"')[1]
            if tag.startswith('@enter:'):
                stack.append(tag[7:])
            elif tag.startswith('@exit:'):
                stack.pop()
            continue
        if op == 'PUSH_CONDITION':
            cond_depth += 1
            continue
        if op == 'POP_CONDITION':
            cond_depth -= 1
            continue
        key = '/'.join(stack[:depth]) or '(無標記)'
        if op in TOF:
            tot[key] += 1
            leaf[stack[-1] if stack else '(無標記)'] += 1
            if cond_depth or ' if ' in line:
                cond[key] += 1
        elif op == 'HMR':
            hmr[key] += 1
    paths = {k: dict(toffoli=tot[k], conditional=cond[k], hmr=hmr[k])
             for k in sorted(set(tot) | set(hmr), key=lambda k: -tot[k])}
    return dict(paths=paths, leaf=dict(leaf.most_common()))


if __name__ == '__main__':
    path, depth = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2
    with open(path) as f:
        print(json.dumps(count(f, depth), ensure_ascii=False, indent=1))
