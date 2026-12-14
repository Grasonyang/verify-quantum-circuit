"""逐閘重播一個 ANGLE_k 電路：追蹤每個 qubit 是位址的哪個布林函數。

用法（單獨執行會印出每個公開 loader 的快取數、乘積數）：
    uv run python tools/dfthcsos/loader2/replay.py [loader 資料夾]

函數存成 bool 陣列 (qubit, 位址)。正向：word 暫存器一開始裝 batch[k-1]。
"""
import sys
from pathlib import Path

import numpy as np
import kickmix as km

PUBLIC = Path(__file__).resolve().parents[3] / "out" / "dfthcsos-t8"
NSEL, J, BROT = 11, 5, 7
NW = J * BROT
WORDQ = list(range(NSEL, NSEL + NW))


def load_words(folder=PUBLIC):
    with np.load(Path(folder) / "submission.npz", allow_pickle=False) as d:
        return np.array(d["angle_words"], dtype=np.int64)


def batch_bits(words, k):
    """第 k 批的 35 個位元函數 (35, NA)；k < 0 是全 0。"""
    na = words.shape[0]
    out = np.zeros((NW, na), dtype=bool)
    if k < 0:
        return out
    pad = np.zeros((na, 80), dtype=np.int64)
    pad[:, :words.shape[1]] = words
    for j in range(J):
        for b in range(BROT):
            out[j * BROT + b] = (pad[:, k * J + j] >> b) & 1
    return out


def replay(path, words, k):
    """回傳 dict：q0（開始時的 qubit 函數）、events（CCX / HMR 的順序）、ok。

    events 的 CCX 項：("CCX", c1, c2, t, f1, f2)，f1、f2 是當下兩個控制 qubit 的函數。
    """
    c = km.Circuit.from_file(str(path), format="kmb")
    na = words.shape[0]
    nq = c.num_qubits
    q = np.zeros((nq, na), dtype=bool)
    a = np.arange(na)
    for i in range(NSEL):
        q[i] = (a >> i) & 1
    q[NSEL:NSEL + NW] = batch_bits(words, k - 1)
    q0 = q.copy()
    events = []
    for line in str(c).splitlines():
        o = line.split()
        if not o:
            continue
        g = o[0]
        if g == "X":
            q[int(o[1][1:])] ^= True
        elif g == "CX":
            q[int(o[2][1:])] ^= q[int(o[1][1:])]
        elif g == "CCX":
            c1, c2, t = int(o[1][1:]), int(o[2][1:]), int(o[3][1:])
            events.append(("CCX", c1, c2, t, q[c1].copy(), q[c2].copy()))
            q[t] ^= q[c1] & q[c2]
        elif g == "HMR":
            events.append(("HMR", int(o[1][1:])))
            q[int(o[1][1:])] = False
        elif g in ("CZ", "Z", "CCZ", "APPEND_TO_REGISTER", "REGISTER"):
            pass
        else:
            raise SystemExit("沒處理的閘 " + g)
    ok = np.array_equal(q[NSEL:NSEL + NW], batch_bits(words, k))
    return {"q0": q0, "events": events, "ok": ok, "nq": nq}


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else PUBLIC
    words = load_words(folder)
    tot = 0
    for k in range(15):
        r = replay(folder / f"angle_k_{k}.kmb", words, k)
        cc = [e for e in r["events"] if e[0] == "CCX"]
        nc = sum(1 for e in cc if e[3] not in WORDQ)
        tot += len(cc)
        print(f"k={k} ok={r['ok']} qubits={r['nq']} cache={nc} products={len(cc) - nc} total={len(cc)}")
    print("total", tot)
