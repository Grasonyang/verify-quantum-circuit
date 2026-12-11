"""把現形狀 (9,127,45) 的連續解「搬」成新形狀的起點，取代 DF 起點。

為什麼：GPU 長時間訓練（gpu_train.py）顯示，同樣是現形狀，
從 DF 起點訓練 3 萬步只到 error_2 0.033，從公開解出發 2,000 步就到 0.0139。
起點比形狀重要得多，所以新形狀也從公開解「切」出來，而不是從頭來。

記號：第 r 個區塊有 B 個向量 u_rb 與 C 欄權重 w_rbc；每一欄 x_rc = sum_b w_rbc u_rb u_rb^T 只能用自己區塊的向量。

兩種切法：
  split2：(9,127,45) → (18,63,23)。每個舊區塊拆成兩個新區塊，各 63 個向量（127 個丟 1 個）、
          23 欄（45 欄 + 1 個零欄）。向量和欄一起分成兩群：每欄跟著「它權重大的向量」走，
          向量跟著「用它最多的欄」走，交替幾輪（像 2-means）。一欄在另一群向量上的權重會遺失。
  peel：  (9,127,45) → (12,95,34)。每個舊區塊留下最重要的 95 個向量與 34 欄當主區塊；
          剩下的 32 個向量與 11 欄，每 3 個舊區塊合成一個新區塊（96 個向量丟 1 個、33 欄 + 1 個零欄）。

用法：
    .venv/bin/python tools/dfthcsos/transfer.py split2 --start pub.npz --out s18.npz
    .venv/bin/python tools/dfthcsos/transfer.py peel --start pub.npz --out s12.npz
    .venv/bin/python tools/dfthcsos/gpu_train.py --R 18 --B 63 --C 23 --start s18.npz --out c18.npz
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import feasibility  # noqa: E402
import qat  # noqa: E402

log = feasibility.log


def split2(U, w, iters=20):
    """每個舊區塊 (B, C) 拆成兩個 (B//2, C//2 + 1)。回傳 (U', w')，區塊順序 [r0a, r0b, r1a, ...]。"""
    R, B, C = w.shape
    Bn, Cn = B // 2, (C + 1) // 2  # (127, 45) → (63, 23)
    U_out, w_out = [], []
    for r in range(R):
        W = w[r] ** 2  # 用權重平方當「這欄用這個向量多少」
        # 起點：依向量在前兩個主成分上的位置分群
        side = np.argsort(np.argsort(W @ np.random.default_rng(r).normal(size=C))) >= B // 2
        for _ in range(iters):
            col_side = (W[side].sum(axis=0) > W[~side].sum(axis=0))  # 每欄跟著權重大的那群
            score = W[:, col_side].sum(axis=1) - W[:, ~col_side].sum(axis=1)
            side = np.argsort(np.argsort(score)) >= B - Bn  # 前 Bn 名到 True 那群
        for flag in (True, False):
            vecs = np.flatnonzero(side == flag)
            cols = np.flatnonzero(col_side == flag)
            # 數量對齊：向量取權重最大的 Bn 個，欄取最重要的 Cn 個，不足補零欄
            vecs = vecs[np.argsort(-W[np.ix_(vecs, cols)].sum(axis=1))][:Bn] if len(vecs) >= Bn else \
                np.concatenate([vecs, np.flatnonzero(side != flag)[:Bn - len(vecs)]])
            cols = cols[np.argsort(-W[np.ix_(vecs, cols)].sum(axis=0))][:Cn]
            wn = np.zeros((Bn, Cn))
            wn[:, :len(cols)] = w[r][np.ix_(vecs, cols)]
            U_out.append(U[r * B + vecs])
            w_out.append(wn)
    return np.concatenate(U_out), np.stack(w_out)


def peel(U, w, B_main=95, C_main=34, group=3):
    """每個舊區塊留 B_main 個向量、C_main 欄；剩下的每 group 個舊區塊合成一個新區塊。"""
    R, B, C = w.shape
    U_main, w_main, rest = [], [], []
    for r in range(R):
        W = w[r] ** 2
        cols = np.argsort(-W.sum(axis=0))[:C_main]
        vecs = np.argsort(-W[:, cols].sum(axis=1))[:B_main]
        U_main.append(U[r * B + vecs])
        w_main.append(w[r][np.ix_(vecs, cols)])
        rest_v = np.setdiff1d(np.arange(B), vecs)
        rest_c = np.setdiff1d(np.arange(C), cols)
        rest.append((r, rest_v, rest_c))
    U_extra, w_extra = [], []
    for g in range(0, R, group):
        vs, blocks = [], []
        for r, rv, rc in rest[g:g + group]:
            vs.append(U[r * B + rv])
            blocks.append(w[r][np.ix_(rv, rc)])
        nv = sum(len(v) for v in vs)
        wn = np.zeros((nv, C_main))
        i = j = 0
        for blk in blocks:  # 區塊對角放進去：每欄只用自己原本區塊的向量
            wn[i:i + blk.shape[0], j:j + blk.shape[1]] = blk
            i, j = i + blk.shape[0], j + blk.shape[1]
        keep = np.argsort(-(wn ** 2).sum(axis=1))[:B_main]  # 向量太多就丟最不重要的
        U_extra.append(np.concatenate(vs)[np.sort(keep)])
        w_extra.append(wn[np.sort(keep)])
    return np.concatenate(U_main + U_extra), np.stack(w_main + w_extra)


def peel_split(U, w, B_new=79, group=3):
    """(9,127,45) → (12,79,45)：每一欄拆成「主向量上的部分」與「剩下向量上的部分」。

    每個舊區塊留 B_new 個最重要的向量當主區塊（45 欄全留，只是少了一些向量）；
    剩下 48 個向量與「每欄在它們上面的那一部分」，每 group 個舊區塊合成一個新區塊：
    向量取最重要的 B_new 個，欄取最重要的 C 個（3 × 45 = 135 欄挑 45 欄）。
    目的：A = 76 + 12 × 79 = 1,024 個位址，selection 從 11 位元降成 10 位元（council 的 Gemini 方向 2）。
    """
    R, B, C = w.shape
    U_main, w_main, rest = [], [], []
    for r in range(R):
        W = w[r] ** 2
        vecs = np.sort(np.argsort(-W.sum(axis=1))[:B_new])
        U_main.append(U[r * B + vecs])
        w_main.append(w[r][vecs])
        rv = np.setdiff1d(np.arange(B), vecs)
        rest.append((U[r * B + rv], w[r][rv]))
    U_extra, w_extra = [], []
    for g in range(0, R, group):
        Us = np.concatenate([u for u, _ in rest[g:g + group]])
        nb = [x.shape[0] for _, x in rest[g:g + group]]
        wn = np.zeros((sum(nb), C * len(nb)))
        i = 0
        for k, (_, x) in enumerate(rest[g:g + group]):
            wn[i:i + x.shape[0], k * C:(k + 1) * C] = x
            i += x.shape[0]
        vecs = np.sort(np.argsort(-(wn ** 2).sum(axis=1))[:B_new])
        cols = np.sort(np.argsort(-(wn[vecs] ** 2).sum(axis=0))[:C])
        U_extra.append(Us[vecs])
        w_extra.append(wn[np.ix_(vecs, cols)])
    return np.concatenate(U_main + U_extra), np.stack(w_main + w_extra)


def main():
    parser = argparse.ArgumentParser(description="把 (9,127,45) 的連續解切成新形狀的起點")
    parser.add_argument("mode", choices=["split2", "peel", "peel_split"])
    parser.add_argument("--start", type=Path, required=True, help="(9,127,45) 的 npz（theta、w）")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tree = feasibility.load_base()[1]
    with np.load(args.start) as d:
        theta, w = d["theta"], d["w"]
    U = qat.decode(theta, tree, 7)
    Un, wn = {"split2": split2, "peel": peel, "peel_split": peel_split}[args.mode](U, w)
    R, B, C = wn.shape
    kept = sum(float(np.sum(x ** 2)) for x in wn) / float(np.sum(w ** 2))
    log(f"{args.mode}：(9,127,45) → ({R},{B},{C})，保留權重平方和的 {kept:.1%}")
    np.savez(args.out, theta=qat.encode(Un, tree, 7), w=wn, h=np.zeros((R, C)))


if __name__ == "__main__":
    main()
