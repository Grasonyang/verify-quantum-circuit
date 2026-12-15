"""探索用（一次性）：公開解、公開解連續收斂版、DF 起點訓練結果三者的結構比較。"""
import sys
import numpy as np
import core
import qat, model

np.set_printoptions(linewidth=220, precision=2, suppress=True)
tg = core.load_target(); pub = core.load_public()
lam, Q = tg["lam"], tg["Q"]
isdiag = core.IU[0] == core.IU[1]

def stats(name, U, w):
    R, B, C = w.shape
    sign = np.sign(w.sum(1)); sign[sign == 0] = 1
    w = w * sign[:, None, :]
    print(f"== {name}: e2 {core.error2(tg, U, w):.5f}  neg-w mass {(-w[w<0]).sum():.3f} of {np.abs(w).sum():.1f}")
    pr = 1 / (U ** 4).sum(1)
    print("  PR quantiles", np.quantile(pr, [.1, .25, .5, .75, .9]))
    occ = (U.reshape(R, B, -1) ** 2).sum(1)
    print("  orbitals with occ<0.1 per group", (occ < 0.1).sum(1), " occ>3:", (occ > 3).sum(1))
    cover = ((occ > 0.5).astype(float).T @ (occ > 0.5).astype(float))
    print("  pair coverage by groups (occ>0.5): min", cover.min(), "mean", cover.mean(), "diag mean", np.diag(cover).mean())
    X = core.columns(U, w)
    xn2 = (X ** 2).sum(1); tr = w.sum(1).ravel()
    print("  eff rank tr^2/n^2 quantiles", np.quantile(tr ** 2 / xn2, [.1, .5, .9]), "sum tr^2", (tr ** 2).sum(), "diag frac of leaves", ((X[:, isdiag] ** 2).sum(1) / xn2).mean())
    wa = np.abs(w)
    print("  support per column >1e-3:", np.quantile((wa > 1e-3).sum(1), [.1, .5, .9]), " w==0 frac", (wa < 1e-9).mean())
    Y = X @ Q[:, :700]
    cap = np.stack([(Y[r * C:(r + 1) * C] ** 2).sum(0) for r in range(R)]) / lam[:700]
    tot = cap.sum(0)
    print("  captured: ", [round(float(tot[a:b].mean()), 3) for a, b in ((0, 100), (100, 200), (200, 300), (300, 350), (350, 405), (405, 500), (500, 700))])
    # 殘差的頻譜分佈
    Rm = tg["Ts"] - X.T @ X
    rq = Q.T @ Rm @ Q
    d2 = np.diag(rq) ** 2
    blocks = [(0, 100), (100, 300), (300, 405), (405, 700), (700, 2926)]
    print("  residual^2 by eigen-block (row-block x col-block, x1e-4):")
    M = np.array([[np.sum(rq[a:b, c:d] ** 2) for c, d in blocks] for a, b in blocks]) * 1e4
    print(M)
    return occ

occ = stats("public (7-bit)", pub["U"], pub["W_native"])
print((occ > 0.5).astype(int))
tree = pub["tree"]
for name, path in (("public->continuous", "out/gpu44/r9b127c45pub.npz"), ("DF start trained", "out/gpu44/r9b127c45.npz")):
    with np.load(path) as d:
        U, w = qat.decode(d["theta"], tree, 7), d["w"]
    stats(name, U, w)
