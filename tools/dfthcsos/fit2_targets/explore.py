"""探索用（一次性）：公開解的結構長什麼樣，決定演算法之前先看。"""
import numpy as np
import core

np.set_printoptions(linewidth=200, precision=3, suppress=True)
tg = core.load_target(); pub = core.load_public()
lam, Q, Ts = tg["lam"], tg["Q"], tg["Ts"]
R, B, C = pub["w"].shape
U, w = pub["U"], pub["W_native"]
print("public native e2", core.error2(tg, U, w), "neg w count", (w < 0).sum(), "min", w.min(), "zeros", (w == 0).mean())
print("lam top", lam[:12], "lam[100,200,300,404,500]", lam[[100, 200, 300, 404, 500]])
isdiag = core.IU[0] == core.IU[1]
dfrac = (Q[isdiag] ** 2).sum(0)
print("diag fraction of eigen-leaf k: ", dfrac[:20], "mean 0-50", dfrac[:50].mean(), "50-200", dfrac[50:200].mean(), "200-405", dfrac[200:405].mean())
print("T weight on diag-diag block:", np.linalg.norm(Ts[np.ix_(isdiag, isdiag)]), "offdiag-offdiag", np.linalg.norm(Ts[np.ix_(~isdiag, ~isdiag)]), "cross", np.linalg.norm(Ts[np.ix_(isdiag, ~isdiag)]))
# 向量
pr = 1 / (U ** 4).sum(1)
print("PR quantiles", np.quantile(pr, [0, .1, .25, .5, .75, .9, 1]))
occ = (U.reshape(R, B, -1) ** 2).sum(1)
print("group orbital occupancy (rows = group), min/max per group:", occ.min(1), occ.max(1))
print("occ corr between groups 0,1:", np.corrcoef(occ[0], occ[1])[0, 1])
amax = np.abs(U).argmax(1).reshape(R, B)
for r in range(R):
    cnt = np.bincount(amax[r], minlength=76)
    print("group", r, "dominant-orbital histogram: n orbitals covered", (cnt > 0).sum(), "max count", cnt.max(), "pr mean", pr.reshape(R, B)[r].mean())
# 跨組重複的向量
G = np.abs(U @ U.T)
for r in range(R):
    blk = G[r * B:(r + 1) * B]
    other = np.delete(blk, np.s_[r * B:(r + 1) * B], axis=1)
    inner = blk[:, r * B:(r + 1) * B] - np.eye(B)
    print("group", r, "max |overlap| with other groups: median", np.median(other.max(1)), "frac>0.99", (other.max(1) > 0.99).mean(), "within-group median max", np.median(inner.max(1)))
# w 結構
wa = np.abs(w)
print("w: frac |w|<1e-6", (wa < 1e-6).mean(), "frac<1e-3", (wa < 1e-3).mean(), "col sums (trace) quantiles", np.quantile(w.sum(1), [0, .25, .5, .75, 1]))
print("per-column support size (>1e-3) quantiles", np.quantile((wa > 1e-3).sum(1), [0, .25, .5, .75, 1]))
print("per-vector #cols used quantiles", np.quantile((wa > 1e-3).sum(2), [0, .25, .5, .75, 1]))
X = core.columns(U, w)
xn = np.linalg.norm(X, axis=1).reshape(R, C)
print("leaf norms per group (sorted desc, first 8):"); print(-np.sort(-xn, 1)[:, :8])
print("group sum of leaf norm^2:", (xn ** 2).sum(1), "total", (xn ** 2).sum(), "sum top405 lam", lam[:405].sum(), "tr T", lam.sum())
tr = w.sum(1)
print("sum tr^2", (tr ** 2).sum(), " effective rank (tr^2/norm^2) quantiles", np.quantile((tr ** 2 / xn ** 2), [0, .25, .5, .75, 1]))
# 每組抓到每個特徵方向多少
Y = X @ Q[:, :600]  # (405, 600) 模型葉子在特徵座標
cap = np.stack([(Y[r * C:(r + 1) * C] ** 2).sum(0) for r in range(R)]) / lam[:600]  # 每組供給 lam_k 的比例
print("fraction of lam_k supplied by each group (rows=k 0..11, cols=groups):"); print(cap[:, :12].T)
print("sum over groups for k=0..11", cap[:, :12].sum(0))
p = cap[:, :405] / cap[:, :405].sum(0)
ent = np.exp(-(p * np.log(p + 1e-300)).sum(0))
print("effective #groups supplying eigen-direction k (perplexity): k<10", ent[:10], "mean 10-50", ent[10:50].mean(), "50-150", ent[50:150].mean(), "150-300", ent[150:300].mean(), "300-405", ent[300:405].mean())
print("max group share: mean k<50", p[:, :50].max(0).mean(), "50-150", p[:, 50:150].max(0).mean(), "150-300", p[:, 150:300].max(0).mean(), "300-405", p[:, 300:405].max(0).mean())
tot = cap[:, :405].sum(0)
print("total captured ratio: k<50", tot[:50].mean(), "50-150", tot[50:150].mean(), "150-300", tot[150:300].mean(), "300-405", tot[300:405].mean(), "405-600", cap[:, 405:].sum(0).mean())
# 最佳旋轉：X ≈ O L ?
L = (Q[:, :405] * np.sqrt(lam[:405])).T
Uo, s, Vt = np.linalg.svd(X @ L.T)
O = Uo @ Vt
print("Procrustes: ||X - O L||_F", np.linalg.norm(X - O @ L), "||X||", np.linalg.norm(X), "||L||", np.linalg.norm(L))
print("O block structure: for each group, sum of O^2 over eigen index ranges [0:45),[45:90)...:")
O2 = (O ** 2).reshape(R, C, 405).sum(1)
print(O2.reshape(R, 9, 45).sum(2))
np.save(core.OUT / "pub_O.npy", O)
