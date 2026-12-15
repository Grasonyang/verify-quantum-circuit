"""探索用（一次性）：T 在軌域對座標裡的權重分佈（多少對 (p,q) 重要、作用範圍多遠）。"""
import numpy as np
import core
np.set_printoptions(linewidth=250, precision=3, suppress=True)
tg = core.load_target(); Ts = tg["Ts"]; N = 76
i0, i1 = core.IU
isd = i0 == i1
od = np.where(~isd)[0]; dg = np.where(isd)[0]
Tdd = Ts[np.ix_(dg, dg)]; Tdo = Ts[np.ix_(dg, od)]; Too = Ts[np.ix_(od, od)]
print("V: min", Tdd.min(), "max", Tdd.max(), "diag mean", np.diag(Tdd).mean(), "offdiag mean", (Tdd.sum() - np.trace(Tdd)) / (76 * 75), "sum", Tdd.sum(), "trace", np.trace(Tdd))
ev = np.linalg.eigvalsh(Tdd)[::-1]; print("V eig", ev[:12], ev[-5:])
print("tr Too", np.trace(Too), " ||Too|| ", np.linalg.norm(Too), " diag-only norm of Too", np.linalg.norm(np.diag(Too)))
rn = np.sqrt((Too ** 2).sum(1) + 2 * (Tdo ** 2).sum(0))  # 每個非對角對的總權重
order = np.argsort(-rn)
cum = np.sqrt(np.cumsum((rn[order] ** 2)[::-1])[::-1])
for k in (50, 100, 200, 300, 400, 500, 700, 1000, 1500, 2000):
    print(f"  top {k} off-diag pairs kept → remaining row-weight norm {cum[k]:.4f}")
# 交換積分親和度 → 原子
K = np.zeros((N, N)); K[i0[od], i1[od]] = np.diag(Too) / 2; K = K + K.T
print("exchange (pq|pq) row: orbital 0:", np.round(K[0], 3)[:20])
big = K > 0.02
print("n partners with (pq|pq)>0.02 per orbital:", big.sum(1))
# 連通分量（門檻 0.05）
import scipy.sparse.csgraph as cg
for thr in (0.2, 0.1, 0.05, 0.03, 0.02):
    n, lab = cg.connected_components(K > thr)
    print("thr", thr, "components", n, "sizes", np.sort(np.bincount(lab))[::-1][:25])
# Tdo：對 (pq) 與對角 rr 的耦合是否長程
w_do = (Tdo ** 2).sum(0)
print("||Tdo||", np.linalg.norm(Tdo), " for strongest pair: sorted |T[rr,pq]| top 12:", -np.sort(-np.abs(Tdo[:, np.argmax(w_do)]))[:12])
k = np.argmax(w_do); p, q = i0[od][k], i1[od][k]
print(" strongest pair", p, q, "its coupling to diagonals argsort:", np.argsort(-np.abs(Tdo[:, k]))[:12])
# Too 的區塊性：同一對 (pq) 與其他對 (rs) 的耦合中，有多少落在「共用軌域」的對上
share = (i0[od][:, None] == i0[od][None, :]) | (i0[od][:, None] == i1[od][None, :]) | (i1[od][:, None] == i0[od][None, :]) | (i1[od][:, None] == i1[od][None, :])
print("Too weight: on diagonal", np.sum(np.diag(Too) ** 2), "on pairs sharing an orbital", np.sum((Too ** 2)[share]) - np.sum(np.diag(Too) ** 2), "disjoint pairs", np.sum((Too ** 2)[~share]))
np.save(core.OUT / "K_exchange.npy", K)
