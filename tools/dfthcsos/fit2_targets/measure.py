"""量一個分解和 T 的特徵結構的關係（純量測）：每組抓到每個特徵方向多少、各組的軌域分工。

用法：.venv/bin/python tools/dfthcsos/fit2_targets/measure.py public
      .venv/bin/python tools/dfthcsos/fit2_targets/measure.py out/fit2_targets/r9b127c45/ckpt.npz
輸出 JSON（印出並存到 out/fit2_targets/measure_<名稱>.json）。CPU，< 1 GB。

欄位：
  captured[band]：模型在特徵方向 k 上的 q_k^T (X^T X) q_k / lam_k，依 k 的區段平均（1 = 完全抓到）。
  groups_per_direction[band]：供給特徵方向 k 的「有效組數」（各組份額的 perplexity；1 = 一組獨佔，R = 平均分）。
  procrustes_rel：min_O ||X - O L|| / ||X||，L = 封閉解的前 K 片葉子（模型葉子離「最佳葉子的旋轉」多遠）。
  ignored_orbitals / resolved_orbitals：每組佔用量 sum_b u_bp^2 < 0.1 與 > 3 的軌域數（空間分工的指標）。
"""

import json
import sys
from pathlib import Path

import numpy as np

import core

BANDS = ((0, 50), (50, 150), (150, 300), (300, 350), (350, 405), (405, 600))


def measure(tg, U, w):
    R, B, C = w.shape
    K = R * C
    lam, Q = tg["lam"], tg["Q"]
    sign = np.sign(w.sum(1)); sign[sign == 0] = 1
    w = w * sign[:, None, :]
    X = core.columns(U, w)
    Y = X @ Q[:, :600]
    cap = np.stack([(Y[r * C:(r + 1) * C] ** 2).sum(0) for r in range(R)]) / lam[:600]
    tot = cap.sum(0)
    p = cap / tot
    perp = np.exp(-(p * np.log(p + 1e-300)).sum(0))
    L = (Q[:, :K] * np.sqrt(lam[:K])).T
    Uo, _, Vt = np.linalg.svd(X @ L.T)
    O = Uo @ Vt
    occ = (U.reshape(R, B, -1) ** 2).sum(1)
    xn2 = (X ** 2).sum(1)
    tr = w.sum(1).ravel()
    isd = core.IU[0] == core.IU[1]
    cover = (occ > 0.5).astype(float).T @ (occ > 0.5).astype(float)
    band = lambda v: {f"{a}-{b}": round(float(v[a:b].mean()), 4) for a, b in BANDS}  # noqa: E731
    return {
        "shape": [R, B, C], "error_2": core.error2(tg, U, w),
        "captured": band(tot), "groups_per_direction": band(perp), "max_group_share": band(p.max(0)),
        "procrustes_rel": float(np.linalg.norm(X - O @ L) / np.linalg.norm(X)),
        "group_norm2": np.round((xn2.reshape(R, C)).sum(1), 3).tolist(),
        "ignored_orbitals": (occ < 0.1).sum(1).tolist(), "resolved_orbitals": (occ > 3).sum(1).tolist(),
        "orbital_pair_cover_min": float(cover.min()), "orbital_pair_cover_mean": float(cover.mean()),
        "vector_PR_quantiles": np.round(np.quantile(1 / (U ** 4).sum(1), [.1, .5, .9]), 2).tolist(),
        "leaf_eff_rank_quantiles": np.round(np.quantile(tr ** 2 / np.maximum(xn2, 1e-30), [.1, .5, .9]), 2).tolist(),
        "leaf_diag_fraction": float(((X[:, isd] ** 2).sum(1) / np.maximum(xn2, 1e-30)).mean()),
        "sum_trace2": float((tr ** 2).sum()), "neg_w_mass": float(-w[w < 0].sum()),
        "w_support_per_leaf_median": float(np.median((np.abs(w) > 1e-3).sum(1))),
    }


def main():
    tg = core.load_target()
    arg = sys.argv[1]
    if arg == "public":
        pub = core.load_public()
        U, w, name = pub["U"], pub["W_native"], "public"
    else:
        with np.load(arg) as d:
            w = d["W"]; U = d["U"].reshape(-1, core.N)
        name = Path(arg).parent.name
    res = measure(tg, U, w)
    print(json.dumps(res, indent=1))
    (core.OUT / f"measure_{name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
