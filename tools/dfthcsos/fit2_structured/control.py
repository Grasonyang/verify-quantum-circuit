"""校正階梯第 1 步：用自己的 error_2 程式評估公開分解，和官方 dfthc_math 比對。

另外印出幾個「目標本身」的數字（和任何分解無關）：
  精確的 T 代進去時的 pos、neg、E_gap（看 E_gap 的門檻是鬆是緊），
  公開分解的權重統計（只當對照，不拿來當起點）。

用法：.venv/bin/python tools/dfthcsos/fit2_structured/control.py
"""

import json

import numpy as np
import torch

import core


def exact_target_numbers(tg):
    """分解完全精確、H2_I = 0 時：sum_rc s_rc X_rc = T 對 I 的縮並，sum s^2 = I T I。"""
    Ts = tg["Ts"]
    iu = np.triu_indices(core.N)
    eye = np.where(iu[0] == iu[1], 1.0, 0.0)  # sym(I)
    TI = Ts @ eye
    t2 = float(eye @ TI)
    wgt = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    M = np.zeros((core.N, core.N))
    M[iu] = TI / wgt
    M = M + M.T - np.diag(np.diag(M))
    lam = np.linalg.eigvalsh(tg["H0"] + M)
    pos, neg = float(lam[lam > 0].sum()), float(-lam[lam < 0].sum())
    E_gap = tg["const"] + 2 * neg + 0.5 * t2
    return {"t2": t2, "pos": pos, "neg": neg, "E_gap": E_gap,
            "lambda_eff_if_mixed0": float(np.sqrt(E_gap * (2 * pos - tg["const"])))}


def main():
    core.setup_gpu()
    tg = core.load_target()
    U, w, H2_I, V1, words, tree = core.load_public()
    mine = core.metrics(tg, U, w, H2_I)
    off = core.official(tg, U, w, H2_I, V1)
    sym = core.Sym()
    Ts = torch.tensor(tg["Ts"], device="cuda")
    gpu64 = float(core.error2sq_torch(Ts, sym, torch.tensor(U, device="cuda"), torch.tensor(w, device="cuda"),
                                      tg["offsym"])) ** 0.5
    out = {
        "public_shape": list(w.shape),
        "error_2_mine_numpy": mine["e2"], "error_2_mine_gpu_fp64": gpu64, "error_2_official": off["error_2"],
        "abs_diff": abs(mine["e2"] - off["error_2"]),
        "E_gap_mine": mine["E_gap"], "E_gap_official": off["E_gap"],
        "Lambda_mine": mine["Lambda"], "Lambda_official": off["Lambda"],
        "lambda_eff_mine": mine["lambda_eff"], "lambda_eff_official": off["lambda_eff"],
        "error_1_official_public_onebody": off["error_1"],
        "offsym": tg["offsym"], "norm_T": float(np.sqrt(tg["TT"])),
        "public_w_zero_frac": float(np.mean(w == 0)), "public_w_neg": int(np.sum(w < 0)),
        "exact_target": exact_target_numbers(tg),
    }
    print(json.dumps(out, indent=1))
    (core.OUT / "control.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
