"""校準第一步：用自己的 error_2 算公開解，和官方 dfthc_math 比對；順便印 T 的頻譜下限。

用法：.venv/bin/python tools/dfthcsos/fit2_targets/calib.py
"""

import json

import numpy as np

import core

tg = core.load_target()
pub = core.load_public()
ref = tg["ref"]
lam = tg["lam"]
pos = lam[lam > 0]
tail = np.sqrt(np.cumsum((pos**2)[::-1])[::-1].tolist() + [0.0]) if False else None
neg2 = float(np.sum(lam[lam < 0] ** 2))
floor = {r: float(np.sqrt(np.sum(pos[r:] ** 2) + neg2 + tg["offsym"])) for r in (320, 360, 405, 450, 500)}
mine = core.error2(tg, pub["U"], pub["w"])
off = core.official(ref, pub["U"], pub["w"], pub["h"], V=pub["V"])
out = {
    "T_norm": float(np.sqrt(tg["TT"])), "offsym": tg["offsym"], "n_pos": int(len(pos)),
    "neg_norm": float(np.sqrt(neg2)), "floor_by_rank": floor,
    "public_error2_mine": mine, "public_error2_official": float(off["error_2"]),
    "public_official": {k: float(off[k]) for k in ("error_1", "error_2", "E_gap", "Lambda", "lambda_eff")},
}
print(json.dumps(out, indent=1))
(core.OUT / "calib.json").write_text(json.dumps(out, indent=1))
