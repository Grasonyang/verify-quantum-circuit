"""把一組編輯套到電路上、重解角度、寫出 .kmb，並用自己的模擬器先檢查。

編輯用一個 JSON 檔描述（欄位都可省略）：
  {"inserts": [[位置, [[op, a, b, c, cond], ...]], ...],   # 位置 = 原電路的指令編號，插在它前面（CX／X）
   "deleted": [指令編號, ...],                              # 刪掉的指令（成對刪 Toffoli 用）
   "drop": [rotation 編號, ...]}                            # 拿掉的 rotation（依電路順序，0 起算）
角度不用給：這裡會對全部 x 重解 LP。

用法：
  .venv/bin/python tools/invsqrt_cxfit/emit.py 基準.kmb 編輯.json out/invsqrt_cxfit/best/invsqrt.kmb [--seeds 4]
  之後：scripts/verify.sh invsqrt out/invsqrt_cxfit/best/invsqrt.kmb [--salt s]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ksim import OPC, UNIT, Circuit, Sim, cost, is_rotation_line, units_to_text  # noqa: E402
from margin import fit  # noqa: E402

NAMES = {v: k for k, v in OPC.items()}


def op_line(row):
    """[op, a, b, c, cond] → kmx 文字（只支援插入用的 X／CX）。"""
    name = NAMES[int(row[0])]
    if name == "X":
        text = f"X q{row[1]}"
    elif name == "CX":
        text = f"CX q{row[1]} q{row[2]}"
    else:
        raise ValueError(f"不支援插入 {name}")
    return text + (f" if b{row[4]}" if int(row[4]) >= 0 else "")


def apply_spec(cir, spec):
    """回傳套用 inserts／deleted 之後的新 Circuit（角度還沒改、rotation 還沒拿掉）。"""
    body = cir.body
    ins = {}
    for p, rows in spec.get("inserts", []):
        ins.setdefault(int(p), []).extend(op_line(r) for r in rows)
    dele = set(int(v) for v in spec.get("deleted", []))
    out = []
    for i, line in enumerate(body):
        out += ins.get(i, [])
        if i not in dele:
            out.append(line)
    out += ins.get(len(body), [])
    return Circuit(cir.decl, out)


def set_angles(cir, theta, drop=()):
    """把角度寫回 rotation 行；drop 裡的 rotation 整行拿掉。theta 的長度 = 留下來的 rotation 數。"""
    rot = cir.rot_lines()
    keep = [j for j in range(len(rot)) if j not in set(drop)]
    assert len(keep) == len(theta)
    body = list(cir.body)
    for j, th in zip(keep, theta):
        parts = body[rot[j]].split()
        body[rot[j]] = f"Z_POW {parts[1]} {units_to_text(int(th))}"
    gone = {rot[j] for j in drop}
    return Circuit(cir.decl, [l for i, l in enumerate(body) if i not in gone])


def build(base_path, spec, seeds=3, log=print):
    cir = apply_spec(Circuit.from_file(base_path), spec)
    sim = Sim(cir.xq)
    comp = cir.compile()
    res = sim.run(comp, seed=1)
    if res["nbad"]:
        raise SystemExit(f"編輯後有 {res['nbad']} 個 x 沒還原或 scratch 沒歸零")
    drop = list(spec.get("drop", []))
    keep = [j for j in range(res["nrot"]) if j not in drop]
    theta, m, _ = fit(sim, res["site"][keep], res["phase"], res["theta"][keep])
    if m <= 0:
        raise SystemExit(f"LP 後最小餘裕 {m * UNIT:.4e} 圈 ≤ 0，不能用")
    final = set_angles(cir, theta, drop)
    comp2 = final.compile()
    tofs, margins = [], []
    for seed in range(1, seeds + 1):
        r = sim.run(comp2, seed=seed)
        mm, wx = sim.margin(r)
        if r["nbad"] or mm <= 0:
            raise SystemExit(f"seed {seed}：壞 x {r['nbad']}，餘裕 {mm * UNIT:.4e}（x={wx + 1}）")
        tofs.append(r["toffoli"])
        margins.append(mm)
    c = cost(r["nq"], float(np.mean(tofs)), r["t"], r["nrot"], min(margins))
    log(f"自己的模擬器（{seeds} 個 seed 都過）：{r['nq']} qubit，Toffoli {np.mean(tofs):.4f}，rotation {r['nrot']}，"
        f"最小餘裕 {min(margins) * UNIT:.4e} 圈，預估成本 {c:.3f}")
    return final, c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("spec")
    ap.add_argument("out")
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text())
    final, _ = build(args.base, spec, args.seeds)
    final.write(args.out)
    print(f"寫出 {args.out}")


if __name__ == "__main__":
    main()
