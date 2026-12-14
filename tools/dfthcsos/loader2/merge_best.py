"""把幾個 loader 資料夾逐個 loader 取 Toffoli 最少的，合成一份（連同 submission.npz）。

用法：
    uv run python tools/dfthcsos/loader2/merge_best.py --out out/loader2/best_public out/loader2/base_public out/loader2/tri_public
每個來源資料夾要有 angle_k_*.kmb、stats.json、submission.npz（同一張 word 表）。
"""
import argparse
import json
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("sources", type=Path, nargs="+")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    stats = [json.loads((s / "stats.json").read_text())["loaders"] for s in a.sources]
    total, pick = 0, {}
    for k in range(15):
        best = min(range(len(a.sources)), key=lambda i: stats[i][str(k)]["toffoli"])
        shutil.copy(a.sources[best] / f"angle_k_{k}.kmb", a.out / f"angle_k_{k}.kmb")
        pick[k] = (a.sources[best].name, stats[best][str(k)]["toffoli"])
        total += stats[best][str(k)]["toffoli"]
    shutil.copy(a.sources[0] / "submission.npz", a.out / "submission.npz")
    (a.out / "stats.json").write_text(json.dumps({"total": total, "pick": pick}, indent=1))
    print("total per pass", total, pick)


if __name__ == "__main__":
    main()
