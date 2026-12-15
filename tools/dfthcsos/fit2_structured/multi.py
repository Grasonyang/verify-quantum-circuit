"""同一個程序裡同時跑好幾個形狀的 LM（每個一條執行緒）。

GB10 的規則是「同時只能有一個自己的 GPU 程序」，所以多個形狀放在同一個程序裡分時使用 GPU
（每個 Fitter 佔不到 0.5 GiB，整個程序有 3.5 GiB 的上限）。
每個工作：起點（atom / df / 接續的 npz）→ LM → 定期存檔；時間到後依序做門檻收尾（gates.refit）並用官方函式複核。

用法：
    .venv/bin/python tools/dfthcsos/fit2_structured/multi.py --seconds 3600 --tag run1 \
        9,127,45 9,127,40 8,127,45:n_global=0
    形狀後面可以加 :start=<npz>（接續）、:init=df、:seed=1、:n_global=0（atom 起點不放全域組）。
輸出：out/fit2_structured/<tag>_<R>_<B>_<C>.npz / .log / .jsonl，最後 <tag>_summary.json。
"""

import argparse
import json
import threading
import time

import numpy as np

import core
import gates
import init
from lm import Fitter


def parse(spec):
    parts = spec.split(":")
    R, B, C = (int(x) for x in parts[0].split(","))
    opt = dict(p.split("=", 1) for p in parts[1:])
    return R, B, C, opt


class Deadline(Exception):
    pass


def lbfgs_worker(tg, spec, tag, seconds, results):
    """對照組：原封不動呼叫 gpu_train.run_scipy（scipy L-BFGS-B + GPU fp32 的函數與梯度），只是放進執行緒。"""
    from pathlib import Path
    from types import SimpleNamespace

    import feasibility
    import gpu
    import gpu_train
    import torch

    R, B, C, opt = parse(spec)
    name = f"{tag}_{R}_{B}_{C}_lbfgs" + (f"_{opt['label']}" if "label" in opt else "")
    logf = (core.OUT / f"{name}.log").open("a")
    t_end = time.time() + seconds

    def log(text):
        logf.write(f"[{time.strftime('%H:%M:%S')}] {text}\n")
        logf.flush()
        if time.time() > t_end:
            raise Deadline

    gpu_train.log = log
    args = SimpleNamespace(R=R, B=B, C=C, start=Path(opt["start"]), steps=10**8, chunk=int(opt.get("chunk", 500)),
                           history=50, seed=0, no_scale=False, out=core.OUT / f"{name}.npz",
                           json=core.OUT / f"{name}.jsonl")
    try:
        tree = feasibility.load_base()[1]
        pb = gpu.Problem(tg["ref"], tree, dtype=torch.float32)
        U0, w0 = gpu_train.load_start(args, tg["ref"], tree)
        gpu_train.run_scipy(args, pb, tree, U0, w0, tg["ref"])
    except Deadline:
        pass
    except Exception:
        import traceback

        logf.write(traceback.format_exc())
    results[name] = {"shape": [R, B, C], "kind": "lbfgs", "log": str(core.OUT / f"{name}.jsonl")}
    logf.close()


def worker(tg, spec, tag, seconds, w_only, results):
    R, B, C, opt = parse(spec)
    if opt.get("kind") == "lbfgs":
        return lbfgs_worker(tg, spec, tag, seconds, results)
    name = f"{tag}_{R}_{B}_{C}" + (f"_{opt['label']}" if "label" in opt else "")
    logf = (core.OUT / f"{name}.log").open("a")

    def log(text):
        logf.write(f"[{time.strftime('%H:%M:%S')}] {text}\n")
        logf.flush()

    try:
        if "start" in opt:
            U, w, _ = core.load_ckpt(opt["start"])
        else:
            kind = opt.get("init", "atom")
            if kind == "atom":
                rng = np.random.default_rng(int(opt.get("seed", 0)))
                U, w = init.atom_init(tg, R, B, C, rng, n_global=int(opt.get("n_global", 1)))
            else:
                U, w = init.make(tg, kind, R, B, C, int(opt.get("seed", 0)))
        ft = Fitter(tg, U, w, log=log)
        log(f"({R},{B},{C}) {opt}：起點 error_2 = {ft.e2():.6f}")
        out = core.OUT / f"{name}.npz"
        if "start" not in opt and w_only:
            ft.freeze_V = True
            ft.run(w_only)
            ft.freeze_V = False
            ft.lam = 1e-2
        ft.run(10**9, ckpt=out, seconds=seconds)
        U, w = ft.state()
        with (core.OUT / f"{name}.jsonl").open("w") as f:
            for sec, e2 in ft.history:
                f.write(json.dumps({"seconds": round(sec, 1), "e2": e2}) + "\n")
        results[name] = {"shape": [R, B, C], "e2": core.metrics(tg, U, w)["e2"], "seconds": ft.history[-1][0],
                         "cg": ft.cg_count, "heavy": ft.heavy_count, "ckpt": str(out)}
        log(f"LM 結束：error_2 = {results[name]['e2']:.6f}")
    except Exception as err:  # 一個工作壞掉不要拖垮其他工作
        import traceback

        log("失敗：" + traceback.format_exc())
        results[name] = {"error": str(err)}
    finally:
        logf.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("specs", nargs="+")
    ap.add_argument("--seconds", type=float, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--w-only", type=int, default=15)
    ap.add_argument("--no-gates", action="store_true")
    ap.add_argument("--sequential", action="store_true",
                    help="一個接一個跑（實測多執行緒同時跑時每個慢 8 倍，總產出反而減半）；每個工作可用 :seconds= 指定時間")
    ap.add_argument("--slack", type=float, default=3e-4)
    args = ap.parse_args()

    core.setup_gpu()
    tg = core.load_target()
    # torch.linalg 的延遲初始化不是執行緒安全的：先在主執行緒各呼叫一次
    import torch

    eye = torch.eye(4, device="cuda", dtype=torch.float32).expand(2, 4, 4).contiguous()
    L, _ = torch.linalg.cholesky_ex(eye)
    torch.cholesky_inverse(L)
    torch.linalg.eigvalsh(torch.eye(4, dtype=torch.float64))
    torch.bmm(eye, eye)
    results = {}
    threads = [threading.Thread(target=worker, args=(tg, s, args.tag, float(parse(s)[3].get("seconds", args.seconds)),
                                                     args.w_only, results)) for s in args.specs]
    if args.sequential:
        for t in threads:
            t.start()
            t.join()
    else:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    summary = core.OUT / f"{args.tag}_summary.json"
    summary.write_text(json.dumps(results, indent=1))
    if not args.no_gates:
        for name, res in results.items():
            if "ckpt" not in res:
                continue
            try:
                U, w, _ = core.load_ckpt(res["ckpt"])
                h, Emin = gates.init_h(tg, U, w)
                core.log(f"{name}：error_2 = {res['e2']:.6f}，只調 h 的最小 E_gap = {Emin:.6f}")
                w2, h2 = gates.refit(tg, U, w, h, res["e2"] + args.slack)
                off = core.official(tg, U, w2, -h2)
                res["gated"] = {k: float(off[k]) for k in ("error_1", "error_2", "E_gap", "Lambda", "lambda_eff")}
                res["gated"]["lambda_eff_vs_public_pct"] = 100 * (res["gated"]["lambda_eff"] / core.LAMBDA_EFF_PUBLIC - 1)
                core.save_ckpt(core.OUT / f"{name}.gated.npz", U, w2, -h2, V1=core.one_body_vectors(tg, U, w2, -h2))
                core.log(f"{name} 官方（連續）：{json.dumps(res['gated'])}")
            except Exception as err:
                res["gated_error"] = str(err)
                core.log(f"{name} 門檻收尾失敗：{err}")
            summary.write_text(json.dumps(results, indent=1))
    core.log("全部結束")


if __name__ == "__main__":
    main()
