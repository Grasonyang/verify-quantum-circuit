"""實驗工具：一個指令完成「產生電路 → 快檢 → 多 salt 官方驗證 → 記錄 → 更新最佳」。

用法：
    # 驗一份已經做好的提交
    .venv/bin/python scripts/experiment.py run invsqrt --label 試新加法器 --submission out/invsqrt.kmb

    # 先跑產生器再驗；{out} 會換成這次實驗的輸出路徑
    .venv/bin/python scripts/experiment.py run invsqrt --label v2 --gen "python src/q1_invsqrt/build.py {out}"

    # 只做快檢、不跑官方驗證
    .venv/bin/python scripts/experiment.py run invsqrt --label x --submission out/invsqrt.kmb --smoke-only

    # 看各題目前最佳、看某題最近的實驗
    .venv/bin/python scripts/experiment.py best
    .venv/bin/python scripts/experiment.py log invsqrt

流程：
    1. 有 --gen 就先跑產生器。
    2. 快檢（scripts/smoke.py）：格式檢查 + 各題快檢，幾秒；不過就停。
    3. 官方驗證（scripts/verify.sh）跑 N 個 salt（預設 3 個），記下每個 salt 的成本與平均。
       dqi 經過 scripts/dqi_queue.sh 排隊，一次只跑一個。
    4. 結果加一行到 results/experiments/<題目>/ledger.jsonl（只加不改）。
    5. 「變好」= 所有 salt 都 PASS，而且平均成本比目前最佳低。變好就更新
       best.json，並把提交複製到 best/。

為什麼看多個 salt 的平均：public 與 private 排行榜用不同的秘密 salt（issue #5），
只看一個 salt 可能剛好運氣好。預設的 salt 是固定的，不同實驗之間才比得起來。
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / ".venv/bin/python"
EXPERIMENTS = Path(os.environ.get("VQCC_EXPERIMENTS", ROOT / "results/experiments"))

TASKS = ["invsqrt", "dqi", "dfthcsos"]
# 每題提交的名稱（--gen 沒給 --submission 時，產生器要寫到這裡）。
SUBMISSION_NAME = {"invsqrt": "invsqrt.kmb", "dqi": "dqi.kmb", "dfthcsos": "dfthcsos"}


def default_salts(n):
    """固定的 salt：sha256("vqcc-salt-<i>") 的前 32 個字元（Kaggle 的 salt 至少 32 字元）。"""
    return [hashlib.sha256(f"vqcc-salt-{i}".encode()).hexdigest()[:32] for i in range(n)]


# ---- 小工具 ----


def now_text():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_hashes(submission):
    """提交裡每個檔案的 sha256；資料夾就逐檔算。"""
    if submission.is_file():
        return {submission.name: sha256_of(submission)}
    return {str(p.relative_to(submission)): sha256_of(p)
            for p in sorted(submission.rglob("*")) if p.is_file()}


def git_info():
    """目前的 commit 與有沒有未提交的修改（只看追蹤中的檔案）。"""
    def git(*args):
        out = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
        return out.stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "dirty": git("status", "--porcelain", "-uno") != ""}


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def peak_memory_gb(err_file):
    """從 /usr/bin/time -v 的輸出讀最大記憶體用量。"""
    try:
        text = Path(err_file).read_text(errors="replace")
    except OSError:
        return None
    found = re.search(r"Maximum resident set size \(kbytes\): (\d+)", text)
    return round(int(found.group(1)) / 1024**2, 2) if found else None


# 每題從官方驗證程式的 JSON 挑出要記錄的欄位。
KEEP_FIELDS = {
    "invsqrt": ["num_qubits", "toffoli_equivalent", "toffoli_count", "t_count", "rotation_count",
                "circuit_sha256"],
    "dfthcsos": ["num_qubits", "toffoli_count", "lambda_eff", "submission_sha256"],
    "dqi": ["num_qubits", "toffoli_count", "repetition_factor", "effective_error_rate",
            "value_errors", "phase_errors", "circuit_sha256"],
}


# ---- 各步驟 ----


def run_generator(command, out, run_dir):
    """跑產生器；{out} 換成輸出路徑。輸出寫到 run_dir/gen.log。成功回傳 True。"""
    command = command.replace("{out}", str(out))
    print(f"== 產生器：{command}")
    with open(run_dir / "gen.log", "w") as log:
        code = subprocess.run(command, shell=True, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    if code != 0:
        print(f"產生器失敗（exit {code}），看 {run_dir / 'gen.log'}")
    return code == 0


def run_smoke(task, submission, run_dir):
    print("== 快檢")
    out_file = run_dir / "smoke.json"
    subprocess.run([str(PY), str(ROOT / "scripts/smoke.py"), task, str(submission), "--json", str(out_file)],
                   cwd=ROOT, stdout=subprocess.DEVNULL)
    result = read_json(out_file) or {"status": "FAIL", "error": "smoke.py 沒有寫出結果"}
    if result["status"] == "PASS":
        extra = f"，估計成本 {result['est_cost']:.6g}" if "est_cost" in result else ""
        print(f"   PASS（{result['seconds']} 秒{extra}）")
    else:
        print(f"   FAIL：{result.get('error')}")
    return result


def run_verify(task, submission, salt, out_dir):
    """用 scripts/verify.sh 跑一個 salt，回傳要記錄的結果。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, VERIFY_OUT=str(out_dir))
    start = time.monotonic()
    subprocess.run([str(ROOT / "scripts/verify.sh"), task, str(submission), "--salt", salt],
                   cwd=ROOT, env=env, stdout=subprocess.DEVNULL)
    seconds = round(time.monotonic() - start, 1)
    data = read_json(out_dir / f"{task}.json") or {"status": "FAIL", "error": f"驗證程式沒有輸出 JSON，看 {out_dir}"}
    result = {"salt": salt, "status": data["status"], "cost": data.get("score"), "seconds": seconds,
              "peak_mem_gb": peak_memory_gb(out_dir / f"{task}.err")}
    if data["status"] == "PASS":
        for key in KEEP_FIELDS[task]:
            result[key] = data.get(key)
    else:
        result["error"] = data.get("error")
    return result


def copy_submission(task, submission, dest_dir):
    """把提交複製到 dest_dir（舊的先刪掉），用上傳時的名稱，回傳副本路徑。

    用複製而不是 link：metric 不收 link。
    """
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True)
    if submission.is_dir():
        copy = dest_dir / task  # 只有 dfthcsos 是資料夾
        shutil.copytree(submission, copy)
    else:
        copy = dest_dir / (task + submission.suffix)  # invsqrt.kmb、dqi.kmx …
        shutil.copy2(submission, copy)
    return copy


def cmd_run(args):
    task = args.task
    if not args.submission and not args.gen:
        sys.exit("要給 --submission 或 --gen 其中一個")
    task_dir = EXPERIMENTS / task
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + re.sub(r"[^\w.-]", "_", args.label)
    base_id = run_id
    number = 1
    while (task_dir / "runs" / run_id).exists():  # 同一秒內跑兩次時，加上 -2、-3 … 避免撞名
        number += 1
        run_id = f"{base_id}-{number}"
    run_dir = task_dir / "runs" / run_id
    run_dir.mkdir(parents=True)
    salts = args.salts.split(",") if args.salts else default_salts(args.n_salts)

    entry = {"run_id": run_id, "time": now_text(), "task": task, "label": args.label, "note": args.note,
             "git": git_info(), "generator": args.gen, "salts_used": salts}
    print(f"實驗 {run_id}（{task}），紀錄在 {run_dir}")

    # 1. 產生電路
    if args.submission:
        submission = Path(args.submission).resolve()
    else:
        submission = run_dir / SUBMISSION_NAME[task]
    entry["submission"] = str(submission)

    def finish(status):
        entry["status"] = status
        entry["finished"] = now_text()
        with open(task_dir / "ledger.jsonl", "a") as ledger:
            ledger.write(json.dumps(entry, ensure_ascii=False) + "\n")
        (run_dir / "entry.json").write_text(json.dumps(entry, ensure_ascii=False, indent=2) + "\n")
        print(f"結果：{status}，已記錄到 {task_dir / 'ledger.jsonl'}")
        return 0 if status in ("PASS", "SMOKE_ONLY") else 1

    if args.gen and not run_generator(args.gen, submission, run_dir):
        return finish("GEN_FAIL")
    if not submission.exists():
        print(f"找不到提交：{submission}")
        return finish("GEN_FAIL")
    entry["files"] = file_hashes(submission)

    # 2. 快檢
    entry["smoke"] = run_smoke(task, submission, run_dir)
    if entry["smoke"]["status"] != "PASS":
        return finish("SMOKE_FAIL")
    if args.smoke_only:
        return finish("SMOKE_ONLY")

    # 3. 官方驗證，一個 salt 一個 salt 跑；有一個 FAIL 就不用再跑了
    entry["results"] = []
    for i, salt in enumerate(salts):
        print(f"== 官方驗證 salt {i + 1}/{len(salts)}：{salt}")
        result = run_verify(task, submission, salt, run_dir / f"salt-{i}")
        entry["results"].append(result)
        if result["status"] != "PASS":
            print(f"   FAIL：{result.get('error')}")
            return finish("VERIFY_FAIL")
        print(f"   PASS  cost={result['cost']:.12g}  Q={result['num_qubits']}  "
              f"Toffoli={result['toffoli_count']:.6g}  {result['seconds']} 秒")

    # 4. 平均與最佳
    costs = [r["cost"] for r in entry["results"]]
    entry["mean_cost"] = sum(costs) / len(costs)
    entry["num_qubits"] = entry["results"][0]["num_qubits"]
    entry["mean_toffoli"] = sum(r["toffoli_count"] for r in entry["results"]) / len(costs)
    print(f"平均成本 {entry['mean_cost']:.12g}（{len(costs)} 個 salt，"
          f"最低 {min(costs):.12g}，最高 {max(costs):.12g}）")

    best_file = task_dir / "best.json"
    best = read_json(best_file)
    entry["previous_best"] = None if best is None else {"run_id": best["run_id"], "mean_cost": best["mean_cost"]}
    if best is not None and best.get("salts_used") != salts:
        print("注意：目前最佳用的 salt 跟這次不同，平均成本的比較比較粗略")
    entry["is_new_best"] = best is None or entry["mean_cost"] < best["mean_cost"]
    if entry["is_new_best"]:
        entry["best_copy"] = str(copy_submission(task, submission, task_dir / "best"))
        best_file.write_text(json.dumps(entry, ensure_ascii=False, indent=2) + "\n")
        old = "（之前沒有紀錄）" if best is None else f"（之前 {best['mean_cost']:.12g}，{best['run_id']}）"
        print(f"新的最佳！{old}")
    else:
        print(f"沒有比目前最佳好：{best['mean_cost']:.12g}（{best['run_id']}）")
    return finish("PASS")


def cmd_best(args):
    tasks = [args.task] if args.task else TASKS
    for task in tasks:
        best = read_json(EXPERIMENTS / task / "best.json")
        if best is None:
            print(f"{task:9} 還沒有紀錄")
            continue
        print(f"{task:9} 平均成本 {best['mean_cost']:.12g}  Q={best['num_qubits']}  "
              f"Toffoli={best['mean_toffoli']:.6g}  {best['run_id']}  commit {best['git']['commit'][:8]}")
        print(f"{'':9} 提交副本：{best.get('best_copy')}")


def cmd_log(args):
    ledger = EXPERIMENTS / args.task / "ledger.jsonl"
    if not ledger.exists():
        print(f"{args.task} 還沒有紀錄")
        return
    lines = ledger.read_text().splitlines()[-args.n:]
    for line in lines:
        e = json.loads(line)
        cost = f"{e['mean_cost']:.12g}" if "mean_cost" in e else "-"
        mark = " *最佳" if e.get("is_new_best") else ""
        print(f"{e['run_id']:45} {e['status']:11} 平均成本 {cost}{mark}")


def main():
    parser = argparse.ArgumentParser(description="實驗工具：快檢 → 多 salt 官方驗證 → 記錄 → 更新最佳")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="跑一次實驗")
    run.add_argument("task", choices=TASKS)
    run.add_argument("--label", required=True, help="實驗名稱，會放進 run_id")
    run.add_argument("--submission", help="提交檔或資料夾；跟 --gen 一起給時，產生器要寫到這裡")
    run.add_argument("--gen", help="產生電路的指令（在 repo 根目錄用 shell 執行），{out} 換成輸出路徑")
    run.add_argument("--n-salts", type=int, default=3, help="用幾個預設 salt（預設 3）")
    run.add_argument("--salts", help="自己指定 salt，用逗號分開")
    run.add_argument("--note", default="", help="備註")
    run.add_argument("--smoke-only", action="store_true", help="只做快檢，不跑官方驗證")

    best = sub.add_parser("best", help="看各題目前最佳")
    best.add_argument("task", nargs="?", choices=TASKS)

    log = sub.add_parser("log", help="看某題最近的實驗")
    log.add_argument("task", choices=TASKS)
    log.add_argument("-n", type=int, default=20, help="顯示幾筆（預設 20）")

    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # 輸出導到檔案時也一行一行馬上寫出
    if args.command == "run":
        sys.exit(cmd_run(args))
    elif args.command == "best":
        cmd_best(args)
    else:
        cmd_log(args)


if __name__ == "__main__":
    main()
