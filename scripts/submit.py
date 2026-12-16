#!/usr/bin/env python3
"""把一份提交資料夾打包成 zip 並上傳 Kaggle，上傳前檢查格式與每日次數。

用法：
  scripts/submit.py <提交資料夾> -m "說明"      檢查、打包、上傳
  scripts/submit.py <提交資料夾> -m "說明" --dry-run   只檢查與打包，不上傳
  scripts/submit.py --status                    列出最近的提交與分數

提交資料夾的格式（與官方 metric 相同）：
  invsqrt.kmb|kmx、dqi.kmb|kmx、dfthcsos/angle_k_0..n-1.kmb|kmx、dfthcsos/submission.npz

次數上限（使用者 2026-12-10 設定，2026-12-16 重新授權到比賽截止）：
  - 台灣時間每天最多 5 次（UPLOAD_RULE_UNTIL 之前有效，之後要使用者重新授權）
  - Kaggle 自己的上限：UTC 每天 5 次
  兩個都用 Kaggle 上的提交紀錄計數，所以使用者手動上傳的也會算進去。
"""

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from zoneinfo import ZoneInfo

COMPETITION = "google-verifiable-quantum-circuit-compilation"
TAIPEI = ZoneInfo("Asia/Taipei")
UTC = dt.timezone.utc
MAX_PER_TAIPEI_DAY = 5
MAX_PER_UTC_DAY = 5
# 使用者授權到這一天（台灣時間，含當天）；之後要使用者重新決定上限
UPLOAD_RULE_UNTIL = dt.date(2027, 1, 20)

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "results" / "submissions.jsonl"
ZIP_DIR = ROOT / "out" / "submissions"


def kaggle(*args: str) -> str:
    r = subprocess.run(["kaggle", "competitions", *args], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"kaggle {' '.join(args)} 失敗：{r.stderr.strip() or r.stdout.strip()}")
    return r.stdout


def past_submissions() -> list[dict]:
    """Kaggle 上的提交紀錄，每筆加上 UTC 時間 `when`。"""
    out = kaggle("submissions", COMPETITION, "--csv")
    if out.strip().startswith("No submissions"):
        return []
    rows = list(csv.DictReader(io.StringIO(out)))
    for row in rows:
        # 日期像 "2026-12-10 03:01:34.123000"，是 UTC
        stamp = re.sub(r"\.\d+$", "", row["date"])
        row["when"] = dt.datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
    return rows


def check_quota(now: dt.datetime) -> None:
    today_tw = now.astimezone(TAIPEI).date()
    if today_tw > UPLOAD_RULE_UNTIL:
        sys.exit(f"使用者的上傳授權到 {UPLOAD_RULE_UNTIL}（台灣時間）為止，今天是 {today_tw}：請使用者重新決定上限。")
    rows = past_submissions()
    n_tw = sum(r["when"].astimezone(TAIPEI).date() == today_tw for r in rows)
    n_utc = sum(r["when"].date() == now.date() for r in rows)
    print(f"今天已上傳：台灣時間 {n_tw}/{MAX_PER_TAIPEI_DAY}、UTC {n_utc}/{MAX_PER_UTC_DAY}")
    if n_tw >= MAX_PER_TAIPEI_DAY or n_utc >= MAX_PER_UTC_DAY:
        sys.exit("今天的上傳次數已用完。")


def check_layout(sub: Path) -> list[Path]:
    """依官方 metric 的規則檢查檔案，回傳要打包的檔案清單。"""
    files = []
    for name in ["invsqrt", "dqi"]:
        found = [p for p in (sub / f"{name}.kmb", sub / f"{name}.kmx") if p.is_file()]
        if len(found) != 1:
            sys.exit(f"{name}.kmb 或 {name}.kmx 要剛好一個，找到 {len(found)} 個")
        files += found
    chem = sub / "dfthcsos"
    angles = sorted(chem.glob("angle_k_*.km[xb]"))
    stems = sorted(p.stem for p in angles)
    if not angles or stems != sorted(f"angle_k_{k}" for k in range(len(angles))):
        sys.exit("dfthcsos/ 要有 angle_k_0 … angle_k_<n-1>，從 0 連號、每個只出現一次")
    npz = chem / "submission.npz"
    if not npz.is_file():
        sys.exit("缺 dfthcsos/submission.npz")
    files += angles + [npz]
    for p in files:
        if p.is_symlink():
            sys.exit(f"{p} 是連結；metric 只接受一般檔案")
    return files


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_zip(sub: Path, files: list[Path], label: str) -> Path:
    # 比賽規定上傳的檔名一定要是 submission.zip，所以每次放在自己的時間資料夾裡
    folder = ZIP_DIR / label
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "submission.zip"
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.write(p, p.relative_to(sub).as_posix())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("submission", nargs="?", type=Path)
    ap.add_argument("-m", "--message")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()

    if a.status:
        for r in past_submissions()[:10]:
            print(f"{r['when']:%Y-%m-%d %H:%M} UTC  {r['status']:<10} public={r.get('publicScore', '')}  {r['description']}")
        return
    if not a.submission or not a.message:
        ap.error("要給提交資料夾與 -m 說明")

    sub = a.submission.resolve()
    files = check_layout(sub)
    now = dt.datetime.now(UTC)
    hashes = {p.relative_to(sub).as_posix(): sha256(p)[:8] for p in files if p.suffix in (".kmb", ".kmx", ".npz")}
    label = now.astimezone(TAIPEI).strftime("%Y%m%dT%H%M%S")
    zip_path = build_zip(sub, files, label)
    print(f"打包：{zip_path}（{zip_path.stat().st_size / 2**20:.1f} MB）")
    print("hash：", {k: v for k, v in hashes.items() if not k.startswith("dfthcsos/angle")})

    if a.dry_run:
        print("--dry-run：不上傳")
        return
    check_quota(now)
    kaggle("submit", COMPETITION, "-f", str(zip_path), "-m", a.message)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(json.dumps({"time_utc": now.isoformat(), "message": a.message, "zip": str(zip_path),
                            "source": str(sub), "hashes": hashes}, ensure_ascii=False) + "\n")
    print("已上傳；評分約 45 分鐘，之後用 --status 看分數")


if __name__ == "__main__":
    main()
