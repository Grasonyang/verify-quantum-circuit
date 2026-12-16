#!/usr/bin/env python3
"""VQCC MCP 閘道的主機端 job worker（只用標準函式庫，Python 3.12）。

背景：跑在 Docker 容器裡的 MCP 閘道，會把「派工請求」(jobs) 與「分支 diff 請求」
(diff_requests) 寫進一個共用的 SQLite 檔；本 worker 在主機上輪詢這個 DB、執行工作、
把結果寫回去。兩邊只靠這個 DB 溝通，沒有其他通道。

安全模型：
  - DB 裡的任何字串都視為不可信輸入。閘道雖然會校驗，worker 仍自己再校驗一次。
  - 所有 subprocess 都用參數陣列，不經過 shell。
  - 派工的指令 (job_cmd) 只由建構參數決定，不吃環境變數、不吃 DB 內容，CLI 也沒有覆寫旗標。
    order_id 經 ORDER_ID_RE 二次校驗後，以參數陣列的獨立元素 `--order <order_id>` 附加在指令尾端
    （預設指令實際執行 `scripts/vqcc-loop.sh --once --order WO-NNN`，讓 loop 只撿這一張單）；
    同時仍以環境變數 VQCC_MCP_JOB_ID / VQCC_MCP_ORDER_ID 傳給子行程當紀錄。
    自訂指令（建構參數 job_cmd，測試用 mock）同樣會被附加 `--order <order_id>`。
  - diff 請求只做唯讀的 git 指令（rev-parse、diff），分支名一律用完整 refs/heads/ 前綴。

用法：
  scripts/vqcc_mcp_worker.py --db /path/to/gateway.sqlite            # 常駐
  scripts/vqcc_mcp_worker.py --db /path/to/gateway.sqlite --once     # 做完目前待辦就退出（測試用）

  選項：
    --db PATH            共用 SQLite 檔（必填）
    --orders-dir PATH    工單目錄（預設 ~/services/basic-memory/knowledge/vqcc/orders）
    --repo PATH          git repo 根目錄（預設本腳本所在的 repo）
    --log-dir PATH       job log 目錄（預設 <repo>/logs/vqcc-mcp）
    --poll-interval SEC  輪詢間隔（預設 2）
    --once               做完目前所有待辦就退出

  單一實例：啟動時對 <db>.worker.lock 取 flock，拿不到就印訊息並以 0 退出。
  結束信號：SIGTERM / SIGINT 會終止正在跑的 job（標 failed、exit_code 143）後乾淨退出。

  job 的 exit_code 約定：0 成功；64 DB 內容未通過 worker 重新校驗；70 worker 重啟時發現殘留；
  124 逾時；127 指令無法啟動；143 worker 被終止；其餘為 job_cmd 自己的結束碼
  （vqcc-loop.sh 帶 --order 時：1 工單執行失敗、2 找不到／不在待辦／已達失敗上限、75 搶不到鎖；
  非 0 一律標 failed）。

啟動範例 A：systemd user unit（~/.config/systemd/user/vqcc-mcp-worker.service）
    [Unit]
    Description=VQCC MCP host worker

    [Service]
    ExecStart=/usr/bin/python3 %h/code/comp/verify-quantum-circuit/scripts/vqcc_mcp_worker.py --db %h/services/vqcc-mcp/gateway.sqlite
    Restart=on-failure
    RestartSec=5

    [Install]
    WantedBy=default.target

  然後：systemctl --user daemon-reload && systemctl --user enable --now vqcc-mcp-worker

啟動範例 B：tmux
    tmux new -d -s vqcc-mcp-worker \\
      'python3 scripts/vqcc_mcp_worker.py --db ~/services/vqcc-mcp/gateway.sqlite'
"""

from __future__ import annotations

import argparse
import fcntl
import os
import re
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  job_id      TEXT PRIMARY KEY,
  order_id    TEXT NOT NULL,
  status      TEXT NOT NULL CHECK (status IN ('queued','running','succeeded','failed')),
  created_at  REAL NOT NULL,
  started_at  REAL,
  finished_at REAL,
  exit_code   INTEGER,
  log_path    TEXT,
  log_tail    TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS diff_requests (
  request_id  TEXT PRIMARY KEY,
  branch      TEXT NOT NULL,
  max_lines   INTEGER NOT NULL,
  status      TEXT NOT NULL CHECK (status IN ('queued','done','error')),
  created_at  REAL NOT NULL,
  finished_at REAL,
  stat        TEXT NOT NULL DEFAULT '',
  diff        TEXT NOT NULL DEFAULT '',
  truncated   INTEGER NOT NULL DEFAULT 0,
  error       TEXT NOT NULL DEFAULT ''
);
"""

JOB_ID_RE = re.compile(r"job-[0-9a-f]{16}")
ORDER_ID_RE = re.compile(r"WO-[0-9]{3}")
BRANCH_RES = (
    re.compile(r"exp/wo-[0-9]{3}-[a-z0-9-]+"),
    re.compile(r"feat/vqcc-[a-z0-9-]+"),
)

TAIL_BYTES = 64 * 1024
MAX_BRANCH_LEN = 100
MAX_LINES_CAP = 2000
MAX_DIFF_CHARS = 200_000
MAX_STAT_LINES = 200
MAX_ERROR_CHARS = 2000
GIT_TIMEOUT = 30
# 從 git 輸出最多讀這麼多位元組就夠切出 200000 字元（保守估 4 bytes/char）。
GIT_READ_CAP = MAX_DIFF_CHARS * 4 + 1

EXIT_BAD_INPUT = 64
EXIT_STALE = 70
EXIT_TIMEOUT = 124
EXIT_NOT_RUNNABLE = 127
EXIT_STOPPED = 143


def _clean(text: str) -> str:
    """SQLite 文字欄位不放 NUL。"""
    return text.replace("\x00", "�")


class Worker:
    def __init__(
        self,
        db_path,
        repo,
        orders_dir,
        log_dir,
        job_cmd: list[str] | None = None,
        job_timeout: float = 3000,
        base_branch: str = "main-ai",
        clock: Callable[[], float] = time.time,
        tail_interval: float = 5.0,
        kill_grace: float = 10.0,
    ) -> None:
        self.db_path = str(db_path)
        self.repo = str(repo)
        self.orders_dir = str(orders_dir)
        self.log_dir = str(log_dir)
        # job_cmd 只能由建構參數決定（不讀環境變數、不讀 DB）。
        self.job_cmd = (
            list(job_cmd)
            if job_cmd is not None
            else [str(Path(self.repo) / "scripts" / "vqcc-loop.sh"), "--once"]
        )
        self.job_timeout = job_timeout
        self.base_branch = base_branch
        self.clock = clock
        self.tail_interval = tail_interval
        self.kill_grace = kill_grace
        self.poll_step = 1.0
        self._stop = False
        self._conn = self._connect()
        self._conn.executescript(SCHEMA)

    # ------------------------------------------------------------------ DB

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0, isolation_level=None)
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA journal_mode=DELETE")
        return conn

    def close(self) -> None:
        self._conn.close()

    def request_stop(self) -> None:
        self._stop = True

    # ------------------------------------------------------------ recovery

    def recover_stale(self) -> int:
        cur = self._conn.execute(
            "UPDATE jobs SET status = 'failed', exit_code = ?, finished_at = ?, "
            "log_tail = ? WHERE status = 'running'",
            (EXIT_STALE, self.clock(), "worker 重啟時發現殘留（上一個 worker 異常結束）"),
        )
        return cur.rowcount

    # ---------------------------------------------------------------- jobs

    def _order_exists(self, order_id: str) -> bool:
        try:
            names = os.listdir(self.orders_dir)
        except OSError:
            return False
        for name in names:
            if name == f"{order_id}.md" or (
                name.startswith(order_id + "-") and name.endswith(".md")
            ):
                if os.path.isfile(os.path.join(self.orders_dir, name)):
                    return True
        return False

    def _finish_job(
        self, job_id: str, status: str, exit_code: int | None, log_tail: str
    ) -> None:
        self._conn.execute(
            "UPDATE jobs SET status = ?, exit_code = ?, finished_at = ?, log_tail = ? "
            "WHERE job_id = ? AND status = 'running'",
            (status, exit_code, self.clock(), _clean(log_tail), job_id),
        )

    def _update_tail(self, job_id: str, log_path: str) -> None:
        self._conn.execute(
            "UPDATE jobs SET log_tail = ? WHERE job_id = ? AND status = 'running'",
            (_clean(self._read_tail(log_path)), job_id),
        )

    @staticmethod
    def _read_tail(log_path: str) -> str:
        try:
            with open(log_path, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - TAIL_BYTES))
                data = f.read(TAIL_BYTES)
        except OSError:
            return ""
        return data.decode("utf-8", errors="replace")

    def run_next_job(self) -> bool:
        conn = self._conn
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute(
                "SELECT job_id, order_id FROM jobs WHERE status = 'queued' "
                "ORDER BY created_at, rowid LIMIT 1"
            ).fetchone()
            if row is None:
                conn.execute("COMMIT")
                return False
            job_id, order_id = row
            valid_id = isinstance(job_id, str) and JOB_ID_RE.fullmatch(job_id) is not None
            log_path = os.path.join(self.log_dir, f"{job_id}.log") if valid_id else None
            conn.execute(
                "UPDATE jobs SET status = 'running', started_at = ?, log_path = ? "
                "WHERE job_id = ? AND status = 'queued'",
                (self.clock(), log_path, job_id),
            )
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise

        # 重新校驗（不信任閘道）。
        if not valid_id:
            self._finish_job(job_id, "failed", EXIT_BAD_INPUT, "job_id 格式不合法，拒絕執行")
            return True
        if not (isinstance(order_id, str) and ORDER_ID_RE.fullmatch(order_id)):
            self._finish_job(job_id, "failed", EXIT_BAD_INPUT, "order_id 格式不合法，拒絕執行")
            return True
        if not self._order_exists(order_id):
            self._finish_job(
                job_id, "failed", EXIT_BAD_INPUT, f"工單 {order_id} 不存在於工單目錄，拒絕執行"
            )
            return True

        self._execute_job(job_id, order_id, log_path)
        return True

    def _terminate(self, proc: subprocess.Popen) -> None:
        """對整個 process group 送 SIGTERM，kill_grace 秒後仍未結束就 SIGKILL。"""
        pgid = proc.pid  # start_new_session=True，pgid == pid
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=self.kill_grace)
        except subprocess.TimeoutExpired:
            pass
        # 無論領頭行程是否已結束，補一刀清掉殘留的同組行程。
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()

    def _build_cmd(self, order_id: str) -> list[str]:
        """組出實際執行的指令：job_cmd 後面附加 `--order <order_id>`（參數陣列，不經 shell）。

        order_id 在這裡再用 ORDER_ID_RE.fullmatch 校驗一次，不合法就丟 ValueError，
        絕不會進到指令列。
        """
        if not (isinstance(order_id, str) and ORDER_ID_RE.fullmatch(order_id)):
            raise ValueError("order_id 格式不合法")
        return [*self.job_cmd, "--order", order_id]

    def _execute_job(self, job_id: str, order_id: str, log_path: str) -> None:
        try:
            cmd = self._build_cmd(order_id)
        except ValueError:
            self._finish_job(job_id, "failed", EXIT_BAD_INPUT, "order_id 格式不合法，拒絕執行")
            return
        env = os.environ.copy()
        env["VQCC_MCP_JOB_ID"] = job_id
        env["VQCC_MCP_ORDER_ID"] = order_id
        try:
            os.makedirs(self.log_dir, exist_ok=True)
            fd = os.open(
                log_path,
                os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW,
                0o600,
            )
            with os.fdopen(fd, "wb") as log_file:
                proc = subprocess.Popen(
                    cmd,
                    cwd=self.repo,
                    stdin=subprocess.DEVNULL,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                )
        except OSError as e:
            self._finish_job(
                job_id, "failed", EXIT_NOT_RUNNABLE, f"{type(e).__name__}: {e}"
            )
            return

        start = time.monotonic()
        last_tail = start
        exit_code: int | None = None
        while True:
            rc = proc.poll()
            if rc is not None:
                exit_code = rc
                break
            now = time.monotonic()
            if self._stop:
                self._terminate(proc)
                exit_code = EXIT_STOPPED
                break
            if now - start > self.job_timeout:
                self._terminate(proc)
                exit_code = EXIT_TIMEOUT
                break
            if now - last_tail >= self.tail_interval:
                self._update_tail(job_id, log_path)
                last_tail = now
            # job 執行期間 diff 請求仍要被服務。
            try:
                served = self.run_next_diff()
            except sqlite3.Error:
                served = False
            if not served:
                try:
                    proc.wait(timeout=min(self.poll_step, 1.0))
                except subprocess.TimeoutExpired:
                    pass

        tail = self._read_tail(log_path)
        if exit_code == EXIT_TIMEOUT:
            tail += f"\n[worker] 逾時（{self.job_timeout} 秒），已終止\n"
        elif exit_code == EXIT_STOPPED:
            tail += "\n[worker] worker 收到終止信號，已終止此 job\n"
        self._finish_job(
            job_id, "succeeded" if exit_code == 0 else "failed", exit_code, tail
        )

    # --------------------------------------------------------------- diffs

    def _git_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["GIT_OPTIONAL_LOCKS"] = "0"
        env["GIT_TERMINAL_PROMPT"] = "0"
        env["GIT_CONFIG_NOSYSTEM"] = "1"
        return env

    def _git(self, args: list[str], capture_cap: int | None = None):
        """跑唯讀 git。回傳 (returncode, stdout_text, stdout_was_cut, stderr_text)。

        stdout 寫到暫存檔再讀前 capture_cap 位元組，避免巨大 diff 吃光記憶體。
        """
        cmd = ["git", "-C", self.repo, *args]
        with tempfile.TemporaryFile() as out:
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.PIPE,
                timeout=GIT_TIMEOUT,
                env=self._git_env(),
                check=False,
            )
            size = out.seek(0, os.SEEK_END)
            out.seek(0)
            cap = capture_cap if capture_cap is not None else 1 << 20
            data = out.read(cap)
        return (
            proc.returncode,
            data.decode("utf-8", errors="replace"),
            size > cap,
            proc.stderr.decode("utf-8", errors="replace"),
        )

    def _ref_exists(self, branch: str) -> bool:
        proc = subprocess.run(
            [
                "git", "-C", self.repo, "rev-parse", "--verify", "--quiet",
                f"refs/heads/{branch}^{{commit}}",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=GIT_TIMEOUT,
            env=self._git_env(),
            check=False,
        )
        return proc.returncode == 0

    def _fail_diff(self, request_id: str, message: str) -> None:
        self._conn.execute(
            "UPDATE diff_requests SET status = 'error', finished_at = ?, error = ? "
            "WHERE request_id = ? AND status = 'queued'",
            (self.clock(), _clean(message)[:MAX_ERROR_CHARS], request_id),
        )

    def run_next_diff(self) -> bool:
        row = self._conn.execute(
            "SELECT request_id, branch, max_lines FROM diff_requests "
            "WHERE status = 'queued' ORDER BY created_at, rowid LIMIT 1"
        ).fetchone()
        if row is None:
            return False
        request_id, branch, max_lines = row

        # 重新校驗；不過就不呼叫 git。
        if not (
            isinstance(branch, str)
            and len(branch) <= MAX_BRANCH_LEN
            and any(r.fullmatch(branch) for r in BRANCH_RES)
        ):
            self._fail_diff(request_id, "branch 名稱不合法（只接受 exp/wo-NNN-* 與 feat/vqcc-*）")
            return True
        try:
            max_lines = max(1, min(MAX_LINES_CAP, int(max_lines)))
        except (TypeError, ValueError):
            self._fail_diff(request_id, "max_lines 不是整數")
            return True

        try:
            if not self._ref_exists(branch):
                self._fail_diff(request_id, f"branch 不存在：{branch}")
                return True
            if not self._ref_exists(self.base_branch):
                self._fail_diff(request_id, f"base branch 不存在：{self.base_branch}")
                return True
            spec = f"refs/heads/{self.base_branch}...refs/heads/{branch}"
            base_args = [
                "--no-pager", "diff", "--no-color", "--no-ext-diff", "--no-textconv",
            ]
            rc, stat_text, _, err = self._git([*base_args, "--stat", spec, "--"], GIT_READ_CAP)
            if rc != 0:
                self._fail_diff(request_id, f"git diff --stat 失敗 (exit {rc}): {err}")
                return True
            rc, diff_text, cut, err = self._git([*base_args, spec, "--"], GIT_READ_CAP)
            if rc != 0:
                self._fail_diff(request_id, f"git diff 失敗 (exit {rc}): {err}")
                return True
        except subprocess.TimeoutExpired:
            self._fail_diff(request_id, f"git 逾時（{GIT_TIMEOUT} 秒）")
            return True
        except OSError as e:
            self._fail_diff(request_id, f"{type(e).__name__}: {e}")
            return True

        truncated = 1 if cut else 0
        diff_lines = diff_text.splitlines()
        if len(diff_lines) > max_lines:
            diff_lines = diff_lines[:max_lines]
            truncated = 1
        diff_out = "\n".join(diff_lines)
        if diff_lines:
            diff_out += "\n"
        if len(diff_out) > MAX_DIFF_CHARS:
            diff_out = diff_out[:MAX_DIFF_CHARS]
            truncated = 1
        stat_out = "\n".join(stat_text.splitlines()[:MAX_STAT_LINES])

        self._conn.execute(
            "UPDATE diff_requests SET status = 'done', finished_at = ?, stat = ?, "
            "diff = ?, truncated = ?, error = '' WHERE request_id = ? AND status = 'queued'",
            (self.clock(), _clean(stat_out), _clean(diff_out), truncated, request_id),
        )
        return True

    def purge_old(self, max_age_seconds: float = 7 * 86400) -> int:
        cur = self._conn.execute(
            "DELETE FROM diff_requests WHERE status IN ('done', 'error') "
            "AND finished_at IS NOT NULL AND finished_at < ?",
            (self.clock() - max_age_seconds,),
        )
        return cur.rowcount

    # ---------------------------------------------------------- main loop

    def _sleep(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while not self._stop:
            remaining = end - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(0.5, remaining))

    def run_forever(self, poll_interval: float = 2.0, once: bool = False) -> None:
        self.recover_stale()
        last_purge = 0.0
        while not self._stop:
            if time.monotonic() - last_purge > 3600:
                self.purge_old()
                last_purge = time.monotonic()
            # diff 很快、要優先（閘道只等 20 秒）：先做完所有待辦 diff。
            did_work = False
            while not self._stop and self.run_next_diff():
                did_work = True
            if not self._stop and self.run_next_job():
                did_work = True
            if did_work:
                continue
            if once:
                return
            self._sleep(poll_interval)


def acquire_lock(db_path):
    """對 <db_path>.worker.lock 取排他 flock；拿不到回傳 None。回傳的檔案物件要一直持有。"""
    lock_file = open(f"{db_path}.worker.lock", "a")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock_file.close()
        return None
    return lock_file


def main(argv: list[str] | None = None) -> int:
    repo_default = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="VQCC MCP 主機端 job worker")
    parser.add_argument("--db", required=True, help="共用 SQLite 檔")
    parser.add_argument(
        "--orders-dir",
        default="~/services/basic-memory/knowledge/vqcc/orders",
        help="工單目錄",
    )
    parser.add_argument("--repo", default=str(repo_default), help="git repo 根目錄")
    parser.add_argument("--log-dir", default=None, help="job log 目錄（預設 <repo>/logs/vqcc-mcp）")
    parser.add_argument("--poll-interval", type=float, default=2.0, help="輪詢間隔（秒）")
    parser.add_argument("--once", action="store_true", help="做完目前所有待辦就退出")
    args = parser.parse_args(argv)

    db_path = os.path.abspath(os.path.expanduser(args.db))
    repo = os.path.abspath(os.path.expanduser(args.repo))
    orders_dir = os.path.abspath(os.path.expanduser(args.orders_dir))
    log_dir = (
        os.path.abspath(os.path.expanduser(args.log_dir))
        if args.log_dir
        else os.path.join(repo, "logs", "vqcc-mcp")
    )

    lock = acquire_lock(db_path)
    if lock is None:
        print(f"已有另一個 worker 在跑（鎖：{db_path}.worker.lock），本實例退出。")
        return 0

    worker = Worker(db_path, repo, orders_dir, log_dir)
    signal.signal(signal.SIGTERM, lambda *_: worker.request_stop())
    signal.signal(signal.SIGINT, lambda *_: worker.request_stop())
    try:
        worker.run_forever(poll_interval=args.poll_interval, once=args.once)
    finally:
        worker.close()
        lock.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
