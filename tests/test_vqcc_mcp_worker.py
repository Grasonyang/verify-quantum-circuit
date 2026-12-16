"""scripts/vqcc_mcp_worker.py 的測試。

全部使用 mock 指令與 tmp 目錄裡臨時 git init 的小 repo；
不執行 scripts/vqcc-loop.sh、claude、scripts/verify.sh，也不碰真實 repo。
"""

from __future__ import annotations

import importlib.util
import os
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "vqcc_mcp_worker.py"
_spec = importlib.util.spec_from_file_location("vqcc_mcp_worker", SCRIPT)
vw = importlib.util.module_from_spec(_spec)
sys.modules["vqcc_mcp_worker"] = vw
_spec.loader.exec_module(vw)

JOB_A = "job-0123456789abcdef"
JOB_B = "job-fedcba9876543210"
JOB_C = "job-aaaaaaaaaaaaaaaa"


# ------------------------------------------------------------------ helpers


def py(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def git(repo: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com",
        "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
    }
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True, check=True, env=env,
    ).stdout


@pytest.fixture
def env(tmp_path):
    orders = tmp_path / "orders"
    orders.mkdir()
    (orders / "WO-001-demo.md").write_text("---\nstatus: queued\n---\n")
    (orders / "WO-002.md").write_text("---\nstatus: queued\n---\n")
    repo = tmp_path / "repo"
    repo.mkdir()
    return {
        "tmp": tmp_path,
        "db": tmp_path / "gw.sqlite",
        "orders": orders,
        "repo": repo,
        "logs": tmp_path / "logs",
    }


def make_worker(env, cmd=None, **kw):
    kw.setdefault("tail_interval", 0.1)
    kw.setdefault("kill_grace", 0.5)
    w = vw.Worker(env["db"], env["repo"], env["orders"], env["logs"], job_cmd=cmd, **kw)
    return w


def db(env) -> sqlite3.Connection:
    conn = sqlite3.connect(env["db"])
    conn.row_factory = sqlite3.Row
    return conn


def add_job(env, job_id=JOB_A, order_id="WO-001", created_at=1.0, status="queued"):
    conn = db(env)
    with conn:
        conn.execute(
            "INSERT INTO jobs (job_id, order_id, status, created_at) VALUES (?,?,?,?)",
            (job_id, order_id, status, created_at),
        )
    conn.close()


def get_job(env, job_id):
    conn = db(env)
    row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def add_diff(env, request_id, branch, max_lines=100, created_at=1.0):
    conn = db(env)
    with conn:
        conn.execute(
            "INSERT INTO diff_requests (request_id, branch, max_lines, status, created_at) "
            "VALUES (?,?,?,'queued',?)",
            (request_id, branch, max_lines, created_at),
        )
    conn.close()


def get_diff(env, request_id):
    conn = db(env)
    row = conn.execute(
        "SELECT * FROM diff_requests WHERE request_id = ?", (request_id,)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


@pytest.fixture
def git_repo(env):
    repo = env["repo"]
    git(repo, "init", "-q", "-b", "main-ai")
    (repo / "base.txt").write_text("base\n")
    git(repo, "add", "base.txt")
    git(repo, "commit", "-q", "-m", "base")
    git(repo, "checkout", "-q", "-b", "exp/wo-001-demo")
    (repo / "feature.txt").write_text("".join(f"line {i}\n" for i in range(10)))
    git(repo, "add", "feature.txt")
    git(repo, "commit", "-q", "-m", "feature")
    git(repo, "checkout", "-q", "main-ai")
    return repo


# ------------------------------------------------------------------- jobs


def test_job_succeeds(env):
    cmd = py(
        "import os; print('hello'); print('order=' + os.environ['VQCC_MCP_ORDER_ID']);"
        "print('job=' + os.environ['VQCC_MCP_JOB_ID'])"
    )
    w = make_worker(env, cmd)
    add_job(env)
    assert w.run_next_job() is True
    row = get_job(env, JOB_A)
    assert row["status"] == "succeeded"
    assert row["exit_code"] == 0
    assert row["started_at"] is not None and row["finished_at"] is not None
    assert os.path.exists(row["log_path"])
    assert row["log_path"] == str(env["logs"] / f"{JOB_A}.log")
    assert "hello" in row["log_tail"]
    assert "order=WO-001" in row["log_tail"]
    assert f"job={JOB_A}" in row["log_tail"]
    assert w.run_next_job() is False


def test_job_fails_with_exit_code(env):
    w = make_worker(env, py("import sys; print('boom'); sys.exit(3)"))
    add_job(env)
    w.run_next_job()
    row = get_job(env, JOB_A)
    assert row["status"] == "failed"
    assert row["exit_code"] == 3
    assert "boom" in row["log_tail"]


def test_job_timeout_kills_process(env):
    pidfile = env["tmp"] / "child.pid"
    code = f"import os, time; open({str(pidfile)!r}, 'w').write(str(os.getpid())); time.sleep(30)"
    w = make_worker(env, py(code), job_timeout=0.5, kill_grace=0.5)
    add_job(env)
    t0 = time.monotonic()
    w.run_next_job()
    assert time.monotonic() - t0 < 5
    row = get_job(env, JOB_A)
    assert row["status"] == "failed"
    assert row["exit_code"] == 124
    pid = int(pidfile.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_job_command_not_found(env):
    w = make_worker(env, [str(env["tmp"] / "no-such-command")])
    add_job(env)
    w.run_next_job()
    row = get_job(env, JOB_A)
    assert row["status"] == "failed"
    assert row["exit_code"] == 127
    assert "FileNotFoundError" in row["log_tail"]


@pytest.mark.parametrize(
    "job_id,order_id",
    [
        (JOB_A, "../../etc/passwd"),
        (JOB_A, "WO-001; touch {tmp}/pwned"),
        (JOB_A, "WO-999"),
        (JOB_A, "WO-001\n"),
        ("../evil", "WO-001"),
    ],
)
def test_job_revalidation_rejects_malicious_rows(env, job_id, order_id):
    sentinel = env["tmp"] / "sentinel"
    pwned = env["tmp"] / "pwned"
    order_id = order_id.format(tmp=env["tmp"])
    w = make_worker(env, py(f"open({str(sentinel)!r}, 'w').write('ran')"))
    add_job(env, job_id=job_id, order_id=order_id)
    assert w.run_next_job() is True
    row = get_job(env, job_id)
    assert row["status"] == "failed"
    assert row["exit_code"] == 64
    assert row["log_tail"]
    assert not sentinel.exists()
    assert not pwned.exists()
    assert not (env["tmp"] / "evil").exists() and not (env["tmp"].parent / "evil").exists()
    # log_dir 沒有被建立或寫入
    assert not env["logs"].exists() or list(env["logs"].iterdir()) == []
    if job_id == "../evil":
        assert row["log_path"] is None


def test_job_fifo_order(env):
    w = make_worker(env, py("print('x')"))
    add_job(env, JOB_B, created_at=2.0)
    add_job(env, JOB_A, created_at=1.0)
    add_job(env, JOB_C, created_at=3.0)
    w.run_next_job()
    assert get_job(env, JOB_A)["status"] == "succeeded"
    assert get_job(env, JOB_B)["status"] == "queued"
    w.run_next_job()
    assert get_job(env, JOB_B)["status"] == "succeeded"
    assert get_job(env, JOB_C)["status"] == "queued"


def test_finished_job_not_reverted(env):
    w = make_worker(env, py("print('x')"))
    add_job(env, JOB_A, status="succeeded")
    assert w.run_next_job() is False
    assert get_job(env, JOB_A)["status"] == "succeeded"
    # 帶 status='running' 的更新條件：對已結束的 job 無作用
    w._finish_job(JOB_A, "failed", 9, "x")
    row = get_job(env, JOB_A)
    assert row["status"] == "succeeded" and row["exit_code"] is None


def test_recover_stale(env):
    w = make_worker(env, py("pass"))
    add_job(env, JOB_A, status="running")
    add_job(env, JOB_B, status="queued", created_at=2.0)
    add_job(env, JOB_C, status="succeeded", created_at=3.0)
    assert w.recover_stale() == 1
    row = get_job(env, JOB_A)
    assert row["status"] == "failed" and row["exit_code"] == 70
    assert "殘留" in row["log_tail"]
    assert get_job(env, JOB_B)["status"] == "queued"
    assert get_job(env, JOB_C)["status"] == "succeeded"


def test_job_cmd_default_not_from_env(env, monkeypatch):
    monkeypatch.setenv("VQCC_MCP_JOB_CMD", "evil")
    w = make_worker(env)
    assert w.job_cmd == [str(env["repo"] / "scripts" / "vqcc-loop.sh"), "--once"]


# ------------------------------------------------- --order 指令列（WO-003）


def _fake_loop(env, body: str) -> Path:
    """在 tmp repo 裡放一支假的 scripts/vqcc-loop.sh，讓預設指令走真實的 exec 路徑。"""
    script = env["repo"] / "scripts" / "vqcc-loop.sh"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text("#!/usr/bin/env bash\n" + body)
    script.chmod(0o755)
    return script


def test_default_cmd_builds_once_order_argv(env):
    w = make_worker(env)
    cmd = w._build_cmd("WO-001")
    assert isinstance(cmd, list)
    assert cmd == [str(env["repo"] / "scripts" / "vqcc-loop.sh"), "--once", "--order", "WO-001"]
    # job_cmd 本身不被改動（不累積 --order）
    assert w.job_cmd == [str(env["repo"] / "scripts" / "vqcc-loop.sh"), "--once"]
    assert w._build_cmd("WO-002")[-2:] == ["--order", "WO-002"]


def test_default_cmd_actual_argv_passed_to_loop(env):
    _fake_loop(env, 'printf "ARG<%s>\\n" "$@"\n')
    w = make_worker(env)  # 預設指令
    add_job(env, order_id="WO-001")
    assert w.run_next_job() is True
    row = get_job(env, JOB_A)
    assert row["status"] == "succeeded" and row["exit_code"] == 0
    assert row["log_tail"].splitlines() == ["ARG<--once>", "ARG<--order>", "ARG<WO-001>"]


def test_custom_cmd_also_gets_order_argv(env):
    w = make_worker(env, py("import sys; print(sys.argv[1:])"))
    add_job(env, order_id="WO-002")
    w.run_next_job()
    assert "['--order', 'WO-002']" in get_job(env, JOB_A)["log_tail"]


@pytest.mark.parametrize(
    "bad",
    ["WO-1", "wo-001", "WO-0001", "WO-001\n", "WO-001 --x", "--order", "", "../WO-001", None, 5],
)
def test_build_cmd_rejects_invalid_order_id(env, bad):
    w = make_worker(env)
    with pytest.raises(ValueError):
        w._build_cmd(bad)


@pytest.mark.parametrize("bad", ["WO-001; id", "WO-1", "$(id)", "WO-001\n"])
def test_execute_job_with_invalid_order_never_reaches_cmd(env, bad):
    """即使繞過 run_next_job 的第一道校驗，_execute_job 也不會把壞 order_id 放進指令列。"""
    sentinel = env["tmp"] / "sentinel"
    w = make_worker(env, py(f"open({str(sentinel)!r}, 'w').write('ran')"))
    add_job(env, order_id="WO-001", status="running")  # _finish_job 只收尾 running 的 job
    w._execute_job(JOB_A, bad, str(env["logs"] / f"{JOB_A}.log"))
    row = get_job(env, JOB_A)
    assert row["status"] == "failed" and row["exit_code"] == 64
    assert "order_id" in row["log_tail"]
    assert not sentinel.exists()
    assert not env["logs"].exists() or list(env["logs"].iterdir()) == []


@pytest.mark.parametrize("code", [1, 2, 75])
def test_loop_nonzero_exit_marks_job_failed(env, code):
    """vqcc-loop.sh 帶 --order 時的 1（執行失敗）、2（找不到／不在待辦／達失敗上限）、75（搶不到鎖）。"""
    _fake_loop(env, f'echo "loop says no"\nexit {code}\n')
    w = make_worker(env)
    add_job(env, order_id="WO-001")
    assert w.run_next_job() is True
    row = get_job(env, JOB_A)
    assert row["status"] == "failed"
    assert row["exit_code"] == code
    assert "loop says no" in row["log_tail"]


# ------------------------------------------------------------------ diffs


def test_diff_done(env, git_repo):
    w = make_worker(env)
    add_diff(env, "r1", "exp/wo-001-demo")
    assert w.run_next_diff() is True
    row = get_diff(env, "r1")
    assert row["status"] == "done", row
    assert "feature.txt" in row["stat"]
    assert "+line 3" in row["diff"]
    assert row["truncated"] == 0
    assert row["finished_at"] is not None
    assert w.run_next_diff() is False


def test_diff_truncated_by_max_lines(env, git_repo):
    w = make_worker(env)
    add_diff(env, "r1", "exp/wo-001-demo", max_lines=3)
    w.run_next_diff()
    row = get_diff(env, "r1")
    assert row["status"] == "done"
    assert row["truncated"] == 1
    assert len(row["diff"].splitlines()) <= 3


def test_diff_unknown_branch(env, git_repo):
    w = make_worker(env)
    add_diff(env, "r1", "exp/wo-002-nonexistent")
    w.run_next_diff()
    row = get_diff(env, "r1")
    assert row["status"] == "error"
    assert "不存在" in row["error"]


@pytest.mark.parametrize(
    "branch",
    [
        "main",
        "--output={tmp}/x",
        "exp/wo-001-x; touch {tmp}/pwned",
        "exp/wo-001-../../x",
        "exp/wo-001-x\n",
        "exp/wo-001-" + "a" * 100,
    ],
)
def test_diff_rejects_malicious_branch(env, git_repo, branch):
    w = make_worker(env)
    branch = branch.format(tmp=env["tmp"])
    add_diff(env, "r1", branch)
    w.run_next_diff()
    row = get_diff(env, "r1")
    assert row["status"] == "error"
    assert not (env["tmp"] / "x").exists()
    assert not (env["tmp"] / "pwned").exists()


def test_diff_malicious_branch_does_not_call_git(env, git_repo, monkeypatch):
    calls = []
    real_run = subprocess.run
    monkeypatch.setattr(
        vw.subprocess, "run", lambda *a, **k: calls.append(a) or real_run(*a, **k)
    )
    w = make_worker(env)
    add_diff(env, "r1", "main")
    w.run_next_diff()
    assert get_diff(env, "r1")["status"] == "error"
    assert calls == []


def test_diff_is_read_only(env, git_repo):
    before = (git(git_repo, "status", "--porcelain"), git(git_repo, "rev-parse", "HEAD"),
              git(git_repo, "for-each-ref"))
    w = make_worker(env)
    add_diff(env, "r1", "exp/wo-001-demo")
    add_diff(env, "r2", "exp/wo-001-nope", created_at=2.0)
    w.run_next_diff()
    w.run_next_diff()
    after = (git(git_repo, "status", "--porcelain"), git(git_repo, "rev-parse", "HEAD"),
             git(git_repo, "for-each-ref"))
    assert before == after


def test_purge_old(env):
    w = make_worker(env, clock=lambda: 10 * 86400.0)
    add_diff(env, "old", "exp/wo-001-demo")
    add_diff(env, "new", "exp/wo-001-demo")
    add_diff(env, "pending", "exp/wo-001-demo")
    conn = db(env)
    with conn:
        conn.execute("UPDATE diff_requests SET status='done', finished_at=? WHERE request_id='old'",
                     (1 * 86400.0,))
        conn.execute("UPDATE diff_requests SET status='done', finished_at=? WHERE request_id='new'",
                     (9 * 86400.0,))
    conn.close()
    add_job(env, JOB_A, status="succeeded")
    assert w.purge_old() == 1
    assert get_diff(env, "old") is None
    assert get_diff(env, "new") is not None
    assert get_diff(env, "pending") is not None
    assert get_job(env, JOB_A) is not None


# ------------------------------------------------- diff during running job


def test_diff_served_while_job_running(env, git_repo):
    w = make_worker(env, py("import time; time.sleep(2.5)"), tail_interval=0.2)
    add_job(env)
    result = {}

    def inserter():
        time.sleep(0.5)
        add_diff(env, "r1", "exp/wo-001-demo")
        for _ in range(40):
            time.sleep(0.1)
            row = get_diff(env, "r1")
            if row["status"] != "queued":
                result["diff_done_at"] = time.monotonic()
                result["job_status_then"] = get_job(env, JOB_A)["status"]
                return

    t = threading.Thread(target=inserter)
    t.start()
    w.run_next_job()
    job_done_at = time.monotonic()
    t.join()
    assert get_diff(env, "r1")["status"] == "done"
    assert result["job_status_then"] == "running"
    assert result["diff_done_at"] < job_done_at
    assert get_job(env, JOB_A)["status"] == "succeeded"


def test_stop_request_terminates_running_job(env):
    w = make_worker(env, py("import time; time.sleep(30)"))
    add_job(env)
    threading.Timer(0.5, w.request_stop).start()
    t0 = time.monotonic()
    w.run_next_job()
    assert time.monotonic() - t0 < 5
    row = get_job(env, JOB_A)
    assert row["status"] == "failed" and row["exit_code"] == 143


def test_run_forever_once_processes_everything(env, git_repo):
    w = make_worker(env, py("print('ok')"))
    add_job(env, JOB_A)
    add_job(env, JOB_B, created_at=2.0)
    add_diff(env, "r1", "exp/wo-001-demo")
    w.run_forever(poll_interval=0.1, once=True)
    assert get_job(env, JOB_A)["status"] == "succeeded"
    assert get_job(env, JOB_B)["status"] == "succeeded"
    assert get_diff(env, "r1")["status"] == "done"


# ------------------------------------------------------- single instance


def test_single_instance_lock(env):
    first = vw.acquire_lock(env["db"])
    assert first is not None
    assert vw.acquire_lock(env["db"]) is None
    first.close()
    again = vw.acquire_lock(env["db"])
    assert again is not None
    again.close()


def test_cli_second_instance_exits_zero(env, capsys):
    held = vw.acquire_lock(env["db"])
    try:
        rc = vw.main(["--db", str(env["db"]), "--repo", str(env["repo"]),
                      "--orders-dir", str(env["orders"]), "--once"])
    finally:
        held.close()
    assert rc == 0
    assert "worker" in capsys.readouterr().out


def test_cli_has_no_job_cmd_flag():
    src = SCRIPT.read_text()
    assert "--job-cmd" not in src
    with pytest.raises(SystemExit):
        vw.main(["--db", "x", "--job-cmd", "evil"])


# ----------------------------------------------------------- static check


def test_source_has_no_dangerous_calls():
    src = SCRIPT.read_text()
    for needle in ("shell=True", "os.system", "eval(", "exec("):
        assert needle not in src, needle
