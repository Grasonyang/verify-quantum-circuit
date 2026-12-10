"""快速檢查（smoke test）：花幾秒擋掉壞掉的提交，再去跑幾分鐘的官方驗證。

用法：
    .venv/bin/python scripts/smoke.py <invsqrt|dqi|dfthcsos> <提交檔或資料夾> [--json 結果.json]

每一題都先做 Kaggle metric 的格式檢查（不過的話上傳會被拒）：
    - 只能用白名單裡的指令
    - qubit／bit 編號 < 699,050
    - register 數上限：invsqrt 1 個（只有 x），dqi n+m 個，每個 angle 電路 128 個
    - 每個 register 都要有名字
    - 必須是一般檔案（不能是 link）
    - dfthcsos：angle_k_0 … angle_k_<n-1> 各一個，submission.npz 的 dtype 與形狀
然後各題再做一個快檢：
    - invsqrt：抽 32768 個 x 模擬，檢查 x 還原、scratch 歸零、相位誤差在容許範圍內
    - dfthcsos：官方驗證程式每個 address 只跑 1 個 shot（約 6 秒）
    - dqi：只檢查 register 的名稱、種類與寬度（不模擬）

dqi 會載入整個電路（完整大小的 dqi 約數 GB），所以 dqi 一律經過 scripts/dqi_queue.sh 排隊。

通過時 exit 0，不通過 exit 1。

格式檢查的規則照 Kaggle 官方 metric notebook `metric/google-quantum-ai-metric`
的 read_circuit／read_npz 改寫（issue #5 整理過）。
"""

import argparse
import json
import math
import os
import stat
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = Path.home() / ".datasets/google-vqcc/data"
# 官方驗證程式放在比賽資料裡，加進 import 路徑就能 import invsqrt、dqi、dfthcsos。
sys.path.append(str(DATA / "verifiers"))

import kickmix as km  # noqa: E402

# ---- Kaggle metric 的規則 ----

ALLOWED_INSTRUCTIONS = {
    "X", "CX", "CCX", "Z", "CZ", "CCZ", "Z_POW", "NEG", "SWAP", "CSWAP", "R", "HMR",
    "BIT_INVERT", "BIT_STORE0", "BIT_STORE1", "PUSH_CONDITION", "POP_CONDITION",
    "INFO_TAG", "DEBUG_PRINT",
}
MAX_QUBIT_OR_BIT_ID = 2**30 // 1536  # 699,050
MAX_NPZ_BYTES = 2**26

# 抽樣模擬的 shot 數（256 的倍數）。
INVSQRT_SAMPLE_SHOTS = 32768


class SmokeFail(Exception):
    """快檢沒過。訊息說明是哪一項。"""


def check_regular_file(path):
    """metric 只收一般檔案：不能是 symlink 或特殊檔案。

    hard link 不檢查：上傳前會打包成 zip，zip 裡不會有 hard link。
    """
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise SmokeFail(f"{path} 必須是一般檔案（不能是 symlink 或特殊檔案）")


def read_circuit(path, max_registers):
    """載入電路並做 metric 的格式檢查，回傳 kickmix.Circuit。"""
    if path.suffix not in (".kmb", ".kmx"):
        raise SmokeFail(f"{path.name} 的副檔名必須是 .kmb 或 .kmx")
    check_regular_file(path)
    try:
        circuit = km.Circuit.from_file(path, format=path.suffix[1:])
    except (ValueError, RuntimeError, OSError) as err:
        raise SmokeFail(f"{path.name} 讀不進來：{err}")

    unsupported = set(circuit.operation_statistics()) - ALLOWED_INSTRUCTIONS
    if unsupported:
        raise SmokeFail(f"{path.name} 用了不允許的指令 {sorted(unsupported)}")

    largest_id = max(circuit.num_qubits, circuit.num_bits) - 1
    if largest_id >= MAX_QUBIT_OR_BIT_ID:
        raise SmokeFail(f"{path.name} 的 qubit／bit 編號 {largest_id} 超過上限 {MAX_QUBIT_OR_BIT_ID - 1}")

    if circuit.num_registers > max_registers:
        raise SmokeFail(f"{path.name} 有 {circuit.num_registers} 個 register，超過這題的上限 {max_registers}")

    for name in circuit.register_data:
        if not isinstance(name, str):
            raise SmokeFail(f"{path.name} 有沒有名字的 register（每個 register 都要有 REGISTER 行）")
    return circuit


def check_npz(path, spec):
    """照 metric 檢查 npz：每個陣列都是 format 1.0、一般數字 dtype、形狀對、總大小不超過上限。

    spec：名稱 → (允許的 dtype 種類, 形狀)。形狀裡的字串是「任意正整數，但同名的要一樣」。
    """
    check_regular_file(path)
    dims = {}
    total = 0
    with zipfile.ZipFile(path) as archive:
        members = {name.removesuffix(".npy"): name for name in archive.namelist()}
        for key, (kinds, expected_shape) in spec.items():
            if key not in members:
                raise SmokeFail(f"{path.name} 缺少 {key}")
            with archive.open(members[key]) as member:
                if np.lib.format.read_magic(member) != (1, 0):
                    raise SmokeFail(f"{path.name} 的 {key} 不是 .npy format 1.0（請用 numpy.savez 存）")
                shape, _, dtype = np.lib.format.read_array_header_1_0(member)
            plain = dtype.names is None and dtype.subdtype is None and dtype.byteorder != ">"
            if dtype.kind not in kinds or not plain:
                raise SmokeFail(f"{path.name} 的 {key} dtype 是 {dtype}，不是 {kinds!r} 類的一般數字")
            ok = len(shape) == len(expected_shape)
            if ok:
                for size, expected in zip(shape, expected_shape):
                    if isinstance(expected, str):
                        expected = dims.setdefault(expected, size)
                    if size <= 0 or size != expected:
                        ok = False
            if not ok:
                raise SmokeFail(f"{path.name} 的 {key} 形狀是 {shape}，應該是 {expected_shape}（{dims}）")
            total += math.prod(shape) * dtype.itemsize
    if total > MAX_NPZ_BYTES:
        raise SmokeFail(f"{path.name} 的陣列共 {total:,} bytes，超過上限 {MAX_NPZ_BYTES:,}")


# ---- invsqrt ----


def smoke_invsqrt(path):
    from invsqrt import verify_submission_invsqrt as inv

    circuit = read_circuit(path, max_registers=1)
    spec = inv.ProblemSpecInvSqrt.for_n_p(10)
    try:
        x_reg, scratch = inv.validate_registers(circuit, spec)
    except ValueError as err:
        raise SmokeFail(f"register 不符合規定：{err}")

    # 抽樣的 x：頭尾各 64 個（最小與最大的 x 最容易出錯），其餘隨機。
    rng = np.random.default_rng(12345)
    n_edge = 64
    head = np.arange(1, n_edge + 1)
    tail = np.arange(spec.max_x - n_edge + 1, spec.max_x + 1)
    middle = rng.integers(1, spec.max_x + 1, size=INVSQRT_SAMPLE_SHOTS - 2 * n_edge)
    xs_all = np.concatenate([head, tail, middle]).astype(np.uint64)
    target, tol = inv.reference_values(spec, xs_all)

    batch = 256
    sim = km.Simulator(batch_size=batch, debug_print=False, counting_operations=True, seed=1)
    min_margin = 1 << 64
    for start in range(0, len(xs_all), batch):
        xs = xs_all[start:start + batch]
        sim.clear_for_shot()
        sim.write_across_shots(x_reg, inv.to_bits(xs, spec.width))
        sim.do(circuit)

        # 1. x 要還原
        if not np.array_equal(inv.from_bits(sim.read_across_shots(x_reg)), xs):
            raise SmokeFail("x 沒有還原")
        # 2. 其他 qubit 要回到 |0>
        if len(scratch):
            dirty = sim.read_across_shots(scratch).any(axis=1)
            if dirty.any():
                raise SmokeFail(f"scratch qubit {scratch[int(np.argmax(dirty))]} 沒有回到 |0>")
        # 3. 相位誤差（單位 2^-64 圈）要在容許範圍內，算法同官方驗證程式
        theta = np.array([inv.half_turns_to_units(sim.read_shot_phase(i)) for i in range(batch)],
                         dtype=np.uint64)
        allowed = tol[start:start + batch]
        error = (theta - target[start:start + batch]).view(np.int64)
        used = np.abs(error).view(np.uint64)
        bad = np.flatnonzero(used > allowed)
        if len(bad):
            i = bad[0]
            raise SmokeFail(f"x={xs[i]} 的相位誤差 {error[i] / 2**64:.3e} 圈超過容許的 {allowed[i] / 2**64:.3e}")
        min_margin = min(min_margin, int((allowed - used).min()))

    # 用抽樣估計成本（官方驗證程式用全部 x，所以只是估計）。
    stats = sim.operation_statistics()
    n = len(xs_all)
    toffoli = stats.num_toffoli_like / n
    t_count = stats.num_t_like / n
    n_rot = stats.num_z_pow(min_clifford_hierarchy_level=4) / n
    if n_rot:
        eps = math.pi * min_margin / 2**64 / n_rot
        t_count += n_rot * inv.rotation_t_count(eps)
    c = toffoli + t_count / 4
    return {
        "checks": "格式、register、抽樣模擬",
        "sample_shots": n,
        "num_qubits": circuit.num_qubits,
        "toffoli_per_shot": toffoli,
        "rotation_per_shot": n_rot,
        "est_cost": circuit.num_qubits * c,
    }


# ---- dfthcsos ----


def smoke_dfthcsos(path):
    from dfthcsos import verify as dverify
    from dfthcsos.scoreinfra.reference import ORBITALS

    if not path.is_dir():
        raise SmokeFail("dfthcsos 的提交必須是資料夾")
    files = list(path.glob("angle_k_*.km[xb]"))
    stems = sorted(f.stem for f in files)
    expected = sorted(f"angle_k_{k}" for k in range(len(files)))
    if not files or stems != expected:
        raise SmokeFail("資料夾裡必須剛好有 angle_k_0 … angle_k_<n-1> 各一個（.kmx 或 .kmb）")
    by_stem = {f.stem: f for f in files}
    circuits = [read_circuit(by_stem[f"angle_k_{k}"], dverify.QUBIT_CAP) for k in range(len(files))]

    npz_path = path / "submission.npz"
    if not npz_path.exists():
        raise SmokeFail("資料夾裡沒有 submission.npz")
    npz_spec = {
        "U": ("f", ("R", "B", ORBITALS)),
        "W": ("f", ("R", "B", "C")),
        "H2_I": ("f", ("R", "C")),
        "H1_I": ("f", ()),
        "Hsym_lower": ("f", (ORBITALS * (ORBITALS + 1) // 2,)),
        "tree_edges": ("iu", (ORBITALS - 1, 2)),
    }
    check_npz(npz_path, npz_spec)
    with np.load(npz_path, allow_pickle=False) as npz:
        arrays = {key: np.array(npz[key]) for key in npz_spec}
    tree_edges = arrays.pop("tree_edges")

    # 官方驗證程式，每個 address 只跑 1 個 shot（正式驗證是 64 個）。
    try:
        result = dverify.verify(circuits, arrays, tree_edges, shots_per_address=1)
    except (AssertionError, ValueError, RuntimeError, KeyError) as err:
        raise SmokeFail(f"官方驗證程式（1 shot/address）拒絕：{err}")
    return {
        "checks": "格式、npz、官方驗證程式 1 shot/address",
        "num_circuits": len(circuits),
        "num_qubits": result["num_qubits"],
        "toffoli_count": result["toffoli_count"],
        "est_cost": result["score"],
    }


# ---- dqi ----


def smoke_dqi(path):
    from dqi import verify_submission_dqi as dqi

    spec = dqi.ProblemSpecDQI.benchmark_instance()
    circuit = read_circuit(path, max_registers=spec.n + spec.m)
    try:
        dqi.validate_registers(circuit, spec)
    except ValueError as err:
        raise SmokeFail(f"register 不符合規定：{err}")
    stats = circuit.operation_statistics()
    return {
        "checks": "格式、register（不模擬）",
        "num_qubits": circuit.num_qubits,
        "num_bits": circuit.num_bits,
        "max_toffoli_count": stats.num_toffoli_like,
    }


SMOKES = {"invsqrt": smoke_invsqrt, "dfthcsos": smoke_dfthcsos, "dqi": smoke_dqi}


def main():
    parser = argparse.ArgumentParser(description="提交的快速檢查（格式 + 快檢）")
    parser.add_argument("task", choices=sorted(SMOKES))
    parser.add_argument("submission", type=Path)
    parser.add_argument("--json", type=Path, help="把結果寫成 JSON 檔")
    args = parser.parse_args()

    # 用 absolute() 而不是 resolve()：resolve() 會把 symlink 解開，就檢查不到了
    path = args.submission.absolute()

    # dqi 會載入整個電路：還沒排隊就去 dqi 佇列排隊，拿到鎖後重新執行自己。
    if args.task == "dqi" and not os.environ.get("VQCC_DQI_LOCKED"):
        queue = str(ROOT / "scripts/dqi_queue.sh")
        os.execv(queue, [queue, sys.executable, *sys.argv])

    start = time.monotonic()
    try:
        if not path.exists():
            raise SmokeFail(f"找不到提交：{path}")
        result = {"status": "PASS", **SMOKES[args.task](path)}
    except SmokeFail as err:
        result = {"status": "FAIL", "error": str(err)}
    result["seconds"] = round(time.monotonic() - start, 2)

    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.json:
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    sys.exit(0 if result["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
