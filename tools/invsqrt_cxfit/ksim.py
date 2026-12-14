"""invsqrt 電路的快速全 x 模擬（位元切片，C 核心 ksim.c）。

一次模擬全部 3,133,452 個 x 約 0.5 秒（單核）。量測結果（HMR）用雜湊亂數，
同一個 seed、同一個 HMR 序號、同一個 x 會得到同一個結果，所以插入 CX 不會改變其他 HMR 的亂數。

當模組用：
    from ksim import Circuit, Sim
    cir = Circuit.from_file("電路.kmb")
    sim = Sim(cir.xq)
    res = sim.run(cir.ops(), nb=cir.nb, seed=1)
命令列（自我檢查，印出 Toffoli、margin、成本）：
    .venv/bin/python tools/invsqrt_cxfit/ksim.py 電路.kmb [--seeds 3]
"""

import argparse
import ctypes
import io
import math
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = ROOT / "out" / "invsqrt_cxfit"

N_P = 10
WIDTH = 2 * N_P + 2
MAX_X = 3 * (2**N_P - 2) ** 2  # 3,133,452
W = (MAX_X + 63) // 64
MASK64 = (1 << 64) - 1
UNIT = 2.0**-64  # 相位單位：2^-64 圈

OPC = {"X": 0, "CX": 1, "CCX": 2, "CZ": 3, "Z": 4, "CCZ": 5, "SWAP": 6, "CSWAP": 7, "HMR": 8,
       "BIT_INVERT": 9, "NEG": 10, "Z_POW": 11, "ROT": 12, "PUSH_CONDITION": 13, "POP_CONDITION": 14}
TOFFOLI_OPS = ("CCX", "CCZ", "CSWAP")


# ---------------------------------------------------------------- C 核心


def _load_lib():
    so = OUT / "ksim.so"
    src = HERE / "ksim.c"
    OUT.mkdir(parents=True, exist_ok=True)
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        tmp = OUT / f"ksim.{time.time_ns()}.so"
        subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(src), "-o", str(tmp)], check=True)
        tmp.replace(so)
    lib = ctypes.CDLL(str(so))
    p = ctypes.c_void_p
    lib.simulate.argtypes = [p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64,
                             p, p, ctypes.c_int, ctypes.c_uint64, p, p, p, p, p, ctypes.c_int, p, p, p, ctypes.c_int]
    lib.simulate.restype = ctypes.c_int
    lib.eval_margin.argtypes = [p, p, ctypes.c_int, ctypes.c_int, ctypes.c_int64, p, p, p, p, p]
    lib.eval_margin.restype = ctypes.c_int64
    lib.track.argtypes = [p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64,
                          p, p, ctypes.c_int, ctypes.c_uint64, ctypes.c_int, p, ctypes.c_int, p,
                          p, ctypes.c_int, p, p]
    lib.track.restype = None
    lib.track_del.argtypes = [p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64,
                              p, p, ctypes.c_int, ctypes.c_uint64, ctypes.c_int, p, ctypes.c_int, p]
    lib.track_del.restype = ctypes.c_int
    return lib


LIB = _load_lib()


def _ptr(a):
    return None if a is None else a.ctypes.data_as(ctypes.c_void_p)


# ---------------------------------------------------------------- 電路文字


def half_turns_to_units(half_turns):
    """半圈 → 2^-64 圈的整數（和官方驗證程式同一個算法）。"""
    n, d = Fraction(half_turns).as_integer_ratio()
    return (((n << 64) // d + 1) >> 1) & MASK64


def units_to_text(units):
    """2^-64 圈的整數 → Z_POW 的半圈十進位字串（精確）。"""
    f = Fraction(int(units) % 2**64, 2**63)
    k = f.denominator.bit_length() - 1
    if k == 0:
        return f"{f.numerator}.0"
    whole, rest = divmod(f.numerator, f.denominator)
    return f"{whole}.{str(rest * 5**k).rjust(k, '0').rstrip('0')}"


def is_rotation_line(line):
    if not line.startswith("Z_POW"):
        return False
    return Fraction(line.split()[2]) % Fraction(1, 4) != 0


class Circuit:
    """kmx 文字的電路：decl（REGISTER 宣告）+ body（指令行）。編輯就是改 body 這個 list。"""

    def __init__(self, decl, body):
        self.decl = list(decl)
        self.body = list(body)
        self.xq = np.array([int(l.split()[1][1:]) for l in self.decl if l.startswith("APPEND_TO_REGISTER")],
                           dtype=np.int32)
        assert len(self.xq) == WIDTH

    @classmethod
    def from_file(cls, path):
        import kickmix as km
        text = io.StringIO()
        km.Circuit.from_file(str(path)).to_file(text, format="kmx")
        lines = [l for l in text.getvalue().splitlines() if l.strip()]
        decl = [l for l in lines if l.startswith(("REGISTER", "APPEND_TO_REGISTER"))]
        return cls(decl, [l for l in lines if not l.startswith(("REGISTER", "APPEND_TO_REGISTER"))])

    def copy(self):
        return Circuit(self.decl, self.body)

    def to_km(self):
        import kickmix as km
        return km.Circuit("\n".join(self.decl + self.body))

    def write(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.to_km().to_file(str(path), format="kmb" if path.suffix == ".kmb" else "kmx")

    # ---- 編譯成 C 核心吃的指令陣列

    def compile(self):
        """回傳 (ops[n,5] int32, nb, nq, rot_lines, theta_units)。"""
        return compile_lines(self.body)

    def rot_lines(self):
        return [i for i, l in enumerate(self.body) if is_rotation_line(l)]


def compile_lines(body):
    ops = np.full((len(body), 5), -1, dtype=np.int32)
    nb = 0
    nq = 0
    rot_lines, theta = [], []
    depth = 0
    for i, line in enumerate(body):
        t = line.split()
        cond = -1
        if len(t) >= 3 and t[-2] == "if":
            cond = int(t[-1][1:])
            nb = max(nb, cond + 1)
            t = t[:-2]
        name = t[0]
        row = ops[i]
        row[4] = cond
        if name == "Z_POW":
            q = int(t[1][1:])
            a = Fraction(t[2]) % 2
            if a % Fraction(1, 4) == 0:
                row[0], row[1], row[2] = OPC["Z_POW"], q, int(a * 4)
            else:
                if cond >= 0 or depth:
                    raise ValueError(f"第 {i} 行：條件式 rotation 不支援")
                row[0], row[1] = OPC["ROT"], q
                rot_lines.append(i)
                theta.append(half_turns_to_units(a))
            nq = max(nq, q + 1)
        elif name == "HMR":
            row[0], row[1], row[2] = OPC["HMR"], int(t[1][1:]), int(t[2][1:])
            nb = max(nb, row[2] + 1)
            nq = max(nq, row[1] + 1)
        elif name == "BIT_INVERT":
            row[0], row[1] = OPC["BIT_INVERT"], int(t[1][1:])
            nb = max(nb, row[1] + 1)
        elif name in ("NEG", "POP_CONDITION", "PUSH_CONDITION"):
            row[0] = OPC[name]
            depth += {"PUSH_CONDITION": 1, "POP_CONDITION": -1}.get(name, 0)
        else:
            row[0] = OPC[name]
            for j, tok in enumerate(t[1:]):
                row[1 + j] = int(tok[1:])
                nq = max(nq, row[1 + j] + 1)
    assert depth == 0
    return ops, nb, nq, rot_lines, np.array(theta, dtype=np.uint64)


# ---------------------------------------------------------------- 參考值（快取）


def reference():
    """每個 x 的 (target, tol)，單位 2^-64 圈。第一次算約 5 秒，之後讀快取。"""
    path = OUT / "reference.npz"
    if path.exists():
        d = np.load(path)
        return d["target"], d["tol"]
    rs = [math.isqrt((1 << 130) // x) for x in range(1, MAX_X + 1)]
    target = np.array([((r + 1) >> 1) & MASK64 for r in rs], dtype=np.uint64)
    tol = np.array([min(r >> 25, 1 << 63) for r in rs], dtype=np.uint64)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(path, target=target, tol=tol)
    return target, tol


def x_planes(xs):
    """xin[i][W]：x 的第 i 個 bit 的位元面（xs = 每個位置的 x 值；最後一個字補 0）。"""
    n = len(xs)
    w = (n + 63) // 64
    full = np.zeros(w * 64, dtype=np.uint64)
    full[:n] = xs
    planes = np.zeros((WIDTH, w), dtype=np.uint64)
    for i in range(WIDTH):
        bits = ((full >> np.uint64(i)) & np.uint64(1)).astype(np.uint8)
        planes[i] = np.packbits(bits, bitorder="little").view(np.uint64)
    return planes


def unpack(plane):
    """位元面（uint64[W]）→ bool[MAX_X]。"""
    return np.unpackbits(plane.view(np.uint8), bitorder="little", count=MAX_X).astype(bool)


# ---------------------------------------------------------------- 模擬


class Sim:
    """xs=None：全部 x（1..MAX_X）。給 xs（x 值的陣列）就只模擬那些 x（取樣用，快）。"""

    def __init__(self, xq, xs=None):
        self.xq = np.ascontiguousarray(xq, dtype=np.int32)
        target, tol = reference()
        if xs is None:
            xs = np.arange(1, MAX_X + 1, dtype=np.uint64)
            self.target, self.tol = target, tol
        else:
            xs = np.asarray(xs, dtype=np.uint64)
            self.target = np.ascontiguousarray(target[xs.astype(np.int64) - 1])
            self.tol = np.ascontiguousarray(tol[xs.astype(np.int64) - 1])
        self.xs = xs
        self.n = len(xs)
        self.W = (self.n + 63) // 64
        self.xin = x_planes(xs)
        nblk = (self.W + 255) // 256
        # early 模式的塊順序：頭（小 x，各種 k）、尾（最大 x，餘裕最小）、中間，其他照順序
        first = list(dict.fromkeys(b for b in (0, nblk - 1, nblk // 2, nblk // 4, 3 * nblk // 4, 1) if b < nblk))
        self.order = np.array(first + [b for b in range(nblk) if b not in first], dtype=np.int32)

    def run(self, compiled, seed=1, dump_at=None, hashes=False, early=False):
        """compiled = Circuit.compile() 的結果。回傳 dict。"""
        ops, nb, nq, rot_lines, theta = compiled
        ops = np.ascontiguousarray(ops)
        nrot = len(rot_lines)
        W = self.W
        site = np.zeros((nrot, W), dtype=np.uint64)
        phase = np.zeros((3, W), dtype=np.uint64)
        bad = np.zeros(W, dtype=np.uint64)
        counts = np.zeros(4, dtype=np.uint64)
        nd = 0 if dump_at is None else len(dump_at)
        dump = np.zeros((nd, nq, W), dtype=np.uint64) if nd else None
        dump_idx = np.ascontiguousarray(dump_at, dtype=np.int32) if nd else None
        hs = np.zeros((len(ops), 2), dtype=np.uint64) if hashes else None
        stopped = LIB.simulate(_ptr(ops), len(ops), nq, nb, W, self.n, _ptr(self.xin), _ptr(self.xq), WIDTH,
                               seed, _ptr(site), _ptr(phase), _ptr(bad), _ptr(counts), _ptr(dump_idx), nd,
                               _ptr(dump), _ptr(hs), _ptr(self.order) if early else None, int(early))
        return {"site": site, "phase": phase, "bad": bad, "nbad": int(counts[3]), "stopped": bool(stopped),
                "toffoli": float(counts[0]) / self.n, "t": float(counts[1]) / self.n, "nrot": nrot,
                "theta": theta, "dump": dump, "hashes": hs, "nq": nq}

    def track(self, compiled, ins_pos, ins_ops, chk_at=None, seed=1):
        """原本 vs「在第 ins_pos 條之前插入 ins_ops」同步跑。

        chk_at=None：回傳 dmask[nops+1]（每條指令之前，哪些 qubit 在兩份狀態裡不同）。
        給 chk_at：回傳 (dump0, dump1)，[nchk][nq][W]，在那些指令之前的兩份狀態。
        """
        ops, nb, nq, _, _ = compiled
        ops = np.ascontiguousarray(ops)
        ins = np.ascontiguousarray(ins_ops, dtype=np.int32).reshape(-1, 5)
        if chk_at is None:
            dmask = np.zeros(len(ops) + 1, dtype=np.uint64)
            LIB.track(_ptr(ops), len(ops), nq, nb, self.W, self.n, _ptr(self.xin), _ptr(self.xq), WIDTH, seed,
                      ins_pos, _ptr(ins), len(ins), _ptr(dmask), None, 0, None, None)
            return dmask
        chk = np.ascontiguousarray(chk_at, dtype=np.int32)
        d0 = np.zeros((len(chk), nq, self.W), dtype=np.uint64)
        d1 = np.zeros((len(chk), nq, self.W), dtype=np.uint64)
        LIB.track(_ptr(ops), len(ops), nq, nb, self.W, self.n, _ptr(self.xin), _ptr(self.xq), WIDTH, seed,
                  ins_pos, _ptr(ins), len(ins), None, _ptr(chk), len(chk), _ptr(d0), _ptr(d1))
        return d0, d1

    def track_del(self, compiled, del_pos, seed=1):
        """跳過第 del_pos 條 CCX，之後貪心地跳過「能讓狀態回到原本」的 CCX（只能用在取樣 ≤ 16384 個 x）。

        回傳 (刪掉的指令位置 list, 結尾還不同的 qubit 遮罩)。
        """
        ops, nb, nq, _, _ = compiled
        ops = np.ascontiguousarray(ops)
        deleted = np.zeros(64, dtype=np.int32)
        end = ctypes.c_uint64(0)
        nd = LIB.track_del(_ptr(ops), len(ops), nq, nb, self.W, self.n, _ptr(self.xin), _ptr(self.xq), WIDTH,
                           seed, del_pos, _ptr(deleted), 64, ctypes.byref(end))
        assert nd >= 0, "取樣太大（要 ≤ 16384 個 x）"
        return [int(v) for v in deleted[:min(nd, 64)]], int(end.value)

    def margin(self, res, theta=None, want_err=False):
        """最小餘裕（2^-64 圈，可為負）與最差的 x 索引；want_err 時多回傳每個 x 的誤差。"""
        theta = np.ascontiguousarray(res["theta"] if theta is None else theta, dtype=np.uint64)
        site = np.ascontiguousarray(res["site"])
        err = np.zeros(self.n, dtype=np.int64) if want_err else None
        worst = ctypes.c_int64(-1)
        m = LIB.eval_margin(_ptr(site), _ptr(res["phase"]), len(theta), self.W, self.n, _ptr(theta),
                            _ptr(self.target), _ptr(self.tol), _ptr(err), ctypes.byref(worst))
        return (m, worst.value, err) if want_err else (m, worst.value)


def rotation_t(margin_units, n_rot):
    """每個 rotation 的 T 數（官方公式）。"""
    eps = math.pi * margin_units * UNIT / n_rot
    return 0.56 * math.log2(1 / eps) + 5.3


def cost(nq, toffoli, t, n_rot, margin_units):
    """官方成本 = Q × (Toffoli + T/4)。margin ≤ 0 回傳 inf。"""
    if n_rot and margin_units <= 0:
        return float("inf")
    t_total = t + (n_rot * rotation_t(margin_units, n_rot) if n_rot else 0)
    return nq * (toffoli + t_total / 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("circuit")
    ap.add_argument("--seeds", type=int, default=2)
    args = ap.parse_args()
    cir = Circuit.from_file(args.circuit)
    comp = cir.compile()
    sim = Sim(cir.xq)
    prev = None
    for seed in range(1, args.seeds + 1):
        t0 = time.time()
        res = sim.run(comp, seed=seed)
        dt = time.time() - t0
        m, wx = sim.margin(res)
        c = cost(res["nq"], res["toffoli"], res["t"], res["nrot"], m)
        print(f"seed {seed}：{dt:.2f} 秒，壞 x {res['nbad']}，Toffoli {res['toffoli']:.4f}，T {res['t']:.4f}，"
              f"rotation {res['nrot']}，min_margin {m * UNIT:.4e} 圈（x={wx + 1}），成本 {c:.3f}")
        key = (res["site"].tobytes(), res["phase"].tobytes())
        if prev is not None:
            print("   site/phase 與上一個 seed 相同：", key == prev)
        prev = key


if __name__ == "__main__":
    main()
