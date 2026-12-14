"""kind (b)：在前半段插入一個免費的 CX／X（改變之後的進位與捨入），在後半段把它還原，看最小餘裕。

對每個「第一刀」(位置 p、目標線 t、控制線 c 或常數)：
  1. 取樣（約 1.6 萬個 x）同步跑「原本」與「插入後」兩份狀態，記下每個時間點哪些線不同（dmask）。
  2. 在 rotation 之後找「只剩 ≤ maxd 條線不同」的時間點；如果每條不同的線的差值都能寫成
     其他線的 XOR（+常數），那裡插幾個 CX／X 就能回到原本的軌跡 = 一個候選編輯。
     如果差異自己消失（被量測丟掉後重算），就不需要還原。
  3. 候選編輯對全部 3,133,452 個 x 模擬：x 要還原、scratch 要歸零；通過的重解角度 LP，記下最小餘裕。

用法：
  .venv/bin/python tools/invsqrt_cxfit/kind_b.py scan 電路.kmb --lo 2043 --hi 10577 \\
      --out out/invsqrt_cxfit/kind_b/run1 --workers 12
  （可重跑：已完成的 chunk 會跳過。結果一行一個 JSON 寫在 <out>/results.jsonl。）
  .venv/bin/python tools/invsqrt_cxfit/kind_b.py report out/invsqrt_cxfit/kind_b/run1
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ksim import MAX_X, OPC, UNIT, Circuit, Sim, cost  # noqa: E402
from margin import SCALE, fit, gather, solve_lp  # noqa: E402

G = {}


# ---------------------------------------------------------------- 指令的讀寫資訊


def op_meta(ops):
    """每條指令：reads（當控制或被相位閘讀到的線）、writes（值被改的線）、depth（執行前的條件深度）。"""
    n = len(ops)
    reads, writes = [()] * n, [()] * n
    depth = np.zeros(n + 1, dtype=np.int32)
    d = 0
    for k in range(n):
        o, a, b, c, cond = (int(v) for v in ops[k])
        depth[k] = d
        if o == OPC["X"]:
            writes[k] = (a,)
        elif o == OPC["CX"]:
            reads[k], writes[k] = (a,), (b,)
        elif o == OPC["CCX"]:
            reads[k], writes[k] = (a, b), (c,)
        elif o in (OPC["CZ"],):
            reads[k] = (a, b)
        elif o in (OPC["Z"], OPC["Z_POW"], OPC["ROT"]):
            reads[k] = (a,)
        elif o == OPC["CCZ"]:
            reads[k] = (a, b, c)
        elif o == OPC["SWAP"]:
            reads[k], writes[k] = (a, b), (a, b)
        elif o == OPC["CSWAP"]:
            reads[k], writes[k] = (a, b, c), (b, c)
        elif o == OPC["HMR"]:
            reads[k], writes[k] = (a,), (a,)
        elif o == OPC["PUSH_CONDITION"]:
            d += 1
        elif o == OPC["POP_CONDITION"]:
            d -= 1
    depth[n] = d
    return reads, writes, depth


def value_hashes(sim_s, comp, positions):
    """取樣模擬，回傳每個 position（執行該指令之前）每條線的值的雜湊：dict[p] -> uint64[nq]。

    只用來「去重」（值相同的控制線只試一條、全 0 的線不試），不影響正確性。
    """
    ops, nq = comp[0], comp[2]
    hs = sim_s.run(comp, seed=1, hashes=True)["hashes"]
    # 初值：x 的線還沒被寫過，用「線編號 + 1」當標記；scratch 一開始是 0
    cur = np.arange(1, nq + 1, dtype=np.uint64)
    xset = set(sim_s.xq.tolist())
    for q in range(nq):
        if q not in xset:
            cur[q] = G["zero_hash"]
    _, writes, _ = G["meta"]
    out = {}
    want = set(positions)
    for k in range(len(ops) + 1):
        if k in want:
            out[k] = cur.copy()
        if k == len(ops):
            break
        for j, q in enumerate(writes[k]):
            cur[q] = hs[k, j]
    return out


def first_edits(ops, lo, hi, vh_fn):
    """列舉 [lo, hi) 裡的第一刀 (p, t, c)；c = -1 表示 X t。

    兩個深度 0 的位置之間如果沒有指令「讀 t」或「寫 c」，插在哪裡都一樣，只留第一個。
    控制線的值相同（雜湊相同）的也只留一個。
    """
    reads, writes, depth = G["meta"]
    nq = G["nq"]
    zero_pos = [k for k in range(lo, hi) if depth[k] == 0]
    vh = vh_fn(zero_pos)
    # last_read[q]、last_write[q]：到目前為止最後一次讀／寫的指令位置
    last_read = np.full(nq, -1)
    last_write = np.full(nq, -1)
    rep_t = np.full(nq, -2)       # 上一次列舉 X t 的位置
    rep_ct = np.full((nq, nq), -2)
    edits = []
    for k in range(lo, hi):
        if depth[k] == 0:
            h = vh[k]
            for t in range(nq):
                if last_read[t] >= rep_t[t]:
                    edits.append((k, t, -1))
                    rep_t[t] = k
                seen = {int(h[t])}  # c 的值等於 t 的值也跳過（會把 t 清成 0，另外算）
                for c in range(nq):
                    if c == t:
                        continue
                    if max(last_read[t], last_write[c]) < rep_ct[c, t]:
                        continue
                    rep_ct[c, t] = k
                    hv = int(h[c])
                    if hv in seen or hv == G["zero_hash"]:
                        continue
                    seen.add(hv)
                    edits.append((k, t, c))
        for q in reads[k]:
            last_read[q] = k
        for q in writes[k]:
            last_write[q] = k
    return edits


# ---------------------------------------------------------------- GF(2)：差值能不能用其他線的 XOR 表示


def to_int(plane):
    return int.from_bytes(plane.tobytes(), "little")


def solve_span(vectors, target):
    """target = XOR_{i∈S} vectors[i]？回傳 S（list）或 None。vectors：[(名稱, 整數)]。"""
    pivots = {}  # 最低位 → (值, 組合 set)
    for name, v in vectors:
        combo = {name}
        while v:
            low = v & -v
            if low not in pivots:
                pivots[low] = (v, combo)
                break
            pv, pc = pivots[low]
            v ^= pv
            combo = combo ^ pc
    combo = set()
    v = target
    while v:
        low = v & -v
        if low not in pivots:
            return None
        pv, pc = pivots[low]
        v ^= pv
        combo = combo ^ pc
    return sorted(combo)


# ---------------------------------------------------------------- 一個第一刀 → 候選編輯 → 全 x 驗證


def ins_ops_of(t, c):
    if c < 0:
        return [[OPC["X"], t, -1, -1, -1]]
    return [[OPC["CX"], c, t, -1, -1]]


def apply_edit(ops, inserts):
    """inserts：[(原本的位置 p, [op 列...])]，回傳新的 ops 陣列。"""
    parts, prev = [], 0
    for p, rows in sorted(inserts, key=lambda z: z[0]):
        parts.append(ops[prev:p])
        parts.append(np.array(rows, dtype=np.int32).reshape(-1, 5))
        prev = p
    parts.append(ops[prev:])
    return np.ascontiguousarray(np.vstack(parts))


def edit_lines(body, inserts):
    """同 apply_edit，但作用在 kmx 文字行上（輸出電路用）。"""
    names = {v: k for k, v in OPC.items()}
    out, prev = [], 0
    for p, rows in sorted(inserts, key=lambda z: z[0]):
        out += body[prev:p]
        for r in rows:
            n = names[int(r[0])]
            out.append(f"X q{r[1]}" if n == "X" else f"CX q{r[1]} q{r[2]}")
        prev = p
    return out + body[prev:]


def candidates_for(p, t, c, ins=None):
    """取樣追蹤，回傳候選編輯 list[inserts]。ins：直接給第一刀的指令列（多條線的 XOR 用）。"""
    comp, sim_s, rot = G["comp"], G["sim_s"], G["rot"]
    _, _, depth = G["meta"]
    ops = comp[0]
    nq = G["nq"]
    if ins is None:
        ins = ins_ops_of(t, c)
    dmask = sim_s.track(comp, p, ins)
    later = rot[rot >= p]
    if len(later) == 0 or not dmask[later].any():
        return []  # 沒有任何 rotation 看得到差異
    r_first = int(later[np.flatnonzero(dmask[later])[0]])
    r_last = int(later[np.flatnonzero(dmask[later])[-1]])
    # 候選還原點：r_first 之後、深度 0、不同的線 ≤ maxd；同一個 dmask 連續出現只取第一個
    idx = G["pos0"][G["pos0"] > r_first]
    mm = dmask[idx]
    chg = np.concatenate([[True], mm[1:] != mm[:-1]])
    idx, mm = idx[chg], mm[chg]
    small = np.bitwise_count(mm) <= G["maxd"]
    idx = idx[small]
    reps_a = [int(k) for k in idx[idx <= r_last]]
    reps_b = [int(k) for k in idx[idx > r_last]]
    # 每一組（rotation 之間／之後）最多看 30 個時間點，取前 nrep 個「解得出還原方式」的
    reps = reps_a[:30] + reps_b[:30]
    if not reps:
        return []
    out = []
    zero_reps = [k for k in reps if dmask[k] == 0]
    if zero_reps:
        out.append([(p, ins)])  # 差異自己消失：不用還原
    reps = [k for k in reps if dmask[k] != 0]
    if not reps:
        return out
    d0, d1 = sim_s.track(comp, p, ins, chk_at=reps)
    ones = (1 << sim_s.n) - 1
    found = {True: 0, False: 0}
    for i, k in enumerate(reps):
        if found[k <= r_last] >= G["nrep"]:
            continue
        m = int(dmask[k])
        dq = [q for q in range(nq) if (m >> q) & 1]
        others = [(q, to_int(d1[i, q])) for q in range(nq) if q not in dq]
        others.append((-1, ones))
        rows = []
        ok = True
        for q in dq:
            combo = solve_span(others, to_int(d0[i, q] ^ d1[i, q]))
            if combo is None or len(combo) > G["maxcx"]:
                ok = False
                break
            rows += [[OPC["X"], q, -1, -1, -1] if w < 0 else [OPC["CX"], w, q, -1, -1] for w in combo]
        if ok:
            found[k <= r_last] += 1
            out.append([(p, ins), (k, rows)])
    return out


def evaluate(inserts):
    """全 x 驗證 + LP。回傳 dict。"""
    comp, sim = G["comp"], G["sim"]
    ops2 = apply_edit(comp[0], inserts)
    rot_shift = [r + sum(len(rows) for q, rows in inserts if q <= r) for r in comp[3]]
    comp2 = (ops2, comp[1], comp[2], rot_shift, comp[4])
    out = {"inserts": [(int(q), [[int(v) for v in r] for r in rows]) for q, rows in inserts]}
    # 便宜的預篩：先只跑取樣。相位函數沒變、或「只看最緊的幾千個 x」的 LP 上界就已經太差，就不跑全部 x。
    sim_s = G["sim_s"]
    rs = sim_s.run(comp2, seed=G["seed"])
    if rs["nbad"]:
        out["nbad"] = -1
        return out
    sig_s = hashlib.sha1(rs["site"].tobytes() + rs["phase"].tobytes()).hexdigest()[:16]
    if sig_s in G["seen_s"]:
        out.update(G["seen_s"][sig_s])
        out["dup"] = True
        return out
    _, _, err_s = sim_s.margin(rs, want_err=True)
    rows_s = G["rows_s"]
    d, ub, _ = solve_lp(gather(rs["site"], rows_s), err_s[rows_s].astype(np.float64) / SCALE,
                        sim_s.tol[rows_s].astype(np.float64) / SCALE)
    ub = -1e30 if d is None else ub * SCALE
    if ub < G["m0"] * G["stop"]:
        G["seen_s"][sig_s] = {"nbad": -2, "ub": float(ub)}
        out.update(G["seen_s"][sig_s])
        return out
    res = sim.run(comp2, seed=G["seed"], early=G["min_x"] == 0)
    out["nbad"] = res["nbad"]
    out["ub"] = float(ub)
    if res["nbad"]:
        if G["min_x"] == 0 or (res["bad"] & G["big"]).any():
            G["seen_s"][sig_s] = {"nbad": res["nbad"], "ub": float(ub)}
            return out
        # 只有 x < min_x 壞掉：假設編輯能只對大 x 生效，小 x 用基準的值（混合）
        out["hybrid"] = True
        big, base = G["big"], G["base"]
        res["site"] = (res["site"] & big) | (base["site"] & ~big)
        res["phase"] = (res["phase"] & big) | (base["phase"] & ~big)
    sig = hashlib.sha1(res["site"].tobytes() + res["phase"].tobytes()).hexdigest()[:16]
    out["sig"] = sig
    if sig == G["sig0"]:
        out["margin"] = G["m0"]
        G["seen_s"][sig_s] = {k: out[k] for k in ("nbad", "hybrid", "sig", "margin") if k in out}
        return out
    m_raw, _ = sim.margin(res)
    out["margin_raw"] = int(m_raw)
    th, m, _ = fit(sim, res["site"], res["phase"], res["theta"], start_rows=G["rows0"],
                   stop_below=G["m0"] * G["stop"])
    out["margin"] = int(m)
    if m > G["m0"]:
        out["theta"] = [int(v) for v in th]
    # 拿掉最小的 rotation 之後還過不過（餘裕要 > 基準的 0.32 倍才划算）
    if m > -(1 << 60):
        keep = G["keep_drop"]
        th2, m2, _ = fit(sim, res["site"][keep], res["phase"], res["theta"][keep], start_rows=G["rows_drop"],
                         stop_below=G["m0"] * 0.1)
        out["margin_drop"] = int(m2)
        if m2 > 0:
            out["theta_drop"] = [int(v) for v in th2]
    G["seen_s"][sig_s] = {k: out[k] for k in ("nbad", "hybrid", "sig", "margin", "margin_drop", "ub") if k in out}
    return out


def work(chunk):
    cid, edits = chunk
    results = []
    stats = {"first": len(edits), "cand": 0, "valid": 0}
    G["seen_s"].clear()  # 每個 chunk 重新去重（記憶體有界）；同一個 chunk 裡位置相近，重複最多
    for p, t, c in edits:
        try:
            cands = candidates_for(p, t, c)
        except Exception as e:  # 單一候選出錯不要拖垮整批
            results.append({"error": repr(e), "first": (p, t, c)})
            continue
        stats["cand"] += len(cands)
        for inserts in cands:
            r = evaluate(inserts)
            r["first"] = (int(p), int(t), int(c))
            if "margin" in r and not r.get("dup"):
                stats["valid"] += 1
                results.append(r)
    return cid, results, stats


# ---------------------------------------------------------------- 準備


def sample_xs(rows0, n_total=16384, seed=0, min_x=0):
    """取樣的 x：全部小 x（x < 2048，k 大的級別）、基準最緊的 x、最大的一段，其餘依級別隨機補。

    min_x > 0：只取 x ≥ min_x（找「只對大 x 成立」的編輯用）。
    """
    rng = np.random.default_rng(seed)
    parts = [np.arange(1, 2048), np.asarray(rows0) + 1, np.arange(MAX_X - 1023, MAX_X + 1)]
    have = np.unique(np.concatenate(parts))
    have = have[have >= min_x]
    parts = [have]
    need = n_total - len(have)
    edges = [e for e in (2048, 16384, 65536, 262144, 1048576) if e > min_x]
    edges = [max(min_x, 2048)] + edges[(1 if edges and edges[0] == 2048 else 0):] + [MAX_X + 1]
    per = need // (len(edges) - 1)
    for a, b in zip(edges, edges[1:]):
        parts.append(rng.integers(a, b, size=per))
    xs = np.unique(np.concatenate(parts))
    return xs.astype(np.uint64)


def setup(circuit, args):
    cir = Circuit.from_file(circuit)
    comp = cir.compile()
    sim = Sim(cir.xq)
    res = sim.run(comp, seed=args.seed)
    assert res["nbad"] == 0
    theta, m0, rows0 = fit(sim, res["site"], res["phase"], res["theta"])
    sig0 = hashlib.sha1(res["site"].tobytes() + res["phase"].tobytes()).hexdigest()[:16]
    min_x = getattr(args, "min_x", 0)
    sim_s = Sim(cir.xq, xs=sample_xs(rows0, min_x=min_x))
    # 大 x 的遮罩（索引 = x − 1）：混合評估時，x < min_x 的部分用基準的值
    big = np.zeros(MAX_X, dtype=np.uint8)
    big[max(min_x - 1, 0):] = 1
    big = np.packbits(np.concatenate([big, np.zeros(sim.W * 64 - MAX_X, dtype=np.uint8)]), bitorder="little").view(np.uint64)
    G.update(min_x=min_x, big=big, seen_s={})
    # 預篩用：取樣裡「基準最緊的 x」的位置，再加一些隨機的
    want = np.asarray(rows0, dtype=np.uint64) + np.uint64(1)
    full_pos = np.searchsorted(sim_s.xs, want)
    okm = (full_pos < sim_s.n)
    okm[okm] &= sim_s.xs[full_pos[okm]] == want[okm]
    rng = np.random.default_rng(5)
    G["rows_s"] = np.union1d(full_pos[okm], rng.choice(sim_s.n, 1500, replace=False)).astype(np.int64)
    G.update(cir=cir, comp=comp, sim=sim, sim_s=sim_s, rot=np.array(comp[3]), meta=op_meta(comp[0]),
             nq=comp[2], m0=int(m0), rows0=rows0, sig0=sig0, seen={}, seed=args.seed,
             maxd=args.maxd, nrep=args.nrep, maxcx=args.maxcx, stop=args.stop, base=res)
    G["pos0"] = np.flatnonzero(G["meta"][2] == 0)
    # 「拿掉角度最小的 rotation」的基準
    th_signed = res["theta"].view(np.int64)
    lsb = int(np.argmin(np.abs(th_signed)))
    keep = np.array([j for j in range(res["nrot"]) if j != lsb])
    _, m_drop0, rows_drop = fit(sim, res["site"][keep], res["phase"], res["theta"][keep])
    G.update(keep_drop=keep, rows_drop=rows_drop, m_drop0=int(m_drop0), lsb=lsb)
    # 全 0 的線的雜湊（去重用）：對一條 scratch 做兩次 X，第二次之後它是 0
    scratch = [q for q in range(comp[2]) if q not in set(cir.xq.tolist())][0]
    zc = (np.array([[OPC["X"], scratch, -1, -1, -1]] * 2, dtype=np.int32), 1, comp[2], [], np.zeros(0, dtype=np.uint64))
    G["zero_hash"] = int(sim_s.run(zc, seed=1, hashes=True)["hashes"][1, 0])
    return res


def scan(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = setup(args.circuit, args)
    comp = G["comp"]
    nq = G["nq"]
    base_cost = cost(nq, res["toffoli"], res["t"], res["nrot"], G["m0"])
    print(f"基準：餘裕 {G['m0'] * UNIT:.4e} 圈，成本 {base_cost:.3f}；取樣 {G['sim_s'].n} 個 x；準備 {time.time() - t0:.0f} 秒",
          flush=True)
    print(f"拿掉 rotation #{G['lsb']}（角度最小）後的基準餘裕 {G['m_drop0'] * UNIT:.4e} 圈（負的 = 不過）", flush=True)
    edits = first_edits(comp[0], args.lo, args.hi, lambda pos: value_hashes(G["sim_s"], comp, pos))
    if args.only_x:
        edits = [e for e in edits if e[2] < 0]
    print(f"第一刀 {len(edits)} 個（範圍 {args.lo}–{args.hi}）", flush=True)
    (out / "meta.json").write_text(json.dumps({"circuit": str(args.circuit), "lo": args.lo, "hi": args.hi,
                                               "m0": G["m0"], "base_cost": base_cost, "n_first": len(edits),
                                               "chunk": args.chunk}))
    chunks = [(i, edits[i:i + args.chunk]) for i in range(0, len(edits), args.chunk)]
    done_path = out / "done.txt"
    done = set(int(v) for v in done_path.read_text().split()) if done_path.exists() else set()
    chunks = [c for c in chunks if c[0] not in done]
    rng = np.random.default_rng(1)
    rng.shuffle(chunks)  # 打散，讓進度條早一點反映整個範圍
    print(f"待跑 chunk {len(chunks)}（已完成 {len(done)}）", flush=True)
    tot = {"first": 0, "cand": 0, "valid": 0}
    best = G["m0"]
    best_drop = G["m_drop0"]
    t0 = time.time()
    with mp.get_context("fork").Pool(args.workers) as pool, open(out / "results.jsonl", "a") as f, \
            open(done_path, "a") as fd:
        for n, (cid, results, stats) in enumerate(pool.imap_unordered(work, chunks)):
            for r in results:
                f.write(json.dumps(r) + "\n")
                if r.get("margin", 0) > best:
                    best = r["margin"]
                    print(f"  新最佳：餘裕 ×{best / G['m0']:.4f}  {r['inserts']}", flush=True)
                if r.get("margin_drop", -(1 << 62)) > best_drop:
                    best_drop = r["margin_drop"]
                    print(f"  少一個 rotation 的新最佳：餘裕 {best_drop * UNIT:.4e}（×{best_drop / G['m0']:.4f}）"
                          f"  {r['inserts']}", flush=True)
            f.flush()
            fd.write(f"{cid}\n")
            fd.flush()
            for k in tot:
                tot[k] += stats[k]
            if n % 20 == 0:
                el = time.time() - t0
                print(f"[{n + 1}/{len(chunks)}] {el:.0f} 秒，第一刀 {tot['first']}，候選 {tot['cand']}，"
                      f"通過 {tot['valid']}，最佳 ×{best / G['m0']:.4f}", flush=True)
    print(f"完成：第一刀 {tot['first']}，候選 {tot['cand']}，通過 {tot['valid']}，最佳餘裕 ×{best / G['m0']:.4f}")


def report(args):
    out = Path(args.out)
    meta = json.loads((out / "meta.json").read_text())
    m0 = meta["m0"]
    rows = [json.loads(l) for l in open(out / "results.jsonl")]
    ok = [r for r in rows if "margin" in r]
    by_sig = {}
    for r in ok:
        s = r.get("sig")
        if s not in by_sig or len(json.dumps(r["inserts"])) < len(json.dumps(by_sig[s]["inserts"])):
            by_sig[s] = r
    uniq = sorted(by_sig.values(), key=lambda r: -r["margin"])
    print(f"通過 {len(ok)} 個，不同的相位函數 {len(uniq)} 種；基準餘裕 {m0 * UNIT:.4e}")
    gains = np.array([r["margin"] / m0 for r in uniq])
    print("  餘裕倍數分布：" + "，".join(f">{g}: {int((gains > g).sum())}" for g in (1.0, 1.01, 1.05, 1.1, 1.2, 1.5, 2.0)))
    for r in uniq[:args.top]:
        print(f"  ×{r['margin'] / m0:.4f}  {r['inserts']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("circuit")
    s.add_argument("--lo", type=int, default=2043)
    s.add_argument("--hi", type=int, default=10577)
    s.add_argument("--out", required=True)
    s.add_argument("--workers", type=int, default=12)
    s.add_argument("--chunk", type=int, default=400)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--maxd", type=int, default=2, help="還原點最多幾條線不同")
    s.add_argument("--nrep", type=int, default=3, help="每個第一刀最多試幾個還原點（rotation 之間／之後各算）")
    s.add_argument("--maxcx", type=int, default=6, help="還原一條線最多用幾個 CX")
    s.add_argument("--stop", type=float, default=0.3, help="LP 上界低於基準 × 這個倍數就不再細算")
    s.add_argument("--only-x", action="store_true")
    s.add_argument("--min-x", type=int, default=0,
                   help="> 0：只要求 x ≥ min_x 成立；小 x 壞掉的編輯用「小 x 維持基準」的混合方式評估（標記 hybrid）")
    s.set_defaults(func=scan)
    r = sub.add_parser("report")
    r.add_argument("out")
    r.add_argument("--top", type=int, default=30)
    r.set_defaults(func=report)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
