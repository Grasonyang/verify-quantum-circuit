"""分段重播官方 dqi 驗證：記憶體 ≤ 4 GiB，找出失敗的 shot（issue #22）。

官方驗證程式把整個電路載入（d856de9b 要約 9.3 GB），只回報失敗「幾發」，不說是哪幾發。
這個工具照官方的方式抽樣（同一個 seed、同樣的 batch 切法、同樣的模擬器 seed），
但把電路切成很多小段（每段預設 200 萬個指令，存成小 .kmb），一段一段套到模擬器上：

- 一次只載入一段電路；模擬器一批 256 發約 22 MB，一次開 --group 批。
- 同一個模擬器依序做完所有段，等同一次做完整個電路（亂數順序相同；小電路上逐位元比對過）。
- 結束時照官方規則判斷 value error／phase error，並記下失敗 shot 的輸入（error weight、位置、值）。
- 每段結束時記錄：該段的 Toffoli 數（所有 shot 加總）、哪些 qubit 在任一發不是 0（實測 live 下界）、
  以及「靜態上已釋放」的 qubit 是否有人不是 0（用來定位失敗發生在哪一段）。

用法（先 free -g；ulimit -v 4194304）：
    python tools/dqi_replay.py <dqi.kmb> --profile out/dqi_profile/d856/profile.npz \
        --out out/dqi_replay/d856_salt0 [--salt S] [--batches 0-399] [--group 64]

與官方結果比對：所有 batch 跑完時，mean Toffoli 與 value_errors 應該跟 verify_submission_dqi.py 一樣
（d856de9b 預設 salt：兩邊都是 value_errors=2、mean T=316113.7179296875）。

其他用法：
- --shots-npz：改用自己造的輸入（例如同一個錯誤換不同 M），看失敗由什麼決定。
- --dump-at：在指定位置存下所有 qubit 的值（state_dumps.npz），比對失敗 shot 與其他 shot 何時開始不同。
- 輸出的 shot_status.npy：每發的結果（0 對、1 value 錯、2 phase 錯），形狀 (batch, 256)。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

import kickmix as km

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kmb_stream import Kmb  # noqa: E402

DQI_DIR = Path.home() / '.datasets/google-vqcc/data/verifiers/dqi'
sys.path.insert(0, str(DQI_DIR))
import verify_submission_dqi as ver  # noqa: E402


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def batch_seeds(base_seed: int, num_batches: int):
    """跟官方 verify() 一樣，算出每批的 (抽樣 seed, 模擬器 seed)。"""
    seeds = np.random.SeedSequence(base_seed, pool_size=8).generate_state(
        8 * num_batches, dtype=np.uint64).reshape(-1, 2, 4)
    return [(int.from_bytes(seeds[i, 0], 'little'), int.from_bytes(seeds[i, 1], 'little'))
            for i in range(num_batches)]


def sample_shots_detailed(spec, tables, rng, num_shots, weight_probs):
    """官方 sample_shots 的複製版，亂數呼叫順序完全一樣，另外回傳每發的錯誤位置與值。"""
    max_value = (1 << tables.degree) - 1
    weights = rng.choice(len(weight_probs), size=num_shots, p=weight_probs)
    mbuc = rng.integers(0, max_value, size=(num_shots, spec.m), endpoint=True, dtype=np.int64)
    syndromes = np.zeros((num_shots, spec.n), dtype=np.int64)
    phases = np.zeros(num_shots, dtype=bool)
    rows = np.arange(1, spec.n + 1, dtype=np.int64)[:, None]
    errors = [None] * num_shots
    for shot in np.flatnonzero(weights):
        k = int(weights[shot])
        pos = rng.choice(spec.m, size=k, replace=False)
        vals = rng.integers(1, max_value, size=k, endpoint=True, dtype=np.int64)
        exps = (tables.log[vals][None, :] + rows * pos[None, :]) % tables.order
        syndromes[shot] = np.bitwise_xor.reduce(tables.antilog[exps], axis=1)
        phases[shot] = sum(int(x).bit_count() for x in vals & mbuc[shot, pos]) & 1 == 1
        errors[shot] = (pos, vals)
    return syndromes, mbuc, phases, weights, errors


def custom_batch(custom: dict, b: int, batch_size: int, seed0: int):
    """自訂輸入的第 b 批：回傳跟 sample_shots_detailed 一樣的欄位，再加模擬器 seed。"""
    sl = slice(b * batch_size, (b + 1) * batch_size)
    syn, mbuc, phases = custom['syndromes'][sl], custom['mbuc'][sl], custom['phases'][sl]
    if 'err_pos' in custom:
        pos, val = custom['err_pos'][sl], custom['err_val'][sl]
        errs = [(p[p >= 0], v[p >= 0]) for p, v in zip(pos, val)]
        weights = (pos >= 0).sum(axis=1)
    else:
        errs = [None] * batch_size
        weights = np.zeros(batch_size, dtype=np.int64)
    return syn, mbuc, phases, weights, errs, seed0 + b


def parse_batches(text: str, total: int) -> list[int]:
    out = []
    for part in text.split(','):
        if '-' in part:
            a, b = part.split('-')
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return [b for b in out if 0 <= b < total]


def free_masks(profile: Path, cuts: list[int], num_qubits: int) -> np.ndarray:
    """每個切點上「靜態已釋放」的 qubit（不在任何 live 區間內，也不是還沒用到的症狀輸入）。"""
    d = np.load(profile)
    iv = d['intervals']
    syndrome = d['q_syndrome']
    free = np.ones((len(cuts), num_qubits), dtype=bool)
    cuts_arr = np.array(cuts)
    # 區間 [s, e] 跨過切點 p（第 p 個指令之前）：s < p <= e
    for q, s, e in iv:
        i0 = np.searchsorted(cuts_arr, s, side='right')
        i1 = np.searchsorted(cuts_arr, e, side='right')
        free[i0:i1, q] = False
    # 症狀 qubit 在第一次用到之前持有輸入
    first = np.full(num_qubits, np.iinfo(np.int64).max)
    np.minimum.at(first, iv[:, 0], iv[:, 1])
    # 最後一次用到之後持有輸出（要還原的症狀）
    last = np.full(num_qubits, -1)
    np.maximum.at(last, iv[:, 0], iv[:, 2])
    for q in np.flatnonzero(syndrome):
        free[cuts_arr <= first[q], q] = False
        free[cuts_arr > last[q], q] = False
    return free


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('kmb', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--profile', type=Path, help='dqi_kmb_profile.py 的 profile.npz（定位失敗用）')
    parser.add_argument('--salt', default='')
    parser.add_argument('--m', type=int, default=ver.DEFAULT_M)
    parser.add_argument('--n', type=int, default=ver.DEFAULT_N)
    parser.add_argument('--degree', type=int, default=ver.DEFAULT_DEGREE)
    parser.add_argument('--num-shots', type=int, default=ver.DEFAULT_NUM_SHOTS)
    parser.add_argument('--batches', default=None, help='只跑這些 batch，例如 0-399 或 3,17')
    parser.add_argument('--group', type=int, default=64, help='一次開幾個模擬器（每個約 22 MB）')
    parser.add_argument('--segment', type=int, default=2_000_000, help='每段約幾個指令')
    parser.add_argument('--extra-cuts', default='', help='另外要切的位置（逗號分隔）')
    parser.add_argument('--workdir', type=Path, help='存小段 .kmb 的資料夾（預設 <out>/segments）')
    parser.add_argument('--shots-npz', type=Path,
                        help='改用自訂輸入：npz 內含 syndromes (N,n)、mbuc (N,m)、phases (N)，'
                             '可選 err_pos、err_val (N,l，不足補 -1)；N 要是 256 的倍數')
    parser.add_argument('--sim-seed', type=int, default=1, help='自訂輸入時第 b 批的模擬器 seed = 這個 + b')
    parser.add_argument('--dump-at', default='',
                        help='在這些位置（逗號分隔，取最接近的切點）存下所有 qubit 的值')
    args = parser.parse_args()
    t0 = time.time()
    batch_size = ver.DEFAULT_BATCH_SIZE

    kmb = Kmb(args.kmb)
    nq = kmb.header['num_qubits']
    spec = ver.ProblemSpecDQI.benchmark_instance(m=args.m, n=args.n, degree=args.degree,
                                                 num_shots=args.num_shots)
    custom = dict(np.load(args.shots_npz)) if args.shots_npz else None
    if custom is not None:
        assert len(custom['phases']) % batch_size == 0, 'N 要是 256 的倍數'
        num_batches = len(custom['phases']) // batch_size
    else:
        num_batches = spec.num_shots // batch_size
    batches = parse_batches(args.batches, num_batches) if args.batches else list(range(num_batches))
    sha = file_sha256(args.kmb)
    base_seed = ver._initial_seed(sha, args.salt)
    seeds = batch_seeds(base_seed, num_batches)

    # 1. 切段並存成小 .kmb（已經存在就沿用）
    work = args.workdir or (args.out / 'segments')
    work.mkdir(parents=True, exist_ok=True)
    wanted = list(range(args.segment, kmb.num_ops, args.segment))
    wanted += [int(x) for x in args.extra_cuts.split(',') if x]
    cuts = kmb.cut_points(wanted)
    manifest = work / 'manifest.json'
    seg_files = [work / f'seg{k:04d}.kmb' for k in range(len(cuts) - 1)]
    if not (manifest.exists() and json.loads(manifest.read_text()) == {'sha': sha, 'cuts': cuts}):
        for path, chunk in zip(seg_files, kmb.segments(cuts)):
            kmb.write_segment(path, chunk, registers=False)
        manifest.write_text(json.dumps({'sha': sha, 'cuts': cuts}))
    regs_path = work / 'registers.kmb'
    if not regs_path.exists():   # 先寫到暫存檔再改名，兩個重播同時跑也不會讀到寫一半的檔
        tmp = work / f'registers.{time.time_ns()}.tmp'
        kmb.write_registers_only(tmp)
        tmp.rename(regs_path)
    registers = km.Circuit.from_file(str(regs_path))
    syn_q, mbuc_b, ancilla = ver.validate_registers(registers, spec)
    syn_set = set(syn_q)
    anc_ids = [k for k in range(nq) if km.q(k) not in syn_set]
    ancilla = km.array([km.q(k) for k in anc_ids])
    syn_arr, mbuc_arr = km.array(syn_q), km.array(mbuc_b)
    all_q = km.array([km.q(k) for k in range(nq)])
    free = free_masks(args.profile, cuts[1:], nq) if args.profile else None
    # 要存狀態的段：段 k 結束於 cuts[k + 1]
    ends = np.array(cuts[1:])
    dump_segs = {int(np.argmin(np.abs(ends - int(x)))) for x in args.dump_at.split(',') if x}
    dumps = {}   # 'b<batch>_at<切點>' -> np.packbits((qubit, shot) 的值, axis=1)
    print(f'{len(cuts) - 1} 段，{len(batches)} 個 batch，salt={args.salt!r}，'
          f'準備 {time.time() - t0:.0f}s', file=sys.stderr)

    tables = ver.FieldTables(km.GF2Field(spec.degree))
    weight_probs = ver.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    seg_tof = np.zeros(len(seg_files), dtype=np.int64)       # 各段 Toffoli（所有 shot 加總）
    nonzero_any = np.zeros((len(seg_files), nq), dtype=bool)  # 各段結束時，任一發不是 0 的 qubit
    totals = {'value_errors': 0, 'phase_errors': 0, 'toffoli': 0}
    failures = []
    weight_hist = np.zeros(len(weight_probs), dtype=np.int64)
    shot_status = np.full((num_batches, batch_size), -1, dtype=np.int8)  # 0 對、1 value 錯、2 phase 錯

    # 2. 一次一組 batch
    for g in range(0, len(batches), args.group):
        group = batches[g:g + args.group]
        sims = []
        for b in group:
            if custom is None:
                rng_seed, sim_seed = seeds[b]
                rng = np.random.default_rng(rng_seed)
                syn, mbuc, phases, weights, errs = sample_shots_detailed(spec, tables, rng,
                                                                         batch_size, weight_probs)
            else:
                syn, mbuc, phases, weights, errs, sim_seed = custom_batch(custom, b, batch_size,
                                                                          args.sim_seed)
            np.add.at(weight_hist, weights, 1)
            sim = km.Simulator(batch_size=batch_size, debug_print=False, counting_operations=True,
                               seed=sim_seed)
            sim.use_same_registers_as(registers)
            input_syn = ver.to_bits(syn, spec.degree)
            sim.write_across_shots(syn_arr, input_syn)
            sim.write_across_shots(mbuc_arr, ver.to_bits(mbuc, spec.degree))
            first_bad = np.full(batch_size, -1, dtype=np.int64)
            sims.append({'batch': b, 'sim': sim, 'syn': input_syn, 'phases': phases,
                         'weights': weights, 'errs': errs, 'first_bad': first_bad})
        for k, path in enumerate(seg_files):
            seg = km.Circuit.from_file(str(path), format='kmb')
            for s in sims:
                before = s['sim'].operation_statistics().num_toffoli_like
                s['sim'].do(seg)
                seg_tof[k] += s['sim'].operation_statistics().num_toffoli_like - before
                state = s['sim'].read_across_shots(all_q)       # (qubit, shot)
                nonzero_any[k] |= state.any(axis=1)
                if k in dump_segs:
                    dumps[f"b{s['batch']}_at{cuts[k + 1]}"] = np.packbits(state, axis=1)
                if free is not None:
                    bad = state[free[k]].any(axis=0) & (s['first_bad'] < 0)
                    s['first_bad'][bad] = k
            del seg
            print(f'  組 {g // args.group + 1}：第 {k + 1}/{len(seg_files)} 段  '
                  f'{time.time() - t0:6.0f}s', end='\r', file=sys.stderr)
        # 3. 跟官方一樣判斷對錯
        for s in sims:
            sim = s['sim']
            phase_flipped = sim.read_phase_flipped_across_shots()
            syn_diff = sim.read_across_shots(syn_arr) ^ s['syn']
            junk = sim.read_across_shots(ancilla)
            val_err = syn_diff.any(axis=0) | junk.any(axis=0)
            phase_err = (phase_flipped ^ s['phases']) & ~val_err
            shot_status[s['batch']] = np.where(val_err, 1, np.where(phase_err, 2, 0))
            totals['value_errors'] += int(val_err.sum())
            totals['phase_errors'] += int(phase_err.sum())
            totals['toffoli'] += int(sim.operation_statistics().num_toffoli_like)
            for shot in np.flatnonzero(val_err | phase_err):
                pos, vals = s['errs'][shot] if s['errs'][shot] is not None else ([], [])
                fb = int(s['first_bad'][shot])
                failures.append({
                    'batch': s['batch'], 'shot': int(shot),
                    'kind': 'value' if val_err[shot] else 'phase',
                    'weight': int(s['weights'][shot]),
                    'positions': sorted(int(p) for p in pos),
                    'values': [int(v) for _, v in sorted(zip(pos, vals))],
                    'syndrome_bits_wrong': int(syn_diff[:, shot].sum()),
                    'syndrome_regs_wrong': sorted({int(i) // spec.degree
                                                   for i in np.flatnonzero(syn_diff[:, shot])}),
                    'junk_qubits': [anc_ids[i] for i in np.flatnonzero(junk[:, shot])][:40],
                    'first_bad_segment': fb,
                    'first_bad_op_range': [cuts[fb], cuts[fb + 1]] if fb >= 0 else None,
                })
        print(f"\n  組 {g // args.group + 1} 完成：累計 value {totals['value_errors']}、"
              f"phase {totals['phase_errors']}", file=sys.stderr)
        del sims

    shots = len(batches) * batch_size
    result = {
        'kmb': str(args.kmb), 'sha256': sha, 'salt': args.salt,
        'batches': [batches[0], batches[-1]] if batches == list(range(batches[0], batches[-1] + 1))
        else batches,
        'shots': shots,
        'value_errors': totals['value_errors'], 'phase_errors': totals['phase_errors'],
        'mean_toffoli': totals['toffoli'] / shots,
        'failures': failures,
        'weight_histogram': weight_hist.tolist(),
        'cuts': cuts,
        'segment_toffoli_per_shot': (seg_tof / shots).tolist(),
        'live_lower_bound_at_cut': nonzero_any.sum(axis=1).tolist(),
        'seconds': round(time.time() - t0, 1),
        'max_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'replay.json').write_text(json.dumps(result, indent=1) + '\n')
    np.save(args.out / 'nonzero_at_cut.npy', nonzero_any)
    np.save(args.out / 'shot_status.npy', shot_status)
    if dumps:
        np.savez_compressed(args.out / 'state_dumps.npz', **dumps)
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ('cuts', 'segment_toffoli_per_shot', 'live_lower_bound_at_cut',
                                   'weight_histogram')}, indent=1))


if __name__ == '__main__':
    main()
