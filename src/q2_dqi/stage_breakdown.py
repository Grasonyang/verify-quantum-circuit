"""dqi 官方參考電路的成本拆解（issue #12）。

用官方參考產生器（verifiers/dqi/dqi_reference_circuit.py）產生 decoder，量三件事：

1. 每個階段（EEA、Chien/Forney、反向 EEA…）每發平均 Toffoli 數：
   把電路依階段切段，在模擬器裡一段一段跑，讀每段的計數差。
2. 每個子步驟（update_flag、sweep_positions…）的靜態 Toffoli 數：
   一行一行讀 kmx 文字，數 CCX／CCZ／CSWAP 行屬於哪個子步驟。
3. 工作 qubit 的峰值在哪：記下「最大 qubit 編號」每次變大時所在的位置
   （kickmix 配置 qubit 時先給編號最小的空位，所以最大編號第一次出現的地方就是峰值）。

kmx 是一行一行串流處理，記憶體只跟最大的一段電路有關。
m 只影響 Chien/Forney 的位置數（每個位置成本固定），所以 n=70 可以用很小的 m 來量 EEA，
不必建全尺寸電路。每次執行前先 `free -g`，並用 `ulimit -v 4194304` 限制在 4 GiB。

用法：
    python src/q2_dqi/stage_breakdown.py --m 255 --n 10 --out out/dqi_breakdown/m255_n10.json
"""

from __future__ import annotations

import argparse
import json
import re
import resource
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import kickmix as km

# 官方驗證程式與參考產生器放在比賽資料夾裡，直接匯入。
DQI_DIR = Path.home() / '.datasets/google-vqcc/data/verifiers/dqi'
sys.path.insert(0, str(DQI_DIR))
import dqi_reference_circuit as ref  # noqa: E402
import verify_submission_dqi as ver  # noqa: E402

# 參考產生器最外層的五個階段（builder.mark 的名字）。
TOP_STAGES = [
    'initial_shift',
    'forward_eea',
    'chien_forney_mbuc',
    'reverse_eea',
    'uncompute_initial_shift',
]

# 參考產生器自己標的子步驟。其他標記（gf_mul、unary_iteration…）是 kickmix 內建的。
REF_MARKS = {
    'shift_step', 'eea_step', 'update_flag', 'multiply_and_add_or_sub',
    'quotient_div', 'sweep_positions', 'shift_b_array_right', 'update_metadata',
    'swap_a_and_b', 'update_halting_counter', 'pre_align_reg_b', 'forney_step',
    'unalign_reg_b',
}

# kickmix 算成 Toffoli 的指令（每行一個）。
TOFFOLI_OPS = ('CCX ', 'CCZ ', 'CSWAP ')

QUBIT_RE = re.compile(r'\bq(\d+)\b')


def stage_key(stack: list[str]) -> tuple[str, str, str]:
    """從標記堆疊算出 (階段, 子步驟, 內建運算) 三層名字。"""
    top = 'setup'
    sub = ''
    builtin = ''
    for name in stack:
        if name in TOP_STAGES:
            top = name
        elif name in REF_MARKS:
            sub = name  # 取最內層的參考標記
            builtin = ''
        elif builtin == '':
            builtin = name  # 參考標記底下第一層的內建運算
    return top, sub, builtin


def scan_kmx(kmx_path: Path, seg_dir: Path):
    """一行一行讀 kmx。

    回傳：表頭（暫存器宣告）、各階段切出來的 kmx 檔、各子步驟的靜態 Toffoli、峰值事件。
    """
    header = []
    segment_files = []   # [(階段名, 檔案路徑)]，依出現順序
    static = {}          # (階段, 子步驟, 內建) -> 靜態 Toffoli
    peak_events = []     # 最大 qubit 編號變大時的位置
    width = {}           # '階段/子步驟' -> 用到的 qubit 數（最大編號 + 1）
    stack = []
    seen_stage = False
    max_qubit = -1
    current_top = None
    out = None
    with open(kmx_path) as f:
        for line in f:
            if line.startswith('APPEND_TO_REGISTER') or line.startswith('REGISTER'):
                header.append(line)
                continue
            if line.startswith('INFO_TAG'):
                tag = line.split('"')[1]
                kind, name = tag[1:].split(':', 1)
                if kind == 'enter':
                    stack.append(name)
                else:
                    stack.pop()
                continue
            top, sub, builtin = stage_key(stack)
            if top in TOP_STAGES:
                seen_stage = True
            elif seen_stage:
                top = 'teardown'  # 第一個階段之後、不屬於任何階段的指令（收尾）
            # 換階段就開新檔
            if top != current_top:
                if out is not None:
                    out.close()
                path = seg_dir / f'{len(segment_files):02d}_{top}.kmx'
                out = open(path, 'w')
                out.writelines(header)
                segment_files.append((top, path))
                current_top = top
            out.write(line)
            if line.startswith(TOFFOLI_OPS):
                key = (top, sub, builtin)
                static[key] = static.get(key, 0) + 1
            ids = QUBIT_RE.findall(line)
            if ids:
                biggest = max(int(x) for x in ids)
                where = f'{top}/{sub}'
                width[where] = max(width.get(where, 0), biggest + 1)
                if biggest > max_qubit:
                    max_qubit = biggest
                    peak_events.append({'max_qubit_id': max_qubit, 'stage': top,
                                        'sub': sub, 'builtin': builtin})
    if out is not None:
        out.close()
    return header, segment_files, static, peak_events, width


def simulate_segments(header, segment_files, spec, num_batches, batch_size, seed):
    """依階段依序模擬，回傳每階段每發平均 Toffoli 與失敗發數。

    每一批用一個模擬器；一次只載入一段電路，套到所有模擬器上再丟掉。
    """
    registers_only = km.Circuit(''.join(header))
    tables = ver.FieldTables(km.GF2Field(spec.degree))
    weight_probs = ver.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    syndrome_qubits, mbuc_bits, _ = ver.validate_registers(registers_only, spec)
    syn_arr, mbuc_arr = km.array(syndrome_qubits), km.array(mbuc_bits)

    rng = np.random.default_rng(seed)
    sims = []
    for batch in range(num_batches):
        syndromes, mbuc, phases = ver.sample_shots(spec, tables, rng, batch_size, weight_probs)
        sim = km.Simulator(batch_size=batch_size, debug_print=False,
                           counting_operations=True, seed=seed + batch)
        sim.use_same_registers_as(registers_only)
        input_syn = ver.to_bits(syndromes, spec.degree)
        sim.write_across_shots(syn_arr, input_syn)
        sim.write_across_shots(mbuc_arr, ver.to_bits(mbuc, spec.degree))
        sims.append((sim, input_syn, phases))

    totals = {}
    max_qubit = 0
    for name, path in segment_files:
        seg = km.Circuit.from_file(str(path), format='kmx')
        max_qubit = max(max_qubit, seg.num_qubits)
        added = 0
        for sim, _, _ in sims:
            before = sim.operation_statistics().num_toffoli_like
            sim.do(seg)
            added += sim.operation_statistics().num_toffoli_like - before
        totals[name] = totals.get(name, 0) + added
        del seg

    # 跟官方驗證程式一樣檢查：症狀還原、工作 qubit 歸零、相位正確
    errors = 0
    syndrome_set = set(syndrome_qubits)
    ancilla = km.array([km.q(k) for k in range(max_qubit) if km.q(k) not in syndrome_set])
    for sim, input_syn, phases in sims:
        bad = (sim.read_across_shots(syn_arr) ^ input_syn).any(axis=0)
        if len(ancilla):
            bad |= sim.read_across_shots(ancilla).any(axis=0)
        bad |= sim.read_phase_flipped_across_shots() ^ phases
        errors += int(bad.sum())
    shots = num_batches * batch_size
    return {name: value / shots for name, value in totals.items()}, errors, shots


def live_qubits_by_stage(m: int, n: int, degree: int) -> dict:
    """建電路時記下每個階段進出時已配置的 qubit 數（不含內建運算內部的暫存）。"""
    builder = km.CircuitBuilder()
    syndromes = [builder.create_quantum_register(degree, name=f'S{i}') for i in range(n)]
    error_mbuc = [builder.create_classical_register(degree, name=f'E{j}') for j in range(m)]
    profile = {}

    class StageMark:
        """包住真正的 mark，進出時記錄配置量。"""

        def __init__(self, name):
            self.name = name
            self.inner = builder.mark(name)

        def __enter__(self):
            self.inner.__enter__()
            profile[self.name] = {'allocated_at_entry': builder.num_allocated_qubits}
            return self

        def __exit__(self, *exc):
            self.inner.__exit__(*exc)
            profile[self.name]['allocated_at_exit'] = builder.num_allocated_qubits

    class Proxy:
        """其他呼叫原封不動轉給 builder；只攔最外層階段的 mark。"""

        def __getattr__(self, attr):
            return getattr(builder, attr)

        def mark(self, name):
            if name in TOP_STAGES:
                return StageMark(name)
            return builder.mark(name)

    decoder = ref.ProosAndZalkaDecoder(n, km.GF2Field(degree))
    decoder.build_syndrome_decoding_mbuc(Proxy(), syndromes=syndromes, error_mbuc=error_mbuc,
                                         n_iters=ref.default_n_iters(n))
    return profile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--m', type=int, required=True)
    parser.add_argument('--n', type=int, required=True)
    parser.add_argument('--degree', type=int, default=12)
    parser.add_argument('--batches', type=int, default=4,
                        help='模擬幾批（每批 256 發）；0 表示不模擬，只算靜態數字')
    parser.add_argument('--seed', type=int, default=12)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    start = time.time()
    spec = ver.ProblemSpecDQI.benchmark_instance(m=args.m, n=args.n, degree=args.degree,
                                                 num_shots=256 * max(args.batches, 1))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        circuit = ref.build_reference_circuit(args.m, args.n, args.degree)
        q = circuit.num_qubits
        total_static = circuit.operation_statistics().num_toffoli_like
        circuit.to_file(str(tmp / 'circuit.kmx'), format='kmx')
        del circuit  # 之後只用 kmx 檔

        header, segment_files, static, peak_events, width = scan_kmx(tmp / 'circuit.kmx', tmp)
        (tmp / 'circuit.kmx').unlink()

        if args.batches > 0:
            dynamic, errors, shots = simulate_segments(header, segment_files, spec,
                                                       args.batches, 256, args.seed)
        else:
            dynamic, errors, shots = None, None, 0

    static_rows = [{'stage': top, 'sub': sub, 'builtin': builtin, 'static_toffoli': t}
                   for (top, sub, builtin), t in static.items()]
    static_rows.sort(key=lambda r: -r['static_toffoli'])
    static_by_stage = {}
    for r in static_rows:
        static_by_stage[r['stage']] = static_by_stage.get(r['stage'], 0) + r['static_toffoli']

    syndrome_qubits = args.n * args.degree
    result = {
        'params': {'m': args.m, 'n': args.n, 'degree': args.degree,
                   'n_iters': ref.default_n_iters(args.n)},
        'num_qubits': q,
        'syndrome_qubits': syndrome_qubits,
        'workspace_qubits': q - syndrome_qubits,
        'static_toffoli': total_static,
        'static_toffoli_by_stage': static_by_stage,
        'mean_toffoli_per_shot': sum(dynamic.values()) if dynamic else None,
        'shots': shots,
        'failed_shots': errors,
        'dynamic_toffoli_by_stage': dynamic,
        'static_toffoli_by_substep': static_rows,
        'live_qubits_by_stage': live_qubits_by_stage(args.m, args.n, args.degree),
        'width_by_substep': dict(sorted(width.items(), key=lambda kv: -kv[1])),
        'peak': peak_events[-1] if peak_events else {},
        'peak_events_tail': peak_events[-8:],
        'seconds': round(time.time() - start, 1),
        'max_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')

    print(f"m={args.m} n={args.n} b={args.degree}: Q={q} (工作 {q - syndrome_qubits}), "
          f"靜態 T={total_static}, 峰值 RSS {result['max_rss_mib']} MiB")
    if dynamic:
        print(f"  每發平均 T={result['mean_toffoli_per_shot']:.1f}，失敗 {errors}/{shots}")
    base = result['mean_toffoli_per_shot'] or total_static
    for name, value in (dynamic or static_by_stage).items():
        print(f'  {name:26s} {value:12.1f}  {value / max(base, 1):6.1%}')
    peak = result['peak']
    print(f"  qubit 峰值位置：{peak.get('stage')} / {peak.get('sub')} / {peak.get('builtin')}")


if __name__ == '__main__':
    main()
