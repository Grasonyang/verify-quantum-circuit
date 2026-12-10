"""dfthcsos 的 angle loader 編譯器（issue #11）：angle word → angle_k_*.kmb。

用法：
    .venv/bin/python tools/dfthcsos/loader_compile.py --words <npz 或 loader 資料夾> --out <資料夾> [--J 5] [--brot 7]

--words 可以是：
  * 含 angle_words（與 tree_edges）的 .npz，例如 build.py 寫出的 submission.npz；
  * loader 資料夾（angle_k_*.kmb），模擬讀回 word。
寫出 angle_k_0.kmb ... 與 <out>.loaders.json（每個 loader 的 Toffoli、qubit、分解統計）。
每個 loader 都用官方的 recover_words_from_circuits 模擬檢查（--no-check 可略過）。

記憶體：每個 loader 幾十 MB；官方模擬 1219 位址 × 少量 shot，遠小於 4 GiB。
"""

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inputs  # noqa: E402
import loader_synth  # noqa: E402
import loader_table  # noqa: E402

import kickmix as km  # noqa: E402

N_ANGLES = inputs.N_ORBITALS - 1


def log(text):
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def read_words(path):
    """angle word 表：npz 的 angle_words，或模擬 loader 資料夾讀回。"""
    path = Path(path)
    if path.is_dir():
        with np.load(path / "submission.npz", allow_pickle=False) as data:
            R, B = data["U"].shape[:2]
        return inputs.read_loaders(path, inputs.N_ORBITALS + R * B)["words"], None
    with np.load(path, allow_pickle=False) as data:
        words = np.array(data["angle_words"], dtype=np.int64)
        tree = np.array(data["tree_edges"]) if "tree_edges" in data.files else None
    return words, tree


def compile_family(words, J, brot, out_dir, check=True, **options):
    """編出整組 loader，寫成 .kmb；回傳每個 loader 的統計。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    num_vectors = words.shape[0]
    if words.max() >= (1 << brot) or words.min() < 0:
        raise ValueError(f"word 超出 {brot} 位元")
    tables = loader_table.loader_tables(words, J, brot)
    stats = []
    for k, table in enumerate(tables):
        t0 = time.time()
        circuit = loader_synth.compile_loader(table, num_vectors, J, brot, seed=k, **options)
        kmx = circuit.to_kmx(brot, J)
        compiled = km.Circuit(kmx)
        compiled.to_file(out_dir / f"angle_k_{k}.kmb", format="kmb")
        info = dict(circuit.stats, k=k, qubits=int(compiled.num_qubits),
                    static_toffoli=int(compiled.operation_statistics().num_toffoli_like),
                    seconds=round(time.time() - t0, 1))
        stats.append(info)
        log(f"loader {k}: {info['toffoli']} Toffoli（快取 {info['cached']}、乘積 {info['products']}、"
            f"rank {info['rank']}、kernel {info['kernel']}），{info['qubits']} qubit")
    if check:
        check_family(out_dir, words, J)
    return stats


def check_family(folder, words, J):
    """官方的 recover_words_from_circuits：讀回的 word 要和輸入一樣（含相位、工作區、反向清空）。"""
    family = inputs.official_circuits.load_circuits(Path(folder))
    got, layout, toffoli = inputs.official_circuits.recover_words_from_circuits(
        family, num_vectors=words.shape[0], num_angles=N_ANGLES, shots_per_address=4, seed=1)
    if layout.batch_size != J or not np.array_equal(got, words):
        raise RuntimeError("編出來的 loader 讀回的 word 和輸入不同")
    log(f"官方模擬檢查通過：一趟 {toffoli / 2:g} Toffoli")
    return toffoli / 2


def main():
    parser = argparse.ArgumentParser(description="angle word → ANGLE_k 電路")
    parser.add_argument("--words", type=Path, required=True, help="含 angle_words 的 npz，或 loader 資料夾")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--J", type=int, default=5)
    parser.add_argument("--brot", type=int, default=7)
    parser.add_argument("--method", default="blocks", choices=sorted(loader_synth.DECOMPOSERS))
    parser.add_argument("--low-bits", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=6, help="blocks 法每個 block 的輸出數")
    parser.add_argument("--tries", type=int, default=1, help="輸出分組打亂幾次，取最好的")
    parser.add_argument("--block-tries", type=int, default=1, help="每個 block 的貪婪跑幾次，取最好的")
    parser.add_argument("--no-reuse", action="store_true", help="不讓後面的 block 吸收前面的乘積")
    parser.add_argument("--no-check", action="store_true")
    args = parser.parse_args()
    words, _ = read_words(args.words)
    log(f"word 表 {words.shape}，J={args.J}，brot={args.brot}，方法 {args.method}")
    options = {"method": args.method, "low_bits": args.low_bits,
               "block_size": args.block_size, "tries": args.tries,
               "block_tries": args.block_tries, "reuse": not args.no_reuse}
    stats = compile_family(words, args.J, args.brot, args.out, check=not args.no_check, **options)
    total = sum(s["toffoli"] for s in stats)
    report = {"J": args.J, "brot": args.brot, **options,
              "toffoli_per_pass": total, "max_qubits": max(s["qubits"] for s in stats), "loaders": stats}
    Path(f"{args.out}.loaders.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    log(f"一趟共 {total} Toffoli，最多 {report['max_qubits']} qubit")


if __name__ == "__main__":
    main()
