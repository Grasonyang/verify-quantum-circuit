#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""在本機（aarch64）重建 Matt Liston 的 889-qubit dqi 解碼器，並可套用我們自己的修改。

來源與授權（Apache-2.0，檔頭註明出處）：
- Kaggle 資料集 mliston/vqcc-milestone-generators-32-30740 的 generators/dqi/rebuild.py（本檔改寫自它）。
- 該編譯器建在 Syed Asad Ali 的 v12 DQI 解碼器原始碼之上（syed3000/vqcc-own-circuit-portfolio，Apache-2.0），
  原始建造者 Syed Asad Ali；其餘公開貢獻者見該資料集的 CREDITS.md。

和原版 rebuild.py 的差別：
- 不用 bubblewrap（本機直接跑，仍用 env -i、HOME 放在輸出資料夾）。
- 官方 kickmix.so 是 x86-64，本機載不進來。做法：每個行程先 import venv 裡的 aarch64 kickmix（run_entry.py 與
  component.py／build_np.py 開頭多一行），官方的 x86 檔只留著讓原始碼裡的 sha256 檢查通過。
- Syed 原始碼解壓到 <out>/conf_build（原版寫死 /tmp/conf_build，兩個 build 同時跑會互相蓋掉）。
- --patch P.py：在複製出來的工作副本上執行 `P.apply(top)`（文字修補），可重複。
- --hook H.py：在 component.py 裡「所有層都裝好之後」呼叫 H.after_install(ctx)、建好 builder 後呼叫
  H.with_builder(ctx)；ctx 有 V7（Syed 的管線）、CE（confluent_ext）、inst、b（builder）、S、km。這是我們改產生器的主要入口。
- --fast：跳過 retain／andmerge／rankmerge 三個後處理（它們只省 56 個靜態 Toffoli），約 70–130 秒出檔，給快速迴圈用。
- --arg 'OLD=>NEW'：改 frozen_entry.py 裡寫死的產生器參數（例如 --first-tail、--cut）。
- 一般模式會多留一份最後的文字檔 <out>/build/dqi.kmx 給分析工具。

用法：
    .venv/bin/python tools/dqi_gen/build_mliston.py --out out/dqi_gen/<新資料夾>            # 原樣重建（sha256 = 3c03fa53…）
    .venv/bin/python tools/dqi_gen/build_mliston.py --out out/dqi_gen/<新資料夾> --fast \
        --arg '--first-tail 17=>--first-tail 19' --hook tools/dqi_gen/hooks/stage_tags.py
    tools/dqi_gen/quick_check.sh out/dqi_gen/<新資料夾>/build/dqi.kmb <名稱>               # 重播檢查（約 20 秒）
輸出：<out>/build/dqi.kmb、<out>/rebuild.json、<out>/build/run.stdout|stderr
實測（GB10）：完整約 4–6 分鐘、--fast 約 1–2 分鐘；每個行程 RSS 約 0.5 GiB 以內；可同時跑多個（各自的輸出資料夾）。
"""
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HOME = Path.home()
KIT = HOME / '.datasets/vqcc-public/mliston-vqcc-milestone-generators-32-30740/generators/dqi'
OFFICIAL = HOME / '.datasets/google-vqcc/data'
WANT = '3c03fa53dd86be8e2ea3caa5d37597d371bc49426605a57a6ae8d31adc3c2ef3'


KM_FIRST = 'import kickmix  # dqi_gen：先載入本機 aarch64 版\n'
# 插進 component.py 的掛鉤載入程式（文字）
HOOK_LOAD = '''
import os as _os, types as _types
_dqi_gen_hooks = []
for _h in filter(None, _os.environ.get('DQI_GEN_HOOKS', '').split(':')):
    _ns = dict(__file__=_h, __name__='dqi_gen_hook')
    exec(compile(open(_h).read(), _h, 'exec'), _ns)
    _dqi_gen_hooks.append(_ns)
def _dqi_gen_call(name):
    g = globals()
    ctx = _types.SimpleNamespace(**{k: g.get(k) for k in ('V7', 'CE', 'inst', 'a', 'b', 'S', 'km', 'info', 'NPC')})
    for _ns in _dqi_gen_hooks:
        if name in _ns:
            _ns[name](ctx)
'''


def sha(p):
    return hashlib.file_digest(open(p, 'rb'), 'sha256').hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--patch', action='append', default=[], help='修補檔（含 apply(top) 函式），可重複')
    ap.add_argument('--hook', action='append', default=[], help='掛鉤檔（定義 after_install／with_builder），可重複')
    ap.add_argument('--arg', action='append', default=[], metavar='OLD=>NEW',
                    help="改 frozen_entry.py 裡寫死的參數字串，例如 '--first-tail 17=>--first-tail 19'，可重複")
    ap.add_argument('--env', action='append', default=[], help='傳給產生器行程的環境變數 KEY=VAL（給掛鉤讀參數），可重複')
    ap.add_argument('--fast', action='store_true', help='跳過三個後處理，直接用 component 的 full.kmb（約 70 秒）')
    ap.add_argument('--cpu', default=None, help='taskset 的 CPU 清單（可省略）')
    a = ap.parse_args()

    top = a.out.resolve()
    top.mkdir(parents=True, exist_ok=False)
    root = top / 'repo'
    shutil.copytree(KIT / 'repo', root, symlinks=True)
    for d, _, fs in os.walk(root):
        for x in [d] + [os.path.join(d, f) for f in fs]:
            if not os.path.islink(x):
                os.chmod(x, os.stat(x).st_mode | 0o200)
    kit = root / 'runs/20261119T035200Z-dqi-split-finish/jet_terminal17_kit'
    if (kit / 'source_zip').is_file() and not (kit / 'source.zip').exists():
        (kit / 'source_zip').rename(kit / 'source.zip')

    # official 指向官方資料夾（x86 kickmix.so 只拿來通過原始碼裡的 sha256 檢查，不會被載入）
    off = OFFICIAL
    (root / 'official').mkdir()
    (root / 'official/2026-10-27').symlink_to(off, target_is_directory=True)

    cfg = json.loads((root / 'tools/dqi_public_cut18/kit.json').read_text())
    src = root / cfg['archive']['path']
    assert sha(src) == cfg['archive']['sha256']
    assert sha(off / 'verifiers/dqi/verify_submission_dqi.py') == cfg['host_inputs']['verifiers/dqi/verify_submission_dqi.py']

    out = top / 'build'
    out.mkdir()
    for d in ('home', 'code', 'src'):
        (out / d).mkdir()
    pair = root / 'tools/dqi_pair_v12'
    for p in pair.glob('*.py'):
        shutil.copy(p, out / 'code' / p.name)
    shutil.copy(root / 'tools/dqi_public_cut18/notebook/retain.py', out / 'code' / 'retain.py')
    for p in ('LICENSE', 'NOTICE'):
        shutil.copy(pair / p, out / 'code' / p)
    shutil.copy(src, out / 'src/dqi_source_zip')

    # 本機化：(1) 每個行程一開始就先載入 venv 的 aarch64 kickmix，之後的 import 都拿到它；
    #         (2) Syed 原始碼的解壓位置從共用的 /tmp/conf_build 改到本次輸出資料夾，才能同時跑多個 build。
    conf = top / 'conf_build'
    f = out / 'code/component.py'
    t = f.read_text()
    assert t.count("Path('/tmp/conf_build')") == 1
    t = t.replace("Path('/tmp/conf_build')", f'Path({str(conf)!r})')
    # 掛鉤點：DQI_GEN_HOOKS 列出的 .py 檔可以定義 after_install(ctx)、with_builder(ctx)（見 hooks/）
    m1 = 'import kickmix as km\nb = km.CircuitBuilder(); b.set_max_qubits(a.maxq)\n'
    m2 = 'info = dict(mode=a.mode, S=[[q.id for q in r] for r in S])\n'
    assert t.count(m1) == 1 and t.count(m2) == 1
    t = t.replace(m1, HOOK_LOAD + "_dqi_gen_call('after_install')\n" + m1)
    t = t.replace(m2, m2 + "_dqi_gen_call('with_builder')\n")
    f.write_text(KM_FIRST + t)
    f = out / 'code/build_np.py'
    t = f.read_text()
    # 快速模式：只要 component 的輸出（full.kmb），不跑 retain／andmerge／rankmerge 三個後處理
    m3 = "raw = a.out / 'full.kmb'\n"
    assert t.count(m3) == 1
    t = t.replace(m3, m3 + "if os.environ.get('DQI_GEN_FAST'):\n    os.replace(raw, a.out / 'dqi.kmb'); print('FAST', flush=True); sys.exit(0)\n")
    # 保留最後的 .kmx 文字檔（分析工具直接讀文字）
    m4 = "os.remove(kmx_mf)\n(a.out / 'driver_report.json')"
    assert t.count(m4) == 1
    t = t.replace(m4, "os.replace(kmx_mf, a.out / 'dqi.kmx')\n(a.out / 'driver_report.json')")
    f.write_text(KM_FIRST + t)

    # 我們的修補：每個檔提供 apply(top)，可以改 repo/、build/code/ 裡的工作副本
    applied = []
    for p in a.patch:
        spec = importlib.util.spec_from_file_location('dqi_gen_patch_' + Path(p).stem, p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        applied.append(dict(patch=str(p), note=mod.apply(top)))

    entry = kit / 'frozen_entry.py'
    if a.arg:
        t = entry.read_text()
        for item in a.arg:
            old, new = item.split('=>')
            assert t.count(old) == 1, f'frozen_entry.py 裡找不到唯一的 {old!r}'
            t = t.replace(old, new)
        entry.write_text(t)
    inner = ['/usr/bin/env', '-i', 'PATH=/usr/bin:/bin', f'HOME={out}/home', 'OPENBLAS_NUM_THREADS=1',
             'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
             'DQI_GEN_HOOKS=' + ':'.join(str(Path(h).resolve()) for h in a.hook),
             *(['DQI_GEN_FAST=1'] if a.fast else []), *a.env,
             *(['taskset', '-c', a.cpu] if a.cpu else []),
             sys.executable, '-I', '-B', str(Path(__file__).resolve().parent / 'run_entry.py'), str(entry),
             '--src', str(out / 'src'), '--official', str(root / 'official/2026-10-27'), '--out', str(out)]
    t0 = time.time()
    with open(out / 'run.stdout', 'x') as so, open(out / 'run.stderr', 'x') as se:
        rc = subprocess.run(inner, stdout=so, stderr=se, stdin=subprocess.DEVNULL, cwd=out).returncode
    res = dict(exit_code=rc, seconds=round(time.time() - t0, 1), patches=applied, hooks=a.hook, env=a.env, args=a.arg, fast=a.fast, argv=inner)
    if (out / 'dqi.kmb').exists():
        res['dqi_sha256'] = sha(out / 'dqi.kmb')
        res['match_public_3c03fa53'] = res['dqi_sha256'] == WANT
    (top / 'rebuild.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != 'argv'}, ensure_ascii=False))
    sys.exit(0 if rc == 0 else 1)


if __name__ == '__main__':
    main()
