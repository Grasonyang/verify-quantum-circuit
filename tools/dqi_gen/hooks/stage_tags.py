"""掛鉤：在 mliston 889q 產生器的各階段前後插入 INFO_TAG（不影響模擬、不影響成本）。

stage_table.py 讀這些標記，把每個 Toffoli 記到「最內層」的階段。標記格式：
    INFO_TAG "@dg:+名稱"  進入      INFO_TAG "@dg:-名稱"  離開      INFO_TAG "@dg:=名稱"  Syed 管線自己的 stage() 回呼
用法：build_mliston.py --hook tools/dqi_gen/hooks/stage_tags.py
"""
import atexit
import json
import sys

# 配置器的真實峰值：每次配置 qubit 後記下「目前配置了幾個」，按最內層階段取最大值。
# 這才是決定 Q 的數字（stage_table.py 的 live 是從指令推的上界）。
ALLOC = {'stack': [], 'peak': {}, 'hist': {}}


def _note_alloc(b):
    n = b.num_allocated_qubits
    key = '/'.join(ALLOC['stack']) or 'top'
    if n > ALLOC['peak'].get(key, 0):
        ALLOC['peak'][key] = n


def _wrap(b, owner, name, tag, is_dict=False):
    """把 owner.name 包一層：呼叫前後各寫一個標記。"""
    f = owner[name] if is_dict else getattr(owner, name)

    def g(*args, **kw):
        b.info_tag('@dg:+' + tag)
        ALLOC['stack'].append(tag)
        _note_alloc(b)
        try:
            return f(*args, **kw)
        finally:
            ALLOC['stack'].pop()
            b.info_tag('@dg:-' + tag)
    g.__wrapped__ = f
    if is_dict:
        owner[name] = g
    else:
        setattr(owner, name, g)


def with_builder(ctx):
    b, V7, inst = ctx.b, ctx.V7, ctx.inst
    km = ctx.km
    alloc0 = km.CircuitBuilder.alloc_qubits

    def alloc(self, *args, **kw):
        r = alloc0(self, *args, **kw)
        if self is b:
            _note_alloc(b)
        return r
    km.CircuitBuilder.alloc_qubits = alloc
    atexit.register(lambda: (ctx.a.out / 'alloc_peaks.json').write_text(json.dumps(ALLOC['peak'], indent=1)))
    P = V7.P
    ext = inst['ext']
    EN = sys.modules.get('endnode')
    # 外層：Syed 管線 emit() 直接呼叫的幾個大階段
    _wrap(b, V7.Adaptive, 'open_gauge', 'gauge_open')
    _wrap(b, V7, 'emit_key_prefix', 'key_fwd')
    _wrap(b, V7.NewOuter, 'emit_prefix', 'conv_fwd')
    _wrap(b, P.Finish, 'emit_prefix', 'finish_fwd')
    _wrap(b, V7.Adaptive, 'emit_scan', 'scan')
    _wrap(b, P.Finish, 'emit_closing_keep_inverse', 'finish_ret')
    _wrap(b, P.Seam, 'outer_closing_with_inverse', 'conv_ret')
    _wrap(b, V7, 'emit_key_closing', 'key_ret')
    _wrap(b, V7.Adaptive, 'close_gauge', 'gauge_close')
    # 內層：key 前半／後半裡面的子階段
    _wrap(b, inst['Public'], 'emit', 'geometry')
    _wrap(b, ext, 'prefix', 'extract_fwd')
    _wrap(b, ext, 'closing', 'extract_ret')
    _wrap(b, P.Tail, 'gauge_prefix', 'tailgauge_fwd')
    _wrap(b, P.Tail, 'gauge_return', 'tailgauge_ret')
    if EN is not None:
        _wrap(b, EN.SeqEnd, 'forward', 'endnode_fwd')
        _wrap(b, EN.SeqEnd, 'reverse', 'endnode_ret')
    _wrap(b, P.Synthesis, 'emit_prefix', 'synth_fwd')
    _wrap(b, P.Synthesis, 'emit_closing', 'synth_ret')

    # Syed 管線的 stage() 回呼也寫成標記（保留原本的回呼）
    emit0 = V7.emit

    def emit(*args, **kw):
        s0 = kw.get('stage') or (lambda _: None)

        def stage(m):
            name = m if isinstance(m, str) else m.get('stage', '?') + ':' + str(m.get('node', ''))
            b.info_tag('@dg:=' + name)
            return s0(m)
        kw['stage'] = stage
        return emit0(*args, **kw)
    V7.emit = emit
