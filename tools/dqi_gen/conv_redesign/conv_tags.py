"""掛鉤：在 conversion（finish_map）內部的每個子程序前後寫 INFO_TAG，讓 conv_table.py 逐項統計 Toffoli。

conversion 的程式是 mliston 用 exec 載進一個 dict（scope）的；finish_map.__globals__ 就是那個 dict，
裡面的函式互相呼叫時都從這個 dict 查名字，所以把 dict 裡的函式換成包一層的版本即可。
標記格式和 hooks/stage_tags.py 相同（"@dg:+名稱"／"@dg:-名稱"），fwalk 依層數命名（fw17、fw15…）。
用法：build_mliston.py --hook tools/dqi_gen/hooks/stage_tags.py --hook tools/dqi_gen/conv_redesign/conv_tags.py
注意：要放在會改 scope 的掛鉤（conv_edit.py）之後載入，才包得到改過的函式。
"""
NAMES = ('final_cells', 'centre_fused', 'with_normalized_head', 'update_residues', 'xform', 'multi_div',
         'restore_divide', 'scalar_div', 'top_trace', 'qi_component', 'mul_keep', 'pay_division')


def _search(V7, test):
    """沿著 V7.emit 的 closure／__wrapped__ 一路找，回傳第一個讓 test(f) 為真的函式。"""
    seen, todo = set(), [V7.emit]
    while todo:
        f = todo.pop()
        if id(f) in seen or not callable(f):
            continue
        seen.add(id(f))
        if test(f):
            return f
        for c in getattr(f, '__closure__', None) or ():
            try:
                todo.append(c.cell_contents)
            except ValueError:
                pass
        if hasattr(f, '__wrapped__'):
            todo.append(f.__wrapped__)
    raise KeyError('找不到 conversion')


def conv_scope(V7):
    """取出 conversion 的 scope（finish_map 的 globals）。V7.emit 可能被別的掛鉤包過。"""
    f = _search(V7, lambda f: 'fwalk' in getattr(f, '__globals__', {}) and 'finish_map' in f.__globals__)
    return f.__globals__


def run_cell(V7):
    """fusion_hook.complete() 的 closure 裡放 finish_map 的那一格（換掉它就換掉整個 conversion）。"""
    f = _search(V7, lambda f: 'run' in getattr(getattr(f, '__code__', None), 'co_freevars', ()))
    return f.__closure__[f.__code__.co_freevars.index('run')]


def with_builder(ctx):
    b, V7, CE = ctx.b, ctx.V7, ctx.CE
    s = conv_scope(V7)

    def wrap(owner, name, tag, is_dict=True, namer=None):
        f = owner[name] if is_dict else getattr(owner, name)

        def g(*args, **kw):
            t = namer(*args, **kw) if namer else tag
            b.info_tag('@dg:+' + t)
            try:
                return f(*args, **kw)
            finally:
                b.info_tag('@dg:-' + t)
        g.__wrapped__ = f
        if is_dict:
            owner[name] = g
        else:
            setattr(owner, name, g)

    for nm in NAMES:
        wrap(s, nm, nm)
    # 整個 conversion：正向叫 cv_fwd、返回叫 cv_ret
    cell = run_cell(V7)
    run0 = cell.cell_contents

    def run(builder, D, N, reverse=False, record=None):
        t = 'cv_ret' if reverse else 'cv_fwd'
        b.info_tag('@dg:+' + t)
        try:
            return run0(builder, D, N, reverse, record)
        finally:
            b.info_tag('@dg:-' + t)
    cell.cell_contents = run
    wrap(s, 'fwalk', 'fwalk', namer=lambda b_, A, *a, **k: f'fw{len(A) - 1:02d}')
    O = s['O']
    wrap(O, 'divide_deferred', 'divide_deferred', is_dict=False)
    wrap(O, 'restore_with_shared_norm', 'restore_shared', is_dict=False)
    wrap(CE, 'restore_multi', 'restore_multi', is_dict=False)
    wrap(O.A, 'product', 'product24', is_dict=False)
    wrap(O.A, 'emit_prefix', 'inplace24', is_dict=False)
    wrap(O.A, 'repay_product_input', 'repay24', is_dict=False)
    wrap(O, '_inverse_norm', 'inverse_norm', is_dict=False)
    wrap(s, 'xor_product', 'mul12')
    wrap(s, 'invert_inplace', 'invert12')
