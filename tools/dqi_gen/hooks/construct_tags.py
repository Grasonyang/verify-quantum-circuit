"""掛鉤：在「構造層級」的 Python 函式進出時寫 INFO_TAG，讓 stage_table.py --leaf 能按構造統計 Toffoli。

哪些函式算構造：名字符合下面 PATTERN 的（乘法、反元素、相位償還、零測試、除法、closing…）。
和 stage_tags.py 一起用：--hook hooks/stage_tags.py --hook hooks/construct_tags.py
標記格式同 stage_tags.py（"@dg:+名稱"／"@dg:-名稱"），名稱 = 函式名。
"""
import re
import sys

PATTERN = re.compile(r'product|inverse|invert|phase|zero|divide|div$|_div|closing|restore|scale|norm|query|border|'
                     r'cswap|rotate|toggle|erase|repay|pay$|pay_|mul_keep|carry|centre|diagonal|transform|xform|'
                     r'ripple|gauge|handoff|cell|jet|kernel_|tensor|accumulate|upper|lower|route|header|trace')
SKIP = {'kernel', 'multiplication_tensor', 'symmetric_tensor', 'tensor_value', 'norm_columns', 'quadratic_basis'}


def with_builder(ctx):
    b = ctx.b
    V7 = ctx.V7
    emit0 = V7.emit

    def prof(frame, event, arg):
        if event != 'call' and event != 'return':
            return
        nm = frame.f_code.co_name
        if nm[0] == '<' or nm in SKIP or not PATTERN.search(nm):
            return
        b.info_tag(('@dg:+' if event == 'call' else '@dg:-') + nm)

    def emit(*args, **kw):
        sys.setprofile(prof)
        try:
            return emit0(*args, **kw)
        finally:
            sys.setprofile(None)
    V7.emit = emit
