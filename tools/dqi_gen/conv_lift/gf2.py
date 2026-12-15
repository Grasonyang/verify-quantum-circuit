"""GF(2) 線性代數小工具（向量用 Python int 的位元表示）。"""


class Basis:
    """增量式消去：記住每個基底向量是由哪些輸入組成（coords 用輸入序號的位元遮罩）。"""

    def __init__(self):
        self.piv = {}      # 最高位 -> (向量, 組合遮罩)
        self.n = 0         # 已加入的獨立向量數

    def reduce(self, v):
        """回傳 (餘數, 用到的基底組合遮罩)。"""
        m = 0
        while v:
            h = v.bit_length() - 1
            p = self.piv.get(h)
            if p is None:
                break
            v ^= p[0]
            m ^= p[1]
        return v, m

    def add(self, v):
        """加入向量；獨立就回傳 True。"""
        r, m = self.reduce(v)
        if not r:
            return False
        self.piv[r.bit_length() - 1] = (r, m | (1 << self.n))
        self.n += 1
        return True

    def coords(self, v):
        """v 在「加入順序的基底」下的座標（位元遮罩）；不在張成空間裡回傳 None。"""
        r, m = self.reduce(v)
        return None if r else m

    def __len__(self):
        return self.n


def rank(vecs):
    b = Basis()
    for v in vecs:
        b.add(v)
    return len(b)


def span_key(vecs):
    """子空間的標準形（最簡列梯形 tuple），子空間相同 ⇔ key 相同。"""
    piv = {}
    for v in vecs:
        while v:
            h = v.bit_length() - 1
            if h in piv:
                v ^= piv[h]
            else:
                piv[h] = v
                break
    keys = sorted(piv, reverse=True)
    for i, h in enumerate(keys):
        for h2 in keys[:i]:
            if piv[h2] >> h & 1:
                piv[h2] ^= piv[h]
    return tuple(piv[h] for h in keys)
