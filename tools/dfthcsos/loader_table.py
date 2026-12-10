"""loader 要載入的表：angle word → 每個 ANGLE_k 的差分 delta、dead word、兩個方向都一樣的組合（kernel）。

官方的 ANGLE_k 契約（verifiers/dfthcsos/SCORING_README.md「What a submission must do」）：
  75 個 word 每 J 個一批（不足補 0），共 K = ceil(75 / J) 批。
  ANGLE_k: |a>|z> -> |a>|z XOR delta[k, a]>，delta[0] = batch[0]，delta[k] = batch[k] XOR batch[k-1]。
  正向依序跑完，word 暫存器裝的是 batch[k]；反向跑回來要清成 0。
所以 ANGLE_k 開始時，word 暫存器裝的是 batch[k-1]（正向）或 batch[k]（反向），兩者差 delta[k]。
"""

import math

import numpy as np

from gf2 import from_bools, left_kernel


def batches(words, J):
    """(num_vectors, 75) 的 word → K 個 (num_vectors, J) 的批次（最後一批補 0）。"""
    num_vectors, num_angles = words.shape
    K = math.ceil(num_angles / J)
    padded = np.zeros((num_vectors, K * J), dtype=np.int64)
    padded[:, :num_angles] = words
    return [padded[:, k * J:(k + 1) * J] for k in range(K)]


def word_bits(batch, brot):
    """(num_vectors, J) 的 word → J * brot 個位址函數（int），順序是 word_0 的 bit 0, 1, ...。"""
    funcs = []
    for j in range(batch.shape[1]):
        for b in range(brot):
            funcs.append(from_bools((batch[:, j] >> b) & 1))
    return funcs


def dead_words(words, tree):
    """dead word：旋轉時 parent 的振幅恰好是 0，word 換成任何值，解出來的向量都一樣。

    官方解碼（dfthc_math.reconstruct_u_vectors）從 e_0 出發，child 一開始是 0；
    word = 0 時 sin = 0，child 維持 0；之後以 0 為 parent 的旋轉都不改變向量。
    """
    num_vectors = words.shape[0]
    zero = np.ones((num_vectors, tree.max() + 1), dtype=bool)
    zero[:, 0] = False
    dead = np.zeros(words.shape, dtype=bool)
    for t, (parent, child) in enumerate(tree):
        dead[:, t] = zero[:, parent]
        zero[:, child] = zero[:, parent] | (words[:, t] == 0)
    return dead


def loader_tables(words, J, brot):
    """每個 ANGLE_k 要 XOR 進 word 暫存器的 delta，以及開始時暫存器的內容（正向）。

    回傳 list，每項 dict：
      delta    J*brot 個 int（位址函數）
      incoming J*brot 個 int：正向時暫存器裡的 batch[k-1]
      kernel   list of (λ, pivot, func)：λ·delta = 0 的組合；λ·暫存器 兩個方向都等於 func，
               可以當免費的 feature，而且 pivot 那一位的 delta 不用寫（由其他位自動推出）
    """
    tables = []
    previous = None
    for batch in batches(words, J):
        delta_words = batch if previous is None else batch ^ previous
        delta = word_bits(delta_words, brot)
        incoming = word_bits(np.zeros_like(batch) if previous is None else previous, brot)
        kernel = []
        for lam in left_kernel(delta):
            pivot = lam.bit_length() - 1
            func = 0
            for i in range(len(incoming)):
                if (lam >> i) & 1:
                    func ^= incoming[i]
            kernel.append((lam, pivot, func))
        tables.append({"delta": delta, "incoming": incoming, "kernel": kernel})
        previous = batch
    return tables
