// invsqrt 電路的位元切片模擬器：一個 bit = 一個 x，一次算全部 x。
// 只支援這份電路用到的指令（X/CX/CCX/CZ/Z/CCZ/SWAP/CSWAP/HMR/BIT_INVERT/NEG/Z_POW/條件區塊）。
// 編譯：gcc -O3 -march=native -shared -fPIC ksim.c -o ksim.so
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { OP_X, OP_CX, OP_CCX, OP_CZ, OP_Z, OP_CCZ, OP_SWAP, OP_CSWAP, OP_HMR,
       OP_BINV, OP_NEG, OP_ZPOW, OP_ROT, OP_PUSH, OP_POP };

typedef struct { int32_t op, a, b, c, cond; } Op;

#define BW 256      // 每塊 256 個字 = 16384 個 x
#define MAXQ 64
#define MAXDEPTH 16

static inline uint64_t mix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// 回傳：0 = 跑完；1 = early 模式下遇到壞的 x 提早停。
// xin[nx][W]：x 的每個 bit；xq[nx]：對應的 qubit。
// site[nrot][W]：每個 rotation 作用前那個 qubit 的值。
// phase[3][W]：Clifford+T 相位（單位 1/8 圈）的三個 bit 面。
// bad[W]：x 沒還原或 scratch 沒歸零的 x。
// counts：[0] Toffoli 執行次數總和，[1] T 執行次數總和，[2] rotation 個數，[3] 壞 x 個數。
// dump_at[nd]（遞增）：在執行這些指令「之前」把所有 qubit 存到 dump[nd][nq][W]。
// hashes[nops][2]：每條指令執行後，被寫入的 qubit（最多兩個）的值的雜湊（可為 NULL）。
// order[nblk]：塊的執行順序（early 模式用，先跑最容易出錯的塊）。
int simulate(const Op *ops, int nops, int nq, int nb, int W, int64_t nvalid,
             const uint64_t *xin, const int32_t *xq, int nx, uint64_t seed,
             uint64_t *site, uint64_t *phase, uint64_t *bad, uint64_t *counts,
             const int32_t *dump_at, int nd, uint64_t *dump, uint64_t *hashes,
             const int32_t *order, int early)
{
    int nblk = (W + BW - 1) / BW;
    uint64_t (*Q)[BW] = aligned_alloc(64, sizeof(uint64_t) * BW * MAXQ);
    uint64_t (*B)[BW] = aligned_alloc(64, sizeof(uint64_t) * BW * (nb + 1));
    uint64_t (*C)[BW] = aligned_alloc(64, sizeof(uint64_t) * BW * (MAXDEPTH + 2));
    uint64_t P[3][BW];
    uint64_t ones[BW];
    char is_x[MAXQ];
    memset(is_x, 0, sizeof is_x);
    for (int i = 0; i < nx; i++) is_x[xq[i]] = 1;
    counts[0] = counts[1] = counts[2] = counts[3] = 0;
    if (hashes) memset(hashes, 0, sizeof(uint64_t) * 2 * (size_t)nops);
    int stopped = 0;

    for (int bi = 0; bi < nblk && !stopped; bi++) {
        int blk = order ? order[bi] : bi;
        int w0 = blk * BW;
        int n = (w0 + BW <= W) ? BW : (W - w0);
        for (int w = 0; w < n; w++) ones[w] = ~0ULL;
        // 最後一個字只有一部分 bit 是真的 x
        if (w0 + n == W && (nvalid & 63)) ones[n - 1] = (1ULL << (nvalid & 63)) - 1;
        memset(Q, 0, sizeof(uint64_t) * BW * MAXQ);
        memset(B, 0, sizeof(uint64_t) * BW * (nb + 1));
        memset(P, 0, sizeof P);
        for (int i = 0; i < nx; i++) memcpy(Q[xq[i]], xin + (size_t)i * W + w0, sizeof(uint64_t) * n);
        int depth = 0, hmr = 0, rot = 0, di = 0;
        uint64_t tof = 0, tcnt = 0;
        const uint64_t *top = ones;  // 目前條件堆疊的遮罩

        for (int k = 0; k < nops; k++) {
            const Op o = ops[k];
            while (di < nd && dump_at[di] == k) {
                for (int q = 0; q < nq; q++)
                    memcpy(dump + ((size_t)di * nq + q) * W + w0, Q[q], sizeof(uint64_t) * n);
                di++;
            }
            const uint64_t *m = top;
            uint64_t *tmp = C[MAXDEPTH + 1];
            if (o.cond >= 0 && o.op != OP_PUSH) {
                const uint64_t *bc = B[o.cond];
                for (int w = 0; w < n; w++) tmp[w] = top[w] & bc[w];
                m = tmp;
            }
            int full = (m == ones);
            switch (o.op) {
            case OP_X: { uint64_t *t = Q[o.a];
                for (int w = 0; w < n; w++) t[w] ^= m[w]; } break;
            case OP_CX: { uint64_t *t = Q[o.b]; const uint64_t *c = Q[o.a];
                if (full) for (int w = 0; w < n; w++) t[w] ^= c[w];
                else for (int w = 0; w < n; w++) t[w] ^= c[w] & m[w]; } break;
            case OP_CCX: { uint64_t *t = Q[o.c]; const uint64_t *c1 = Q[o.a], *c2 = Q[o.b];
                if (full) { for (int w = 0; w < n; w++) t[w] ^= c1[w] & c2[w]; tof += 64ULL * n; }
                else for (int w = 0; w < n; w++) { t[w] ^= c1[w] & c2[w] & m[w]; tof += __builtin_popcountll(m[w]); } } break;
            case OP_CZ: { const uint64_t *c1 = Q[o.a], *c2 = Q[o.b];
                for (int w = 0; w < n; w++) P[2][w] ^= c1[w] & c2[w] & m[w]; } break;
            case OP_Z: { const uint64_t *c1 = Q[o.a];
                for (int w = 0; w < n; w++) P[2][w] ^= c1[w] & m[w]; } break;
            case OP_CCZ: { const uint64_t *c1 = Q[o.a], *c2 = Q[o.b], *c3 = Q[o.c];
                for (int w = 0; w < n; w++) { P[2][w] ^= c1[w] & c2[w] & c3[w] & m[w]; tof += __builtin_popcountll(m[w]); } } break;
            case OP_SWAP: { uint64_t *x = Q[o.a], *y = Q[o.b];
                for (int w = 0; w < n; w++) { uint64_t d = (x[w] ^ y[w]) & m[w]; x[w] ^= d; y[w] ^= d; } } break;
            case OP_CSWAP: { const uint64_t *c = Q[o.a]; uint64_t *x = Q[o.b], *y = Q[o.c];
                for (int w = 0; w < n; w++) { uint64_t d = (x[w] ^ y[w]) & c[w] & m[w]; x[w] ^= d; y[w] ^= d; tof += __builtin_popcountll(m[w]); } } break;
            case OP_HMR: { uint64_t *q = Q[o.a], *b = B[o.b];
                uint64_t s = mix64(seed ^ ((uint64_t)hmr * 0xD6E8FEB86659FD93ULL));
                for (int w = 0; w < n; w++) {
                    uint64_t r = mix64(s + (uint64_t)(w0 + w) * 0xA24BAED4963EE407ULL);
                    P[2][w] ^= r & q[w] & m[w];
                    b[w] = (b[w] & ~m[w]) | (r & m[w]);
                    q[w] &= ~m[w];
                }
                hmr++; } break;
            case OP_BINV: { uint64_t *b = B[o.a];
                for (int w = 0; w < n; w++) b[w] ^= m[w]; } break;
            case OP_NEG:
                for (int w = 0; w < n; w++) P[2][w] ^= m[w];
                break;
            case OP_ZPOW: { const uint64_t *q = Q[o.a];  // o.b = 角度，單位 1/8 圈（0..7）
                for (int w = 0; w < n; w++) {
                    uint64_t v = q[w] & m[w], c;
                    if (o.b & 1) { c = P[0][w] & v; P[0][w] ^= v; uint64_t c2 = P[1][w] & c; P[1][w] ^= c; P[2][w] ^= c2;
                                   tcnt += __builtin_popcountll(m[w]); }
                    if (o.b & 2) { c = P[1][w] & v; P[1][w] ^= v; P[2][w] ^= c; }
                    if (o.b & 4) P[2][w] ^= v;
                } } break;
            case OP_ROT:
                memcpy(site + (size_t)rot * W + w0, Q[o.a], sizeof(uint64_t) * n);
                rot++;
                break;
            case OP_PUSH: { const uint64_t *bc = B[o.cond]; uint64_t *nt = C[depth];
                for (int w = 0; w < n; w++) nt[w] = top[w] & bc[w];
                top = nt; depth++; } break;
            case OP_POP:
                depth--;
                top = depth ? C[depth - 1] : ones;
                break;
            }
            if (hashes) {
                int wq[2] = {-1, -1};
                switch (o.op) {
                case OP_X: wq[0] = o.a; break;
                case OP_CX: wq[0] = o.b; break;
                case OP_CCX: wq[0] = o.c; break;
                case OP_SWAP: wq[0] = o.a; wq[1] = o.b; break;
                case OP_CSWAP: wq[0] = o.b; wq[1] = o.c; break;
                case OP_HMR: wq[0] = o.a; break;
                }
                for (int j = 0; j < 2; j++) if (wq[j] >= 0) {
                    uint64_t h = 0; const uint64_t *q = Q[wq[j]];
                    for (int w = 0; w < n; w++) h += mix64((q[w] & ones[w]) + (uint64_t)(w0 + w) * 0x9FB21C651E98DF25ULL);
                    hashes[2 * (size_t)k + j] += h;
                }
            }
        }
        while (di < nd) {  // 排在最後（= nops）的 dump
            for (int q = 0; q < nq; q++)
                memcpy(dump + ((size_t)di * nq + q) * W + w0, Q[q], sizeof(uint64_t) * n);
            di++;
        }
        // 結尾檢查：x 還原、scratch 歸零
        uint64_t nbad = 0;
        for (int w = 0; w < n; w++) {
            uint64_t d = 0;
            for (int q = 0; q < nq; q++) if (!is_x[q]) d |= Q[q][w];
            for (int i = 0; i < nx; i++) d |= Q[xq[i]][w] ^ xin[(size_t)i * W + w0 + w];
            d &= ones[w];
            bad[w0 + w] = d;
            nbad += __builtin_popcountll(d);
        }
        for (int p = 0; p < 3; p++) memcpy(phase + (size_t)p * W + w0, P[p], sizeof(uint64_t) * n);
        counts[0] += tof; counts[1] += tcnt; counts[2] = rot; counts[3] += nbad;
        if (early && nbad) stopped = 1;
    }
    free(Q); free(B); free(C);
    return stopped;
}

// 每個 x 的相位誤差：err[x] = (base[x] << 61) + Σ_j theta[j]·site[j][x] − target[x]（uint64 自然 mod 1 圈）。
// 回傳 min over x of tol − |err|（可為負）；worst_x 回傳最差的 x 的索引。
int64_t eval_margin(const uint64_t *site, const uint64_t *phase, int nrot, int W, int64_t nvalid,
                    const uint64_t *theta, const uint64_t *target, const uint64_t *tol,
                    int64_t *err_out, int64_t *worst_x)
{
    int64_t best = INT64_MAX, wx = -1;
    for (int w = 0; w < W; w++) {
        uint64_t col[64];
        uint64_t p0 = phase[w], p1 = phase[(size_t)W + w], p2 = phase[2 * (size_t)W + w];
        int lim = (int)((int64_t)(w + 1) * 64 <= nvalid ? 64 : nvalid - (int64_t)w * 64);
        for (int i = 0; i < lim; i++)
            col[i] = ((((p0 >> i) & 1) | (((p1 >> i) & 1) << 1) | (((p2 >> i) & 1) << 2)) << 61);
        for (int j = 0; j < nrot; j++) {
            uint64_t s = site[(size_t)j * W + w], t = theta[j];
            for (int i = 0; i < lim; i++) col[i] += t & (0 - ((s >> i) & 1));
        }
        for (int i = 0; i < lim; i++) {
            int64_t x = (int64_t)w * 64 + i;
            int64_t e = (int64_t)(col[i] - target[x]);
            if (err_out) err_out[x] = e;
            uint64_t used = e < 0 ? (uint64_t)(-e) : (uint64_t)e;
            int64_t mg = (int64_t)tol[x] - (int64_t)used;
            if (used > (1ULL << 62)) mg = -(int64_t)(1ULL << 62);
            if (mg < best) { best = mg; wx = x; }
        }
    }
    if (worst_x) *worst_x = wx;
    return best;
}

// ---------------------------------------------------------------- 差異追蹤（kind (b) 用）
// 同時跑「原本」(Q0) 與「在 ins_pos 之前插入 ins_ops」(Q1) 兩份狀態，量測亂數相同。
// dmask[k]：執行原本第 k 條指令之前，哪些 qubit 的值在兩份狀態裡不同（bit q）；dmask[nops] = 結尾。
// chk_at[nchk]（遞增）：在這些指令之前，把兩份狀態存到 dump0 / dump1 [nchk][nq][W]。
static inline void apply_q(uint64_t (*Q)[BW], const Op o, const uint64_t *m, int n)
{
    switch (o.op) {
    case OP_X: { uint64_t *t = Q[o.a]; for (int w = 0; w < n; w++) t[w] ^= m[w]; } break;
    case OP_CX: { uint64_t *t = Q[o.b]; const uint64_t *c = Q[o.a];
        for (int w = 0; w < n; w++) t[w] ^= c[w] & m[w]; } break;
    case OP_CCX: { uint64_t *t = Q[o.c]; const uint64_t *c1 = Q[o.a], *c2 = Q[o.b];
        for (int w = 0; w < n; w++) t[w] ^= c1[w] & c2[w] & m[w]; } break;
    case OP_SWAP: { uint64_t *x = Q[o.a], *y = Q[o.b];
        for (int w = 0; w < n; w++) { uint64_t d = (x[w] ^ y[w]) & m[w]; x[w] ^= d; y[w] ^= d; } } break;
    case OP_CSWAP: { const uint64_t *c = Q[o.a]; uint64_t *x = Q[o.b], *y = Q[o.c];
        for (int w = 0; w < n; w++) { uint64_t d = (x[w] ^ y[w]) & c[w] & m[w]; x[w] ^= d; y[w] ^= d; } } break;
    case OP_HMR: { uint64_t *q = Q[o.a]; for (int w = 0; w < n; w++) q[w] &= ~m[w]; } break;
    }
}

static inline int written(const Op o, int *wq)
{
    switch (o.op) {
    case OP_X: wq[0] = o.a; return 1;
    case OP_CX: wq[0] = o.b; return 1;
    case OP_CCX: wq[0] = o.c; return 1;
    case OP_SWAP: wq[0] = o.a; wq[1] = o.b; return 2;
    case OP_CSWAP: wq[0] = o.b; wq[1] = o.c; return 2;
    case OP_HMR: wq[0] = o.a; return 1;
    }
    return 0;
}

void track(const Op *ops, int nops, int nq, int nb, int W, int64_t nvalid,
           const uint64_t *xin, const int32_t *xq, int nx, uint64_t seed,
           int ins_pos, const Op *ins_ops, int n_ins, uint64_t *dmask,
           const int32_t *chk_at, int nchk, uint64_t *dump0, uint64_t *dump1)
{
    int nblk = (W + BW - 1) / BW;
    uint64_t (*Q0)[BW] = aligned_alloc(64, sizeof(uint64_t) * BW * MAXQ);
    uint64_t (*Q1)[BW] = aligned_alloc(64, sizeof(uint64_t) * BW * MAXQ);
    uint64_t (*B)[BW] = aligned_alloc(64, sizeof(uint64_t) * BW * (nb + 1));
    uint64_t (*C)[BW] = aligned_alloc(64, sizeof(uint64_t) * BW * (MAXDEPTH + 2));
    uint64_t ones[BW];
    if (dmask) memset(dmask, 0, sizeof(uint64_t) * ((size_t)nops + 1));

    for (int blk = 0; blk < nblk; blk++) {
        int w0 = blk * BW;
        int n = (w0 + BW <= W) ? BW : (W - w0);
        for (int w = 0; w < n; w++) ones[w] = ~0ULL;
        if (w0 + n == W && (nvalid & 63)) ones[n - 1] = (1ULL << (nvalid & 63)) - 1;
        memset(Q0, 0, sizeof(uint64_t) * BW * MAXQ);
        memset(B, 0, sizeof(uint64_t) * BW * (nb + 1));
        for (int i = 0; i < nx; i++) memcpy(Q0[xq[i]], xin + (size_t)i * W + w0, sizeof(uint64_t) * n);
        int depth = 0, hmr = 0, ci = 0, split = 0;
        uint64_t dm = 0;
        const uint64_t *top = ones;

        for (int k = 0; k <= nops; k++) {
            if (k == ins_pos) {  // 從這裡開始分成兩份
                memcpy(Q1, Q0, sizeof(uint64_t) * BW * MAXQ);
                split = 1;
                for (int i = 0; i < n_ins; i++) {
                    apply_q(Q1, ins_ops[i], ones, n);
                    int wq[2], nw = written(ins_ops[i], wq);
                    for (int j = 0; j < nw; j++) {
                        uint64_t d = 0;
                        for (int w = 0; w < n; w++) d |= (Q0[wq[j]][w] ^ Q1[wq[j]][w]) & ones[w];
                        dm = d ? (dm | (1ULL << wq[j])) : (dm & ~(1ULL << wq[j]));
                    }
                }
            }
            if (dmask) dmask[k] |= dm;
            while (ci < nchk && chk_at[ci] == k) {
                for (int q = 0; q < nq; q++) {
                    memcpy(dump0 + ((size_t)ci * nq + q) * W + w0, Q0[q], sizeof(uint64_t) * n);
                    memcpy(dump1 + ((size_t)ci * nq + q) * W + w0, split ? Q1[q] : Q0[q], sizeof(uint64_t) * n);
                }
                ci++;
            }
            if (k == nops) break;
            const Op o = ops[k];
            const uint64_t *m = top;
            uint64_t *tmp = C[MAXDEPTH + 1];
            if (o.cond >= 0 && o.op != OP_PUSH) {
                const uint64_t *bc = B[o.cond];
                for (int w = 0; w < n; w++) tmp[w] = top[w] & bc[w];
                m = tmp;
            }
            switch (o.op) {
            case OP_HMR: { uint64_t *b = B[o.b];
                uint64_t s = mix64(seed ^ ((uint64_t)hmr * 0xD6E8FEB86659FD93ULL));
                for (int w = 0; w < n; w++) {
                    uint64_t r = mix64(s + (uint64_t)(w0 + w) * 0xA24BAED4963EE407ULL);
                    b[w] = (b[w] & ~m[w]) | (r & m[w]);
                }
                hmr++; } break;
            case OP_BINV: { uint64_t *b = B[o.a]; for (int w = 0; w < n; w++) b[w] ^= m[w]; } break;
            case OP_PUSH: { const uint64_t *bc = B[o.cond]; uint64_t *nt = C[depth];
                for (int w = 0; w < n; w++) nt[w] = top[w] & bc[w];
                top = nt; depth++; } break;
            case OP_POP: depth--; top = depth ? C[depth - 1] : ones; break;
            }
            apply_q(Q0, o, m, n);
            if (split) {
                apply_q(Q1, o, m, n);
                int wq[2], nw = written(o, wq);
                for (int j = 0; j < nw; j++) {
                    uint64_t d = 0;
                    for (int w = 0; w < n; w++) d |= (Q0[wq[j]][w] ^ Q1[wq[j]][w]) & ones[w];
                    dm = d ? (dm | (1ULL << wq[j])) : (dm & ~(1ULL << wq[j]));
                }
            }
        }
    }
    free(Q0); free(Q1); free(B); free(C);
}

// ---------------------------------------------------------------- 成對刪 Toffoli（「花掉餘裕」用）
// Q1 跳過第 del_pos 條（一個 CCX）。之後每遇到一個 CCX k：如果「Q1 也跳過 k」會讓兩份狀態在
// 所有（條件成立的）shot 上完全一樣，就跳過它並記到 deleted[]。只支援 W ≤ BW（取樣用，一塊跑完）。
// 回傳刪掉的指令數（含 del_pos）；*end_diff = 結尾還不同的 qubit 遮罩。
int track_del(const Op *ops, int nops, int nq, int nb, int W, int64_t nvalid,
              const uint64_t *xin, const int32_t *xq, int nx, uint64_t seed,
              int del_pos, int32_t *deleted, int cap, uint64_t *end_diff)
{
    if (W > BW) return -1;
    uint64_t (*Q0)[BW] = aligned_alloc(64, sizeof(uint64_t) * BW * MAXQ);
    uint64_t (*Q1)[BW] = aligned_alloc(64, sizeof(uint64_t) * BW * MAXQ);
    uint64_t (*B)[BW] = aligned_alloc(64, sizeof(uint64_t) * BW * (nb + 1));
    uint64_t (*C)[BW] = aligned_alloc(64, sizeof(uint64_t) * BW * (MAXDEPTH + 2));
    uint64_t ones[BW];
    int n = W, nd = 0;
    for (int w = 0; w < n; w++) ones[w] = ~0ULL;
    if (nvalid & 63) ones[n - 1] = (1ULL << (nvalid & 63)) - 1;
    memset(Q0, 0, sizeof(uint64_t) * BW * MAXQ);
    memset(B, 0, sizeof(uint64_t) * BW * (nb + 1));
    for (int i = 0; i < nx; i++) memcpy(Q0[xq[i]], xin + (size_t)i * W, sizeof(uint64_t) * n);
    int depth = 0, hmr = 0, split = 0;
    const uint64_t *top = ones;
    for (int k = 0; k < nops; k++) {
        const Op o = ops[k];
        const uint64_t *m = top;
        uint64_t *tmp = C[MAXDEPTH + 1];
        if (o.cond >= 0 && o.op != OP_PUSH) {
            const uint64_t *bc = B[o.cond];
            for (int w = 0; w < n; w++) tmp[w] = top[w] & bc[w];
            m = tmp;
        }
        switch (o.op) {
        case OP_HMR: { uint64_t *b = B[o.b];
            uint64_t s = mix64(seed ^ ((uint64_t)hmr * 0xD6E8FEB86659FD93ULL));
            for (int w = 0; w < n; w++) {
                uint64_t r = mix64(s + (uint64_t)w * 0xA24BAED4963EE407ULL);
                b[w] = (b[w] & ~m[w]) | (r & m[w]);
            }
            hmr++; } break;
        case OP_BINV: { uint64_t *b = B[o.a]; for (int w = 0; w < n; w++) b[w] ^= m[w]; } break;
        case OP_PUSH: { const uint64_t *bc = B[o.cond]; uint64_t *nt = C[depth];
            for (int w = 0; w < n; w++) nt[w] = top[w] & bc[w];
            top = nt; depth++; } break;
        case OP_POP: depth--; top = depth ? C[depth - 1] : ones; break;
        }
        if (k == del_pos) {
            memcpy(Q1, Q0, sizeof(uint64_t) * BW * MAXQ);
            split = 1;
            apply_q(Q0, o, m, n);
            if (nd < cap) deleted[nd] = k;
            nd++;
            continue;
        }
        int skip = 0;
        if (split && o.op == OP_CCX) {
            // 跳過 k 之後兩份狀態會不會一樣？（條件不成立的 shot 上本來就要一樣）
            uint64_t badw = 0, any = 0;
            for (int w = 0; w < n && !badw; w++) {
                uint64_t other = 0;
                for (int q = 0; q < nq; q++) if (q != o.c) other |= Q0[q][w] ^ Q1[q][w];
                uint64_t d = Q0[o.c][w] ^ Q1[o.c][w];
                uint64_t prod = Q0[o.a][w] & Q0[o.b][w] & m[w];
                badw |= (other | (d ^ prod)) & ones[w];
                any |= d & ones[w];
            }
            skip = !badw && any;
        }
        apply_q(Q0, o, m, n);
        if (split) {
            if (skip) { if (nd < cap) deleted[nd] = k; nd++; }
            else apply_q(Q1, o, m, n);
        }
    }
    uint64_t dm = 0;
    if (split)
        for (int q = 0; q < nq; q++) {
            uint64_t d = 0;
            for (int w = 0; w < n; w++) d |= (Q0[q][w] ^ Q1[q][w]) & ones[w];
            if (d) dm |= 1ULL << q;
        }
    *end_diff = dm;
    free(Q0); free(Q1); free(B); free(C);
    return nd;
}
