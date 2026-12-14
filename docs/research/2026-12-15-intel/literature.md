# Literature and technique sweep (2026-12-15), Verifiable Quantum Circuit Compilation

Scope: 2023-2026 constructions that could give the top teams a 5-8% edge over the public level (invsqrt 60,127.77 @ 36q, dqi 3.0549e11 @ 900q, dfthcsos 244.11M). Generic web queries only. No file in the repo was touched, nothing was submitted.

Evidence tags used below:
- [TEXT] = I read the paper's extracted body text (pdftotext) myself.
- [ABS] = only the abstract or a search snippet was available.
- [INF] = my own inference or arithmetic, not stated by the source.

## 0. Executive reading

1. The published science is BEHIND the public frontier on dqi and invsqrt. The best published AI-discovered RS decoder (Gu et al., arXiv:2610.22367) is 4.4e5 Toffoli at 1,837 qubits. Our public d856de9b is 3.16e5 Toffoli at 900 qubits. Their Coulomb 1/|r| circuit (1,140 T, 142 q at 2e-6 error) is a different precision regime from our 36-qubit, 1,433-Toffoli, 2^-24 relative-error circuit. So no paper hands us a drop-in 5% on dqi or invsqrt.
2. The competition paper itself says (Acknowledgments) "Our internal results show that all three benchmarks can be further improved beyond the circuits reported to date", and the Google blog says a hash of Google's internal circuits is published and will be revealed after the competition. [TEXT, plus the Google open-source blog]. So headroom exists, but its construction is unpublished.
3. The ecdsa.fail census (arXiv:2609.09582) is the best evidence of HOW such headroom was found in a sister competition: 61% of 400 accepted commits were dead-code/width truncation, with narrowing comparators and arithmetic to the bits that can matter being the biggest single family (149). Another 12.5% were scratch and ancilla-lifetime changes, and 5.5% were MBU. A few rare structural changes (inversion algorithm, fusion, MBU) moved the frontier most. [TEXT]
4. The most transferable new idea for the chemistry task is in Gu et al. Sec. IV: choose the data so the lookup is cheap (equal alias rows, frame blocks, repeated-subtree pruning), taking the Fe2S2 alias-table QROM from 41,000 to 10,000 Toffoli. They explicitly say that in DFTHC "the factorization is not unique, and a circuit-aware choice could make its coefficient data repeated or sparse and therefore cheaper to load." [TEXT]
5. Competition facts worth keeping in mind: three single-task prizes of $10k each, and the top 6 take the leaderboard prizes. Top score 36.40 vs ours 33.63 means the top teams' product of three cost ratios is about 21% lower than ours ((36.40/33.63)^3 = 1.27), i.e. either about 8% on each task or about 20% on one.

## 1. Competition-owned sources (read first)

| Ref | URL | What it gives |
|---|---|---|
| Khattar, Rubin, Gidney, Broughton, Low, Babbush, "Leveraging verifiable structure in quantum circuits ... agentic AI", arXiv:2610.23832 | https://arxiv.org/abs/2610.23832 (PDF https://arxiv.org/pdf/2610.23832) | The benchmark definitions. I read the full text. |
| Google open source blog, "Announcing the verifiable quantum circuit compilation competition on Kaggle" | https://opensource.googleblog.com/2026/10/announcing-verifiable-quantum-circuit-compilation-competition-on-kaggle.html | Says internal Gemini runs improved all three benchmarks and a hash of those circuits will be revealed afterwards. |
| Gu, Kemeny, Yelin, Lukin, "Discovering state-of-the-art quantum circuits with large language models", arXiv:2610.22367 | https://arxiv.org/abs/2610.22367 | Same group of tasks (RS decoding for DQI, Coulomb potential, lookup tables). Cited by the competition paper as parallel work. NOT in our 2026-12-11 literature note. |
| Long et al., ECDSA.Fail, arXiv:2609.09582 | https://arxiv.org/pdf/2609.09582 | Census of 400 accepted commits in a sister kickmix competition, plus the nonce/reroll caveat. NOT in our earlier note. |
| Shirobokov, Jaderberg et al., "Discovering formally verified quantum programs with AI", arXiv:2611.09822; DeepMind blog | https://arxiv.org/abs/2611.09822 ; https://deepmind.google/blog/finding-faster-quantum-algorithms-with-agents-and-formal-verification/ | [ABS] Fusion 11.8x lower qubit-x-ops, arcsin 290x, P450 memory 481 to 333 qubits "by replacing bulky memory lookups". No construction details visible. |
| Reducing RSA-2048 factoring below 1e9 Toffolis, arXiv:2611.31158 | https://arxiv.org/abs/2611.31158 | [ABS plus text skim] Shared lookups and certified-bounded compressed registers; not directly transferable. |

Facts from the competition paper that matter for scoring (all [TEXT]):
- invsqrt reference: Q=260, 7,735 Toffoli, 37 rotations, C=7,988. Rotations are priced at 0.56*log2(1/eps)+5.3 T each, with eps = pi*min_x(tol(x)-|err(x)|)/n_rot. Exhaustive over all 3,133,452 inputs x 64 shots (about 2.0e8 shots), k=0 failures allowed.
- dqi reference: 1,893 qubits, 5,725,461 Toffoli. Verifier draws weight w with E[w] about 31.05 and P(w=35) about 2.8%. R(eps+) = ln2 / -ln(1/2 + 2*sqrt(eps+)); zero failures at N=102,400 gives eps+ = 8.66e-4 and R=1.19126. I recomputed the failure price: +0.46% per failure for the first failure, +0.85% for 2, +1.8% for 5, +3.2% for 10, +4.3% for 15, +7.1% for 30 [INF, computed from the formula].
- chemistry: score = lambda_eff*T*Q; Anglesk circuits must stay within 128 qubits; Outer, Inner and Givens are priced by black-box heuristic formulas (Table 3 of Low et al. PRX 2025); symmetry shift fixed; Lambda > 49.0 Ha, Egap > 3.914898 Ha floors.

## 2. invsqrt (cost = Q x (Toffoli + T/4); ours 36 q, C=1670.2)

Context from our repo: family-C is a digit-recurrence design (root, then long division rows with Gidney adders), the phase is applied bit by bit while the result is produced (33 rotations, about 237 Toffoli-equivalents, about 14% of C), and 36 -> 35 qubits was shown infeasible (every instant has 36 live wires).

### 2.1 Findings

F-I1. Controlled add-subtract costs n-1 Toffoli, not 2n-1 (arXiv:2410.00899, "Quantum schoolbook multiplication with fewer Toffoli gates"). [TEXT of html]
- Construction: a controlled adder (2n-1 / 2n+1 Toffoli) is replaced by an adder sandwiched between two multi-target CNOTs controlled on the select bit; subtraction is the same adder on a bit-flipped operand. Cost n-1 (no carry-out) or n (carry-out).
- Multiplier: n^2+4n+3 vs 2n^2+n; modular multiplier 0.5n^2+1.5n vs n^2.
- Mapping: any place where family-C or a rebuilt design uses a controlled add (restoring-division rows, controlled corrections, the final multiply of a Newton-style design) should be checked for whether it already uses the add/subtract formulation. Non-restoring division rows are natural add/subtract rows. Our #36 and #63 reports show rows already at about 7-10 Toffoli for 9-10 bit rows, so family-C very probably already does this. Gain if not: unknown; likely 0.
- URL: https://arxiv.org/abs/2410.00899

F-I2. Gu et al. Coulomb potential design (Sec. III.2). [TEXT]
- Techniques: (a) add partial products of the three squares directly into one accumulator (no product registers); (b) normalize d^2 = 2^e*u and use the exponent parity plus the 6 leading mantissa bits to pick one of 128 LINES; the next 6 bits are a local coordinate so each line costs at most 6 controlled additions instead of a multiplication; (c) a larger lookup is affordable because MBU of the lookup costs 17 Toffoli instead of 126; (d) coefficients fitted offline to the EXACT integer computation (truncations, omitted product columns, shifts, rounding share one error budget).
- Result: 6,355 T/252 q -> 1,140 T/142 q at 1.9e-6 error.
- Mapping: our target is 2^-24 relative error (about 6e-8), roughly 30x tighter, and Q=36 forbids materializing a 24-bit approximation register. The design principle (finer table with lower degree, MBU of the lookup, exact-integer fitting) is only useful if a Q>=40 table-based architecture can beat 1670 per 36 q; our own #27/#28 (narrow divisor + cubic) lost. Estimated gain: <= 0 at Q=36. Do not pursue as a replacement; useful only as a source of the "fit to the exact integer circuit" discipline (probably already in family-C's anchors).
- URL: https://arxiv.org/abs/2610.22367

F-I3. Phase additivity and fixed rotation-cost formula. [TEXT, INF]
- Rotation cost is 0.56*log2(1/eps)+5.3 T with eps proportional to the worst-case margin / n_rot. Each doubling of the worst-case margin saves 0.56 T per rotation, i.e. 33*0.56/4 = 4.6 Toffoli-equivalents = 0.28% of C. A 4x larger margin gives about 0.55%. Reducing n_rot by k saves about k*7.2 Toffoli-eq per rotation removed (0.43% of C per rotation).
- Our repo already tried to relax rotation precision (#17) and to remove rotations (#48). Nothing new, only a reminder of the exchange rate.

F-I4. Space-time/ancilla frameworks that could help find a 35/34-qubit schedule.
- Spooky pebble games (Gidney 2019 blog; Kornerup-Sadun-Soloveichik, arXiv:2110.08973): MBU-based "ghost" pebbles let you drop a value whose uncompute you cannot yet do, at a cost of quadratic time and constant space factor. https://algassert.com/post/1905 ; https://arxiv.org/abs/2110.08973 . [ABS] Our #57/#62 effectively tried the pointwise version and failed because values could not be rebuilt by CX or one AND.
- Conditionally clean ancillae (Khattar-Gidney, arXiv:2407.17966, Quantum 2025): n-controlled NOT 2n Toffoli with 2 clean ancillae; incrementer 3n; quantum-classical comparator 3n with log* n ancillae; unary iteration 2.5N (1.25N with n dirty ancillae); "laddered toggle detection" swaps clean for dirty at 2x Toffoli. https://arxiv.org/abs/2407.17966 [ABS]. Mapping: the 6-9 "clean wires" in family-C rows are what limits Q; a comparator/incrementer built on dirty wires from idle registers could free qubits at 2x cost of those small pieces. Our #63 found each Q step costs +197..+344 Toffoli vs a budget of +43; the dirty-ancilla variants are 2x on small pieces and might change those numbers, but unclear. Probability of a net gain: low (about 5%).
- MBUndo (arXiv:2611.02345): automatic sound MBU insertion; reports T-gate reductions >36.5% over uncomputation synthesizers on 22 benchmarks. https://arxiv.org/abs/2611.02345 [ABS]. Our circuits already have MBU by hand; a mechanical pass finding more sound measurement points is the tool-shaped version of #58/#62. Low gain expectation.

F-I5. Digit-recurrence variants (speculative, [INF]): radix-4 or redundant-digit (SRT-style) rows to halve the number of long-division rows, and non-restoring square-root literature (Munoz-Coreas/Thapliyal, arXiv:1712.08254; Qrisp implementation arXiv:2507.12603, T-count 14n-14; division designs arXiv:2403.01206, arXiv:2603.18110 with COMP-N-SUB costing about one addition). These are T-count-oriented designs for general n, all above the specialized family-C numbers. No evidence they beat 7-10 Toffoli/row.

### 2.2 invsqrt verdict
No literature item is likely to give >=2% on invsqrt. The only ways to 5%+ are a Q reduction (-2.8% per qubit) or a new digit-recurrence structure; the literature does not supply either.

## 3. dqi (cost = R x Q^2 x T; ours 900 q, 316,112 T/shot)

Exchange rates [INF, computed]: 1 qubit = 0.222% = 702 Toffoli; 1 failed shot = 0.46% (about 2.07 qubits, 1,450 Toffoli).

### 3.1 Findings

F-D1. Gu et al. BM-based decoder (Sec. I.1 and SI). [TEXT]
- Construction: Berlekamp-Massey instead of EEA. (1) Conditional routing: swap sigma with the shifted template tau under the "replace" flag so one shared update serves both branches; (2) rescaled update: the replace case equals the standard one up to a nonzero factor, so the displaced template is not stored; (3) implicit discrepancy: invariant sigma_0*delta = 1 so delta is read from sigma_0; the discrepancy register is erased by MBU and recomputed in the reverse pass from sigma; (4) bounded history stack of 1 entry (19 qubits) instead of 35 (665 qubits), failing with probability about 1e-4; (5) adaptive coefficient ranges (classically profile BM on the DQI input distribution and update only a prefix of coefficients per round, combined failure 1.4e-4); (6) evaluator in place over the syndrome words (omega = sigma*S mod z^35 overwrites S_1..S_35, last 35 words become zero workspace); (7) PHASE-ONLY error recovery: the parity <c_j,e_j> = Tr(mu_j e_j), so per-root phase is Tr(nu_j * omega(beta_j) * Psi(beta_j)), bilinear, 12 Toffoli per root plus an 11-Toffoli root test = 23 per position; (8) Psi = 1/sigma' mod sigma computed ONCE by an EEA on half-degree operands using sigma = E^2 + z*O^2 (char 2), sigma' = O^2, so only a degree-17 EEA is needed (44,000 Toffoli each way).
- Totals: 4.4e5 Toffoli, 1,837 qubits (T*Q gain 12x over reference 5.1e6/1,938).
- Mapping: d856 is already at 316k/900 q, so the whole is not an upgrade. Items (7) and (8) are the interesting ones to AUDIT against d856's unknown "converter" (the repo notes the 4b57 converter source is not public): if d856 does not use the sigma' = O^2 half-degree trick for its reciprocal/extraction step, that step could drop to roughly a quarter. The scan in d856 is already 11/position (13-input AND), i.e. cheaper than 23, so it must be using a linearization (omega*Psi mod sigma folded into a precomputed polynomial) that makes the phase bit linear in precomputed registers. Gain estimate: unknown; if the extraction/reciprocal step is about 40-60k Toffoli of the 127k forward half, a 2x improvement on it would be 6-9% of T. Probability that d856 lacks the trick: perhaps 20-30% [INF].
- Failure trade: Gu accept 1e-4 failures. Under our R(eps+) that costs about +4-6%, so the "accept failure to save state" trade is only attractive when it saves >= 2 qubits per 1e-5 of failure rate. Their 19-qubit history saving is worth 4.2% at our price vs about +6% in failures: a loss. Our #14 and #69 conclusions are consistent.
- URL: https://arxiv.org/abs/2610.22367

F-D2. Reference decoder structure (competition paper). [TEXT] EEA with synchronized registers (Proos-Zalka), Itoh-Tsujii inversion (315 Toffoli, 48 scaffold qubits), 63-Toffoli Karatsuba GF(2^12) multiplication, per-position inversion 351 Toffoli. Every public improvement already removed these. Nothing to take.

F-D3. GF(2^m) multiplication and inversion. [ABS, partly INF]
- arXiv:2501.16136 (Yosri, Gavinsky, Maslov: ancilla-free Karatsuba multiplication), arXiv:2511.20618 (CNOT-oriented asymptotic improvement; Toffoli counts 27 for m=8, 81 for m=16, no m=12 row). Fan-Hasan bilinear formulae give 44 products for 12-term binary polynomials (from our earlier note). Our earlier estimate stands: multiplier sites are 0.27% of d856's Toffoli, so each 5-Toffoli saving per site is about 0.006%. No gain.

F-D4. Spooky pebbling / MBU on the reversal half. d856 spends about 144k Toffoli reversing a 127k forward half. MBU only helps when the phase fix-up function of the retained data is cheap: the parity c.g(s) of a garbage register g(s) that is nonlinear in the retained syndrome requires re-evaluating g, so it brings no saving except for AND-like intermediate products (which d856 already erases by HMR + CZ). The Gu paper uses exactly this (MBU on the discrepancy register, reconstructing it from sigma_0). [TEXT, INF]. No gain expected.

F-D5. Nonce/reroll as a score lever. ECDSA.Fail documents that the verifier seed is a hash of the circuit, so semantically equal variants draw different test sets; about 4.8% of accepted commits were pure "nonce rerolls", and about half of audited commits had one. [TEXT] In our competition the private salt differs from the public one, so rerolling only changes the lottery ticket, not the expectation. The already-prepared "two different dqi bytes in the two final selections" gives min of two draws: expected failures of about 0.6-0.77 per draw -> about +0.02 score. Confirmed as the only cheap dqi lever from this angle.

### 3.2 dqi verdict
Literature has no construction better than d856. One audit item (F-D1 items 7-8 vs d856's extraction step) is the only plausible source of >=2%, at about 20% odds.

## 4. dfthcsos (cost = lambda_eff x T x Q; ours 244,112,066; loaders about 50% of T)

Our known facts: T=12,862, Q=405; 15 angle loaders at 3,220 Toffoli per pass (two passes counted); each Toffoli saved per pass is worth 0.0155% of cost (+0.0017 score); loaders map an 11-bit address to 35 word bits through an XOR-AND network.

### 4.1 Findings

F-C1. Circuit-aware data design (Gu et al. Sec. IV, Fe2S2 alias select). [TEXT]
- Techniques: (i) permute table rows so Pauli operators related by fixed Clifford "frames" form power-of-two blocks (frame-block Select: 41,000 down to 3,327 plus 534 Toffoli); (ii) choose alias pairings so neighbouring rows are IDENTICAL (A,A,B,B instead of A,B,A,B), then use a variable-spaced QROM (Sanders et al., arXiv:2007.07391) that skips an address bit whenever two subtrees hold the same sequence of words: 18,463 of 20,374 spin-related row pairs identical; alias-QROM cost 41,000 (row-by-row) / 13,000 (merged-repeat baseline) -> 10,000; (iii) MBU of the fields with a single phase-correction pass over the address (782 Toffoli).
- Their explicit remark: for DFTHC "the factorization is not unique, and a circuit-aware choice could make its coefficient data repeated or sparse and therefore cheaper to load."
- Mapping to our task: our table already has hand-found structure (bit6 xor bit5 is a fixed function of the low address bits; the delta of bit 0 across batches is separable, per the 2026-12-11 chem report), and the repo's "regauge" recovered 426-490 Toffoli for free. Gu's point suggests searching the freedoms that do not change the Hamiltonian: sign flips of each u_b, permutations of vectors within a rank block, permutations of c copies and of ranks, and any O(2) rotation inside pairs of vectors with equal weight across all C copies (only exists if the weights coincide, so probably rare) - and choosing them to maximize repeated words / low-rank delta bits BEFORE quantization. This is the "keep loader structure when quantizing" item our report already ranked as most valuable. Gain: each 4% reduction of loader Toffoli is 2% of cost. Probability of reaching that: perhaps 10-15% in the remaining weeks [INF].
- URL: https://arxiv.org/abs/2610.22367 ; https://arxiv.org/abs/2007.07391

F-C2. QROM cost formulas (for our loaders they all lose, but they bound what generic methods can do).
- Halving the cost of QROM (Motlagh-Pocrnic, arXiv:2605.20334): with dirty qubits 2N/lambda + 2b(lambda-1) + 2*lambda - 6 Toffoli (previous 2N/lambda + 4b(lambda-1)); MBU uncompute from 2N/lambda' + 4*lambda' to 2N/lambda' + 2*lambda' - 6. https://arxiv.org/abs/2605.20334 [ABS]. Our earlier estimate stands: 700-900 per loader vs our 199-244.
- Plain QROM with block size Lambda: N/Lambda + (Lambda-1)*b - 1 (Berry et al.; quoted in a later paper) [ABS via search]. Sanders variable-spaced: "cost does not depend on output bit width" [ABS].
- SOS first-quantised chemistry (arXiv:2611.24885) uses SELECT-XOR with SELECT-Z uncomputation and MBU for QROAM. https://arxiv.org/abs/2611.24885 [ABS]. Not applicable to the angle loaders as formulated (XOR-delta networks), since our loaders are not generic QROM.

F-C3. Counting argument for what loader floors look like [INF, my arithmetic]. A loader is an XOR-AND network with 11 address inputs and 35 outputs, so about 35*1,219 = 42.7k table bits of information. Each AND gate selects two XOR-combinations of all earlier wires (about 2*(11+i) bits) and each output selects a combination of all wires (about 35*(11+k) bits). For random data this gives k about 179 ANDs per loader. The public loaders use 200-244 on structured (non-random) data, so the structure is not yet fully exploited, but the counting bound is not a proof of slack. The community's own tool (manwithacat, "Better Living Through Chemistry") reports that their generic builder yields 3,612-4,280 per pass vs 3,220 published, and that 64 seeds of the ThemBones builder give only three distinct counts, so random restarts of known builders are exhausted.

F-C4. What does NOT help: Givens/THC alternatives (arXiv:2501.06165 BLISS-THC, arXiv:2502.15882 spectrum amplification) reduce lambda or Givens cost, but here the symmetry shift and the Givens black box are fixed by the benchmark. [TEXT of benchmark definition]

### 4.2 dfthcsos verdict
One plausible >=2% path (F-C1: structure-preserving or structure-creating choice of gauge/ordering before quantization, plus subtree-pruned loaders). It is the same direction the repo already identified; the literature supports it with a concrete 4x success in a sister problem but gives no new algorithm for our table.

## 5. Top 5 findings by chance of >=2% on a task

| Rank | Finding | Task | Mechanism | Rough gain | Odds of landing >=2% |
|---|---|---|---|---|---|
| 1 | Gu Sec. IV: choose data so the lookup is repeated/pruned (variable-spaced QROM) | chem | Pick gauge/ordering/quantization jointly with loader structure; prune identical subtrees | 4% loader cut = 2% cost; sister problem got 4x on its QROM | 10-15% |
| 2 | Gu Sec. I.1 items 7-8: phase-only trace and reciprocal via half-degree EEA (sigma' = O^2, sigma = E^2 + zO^2) | dqi | Audit d856's extraction/reciprocal step for this trick; if absent, that step could shrink about 2-4x | 3-9% of T if the step is 40-60k and not already optimal | about 20% that d856 lacks it |
| 3 | ECDSA.Fail census: exhaustive-simulation gate ablation and width narrowing | invsqrt (also dqi) | Per-gate replace/delete with exact check over all 3.13M inputs (about 2 s per candidate at the stated kickmix throughput, so a few thousand candidates run in hours on 20 cores) | each removed Toffoli is 0.07% of C; need about 30 for 2% | 5% (worst-case margin is 0.9996 of tolerance, so little slack) |
| 4 | Conditionally clean/dirty ancillae (arXiv:2407.17966) plus MBUndo (arXiv:2611.02345) for 35 or 34 qubits | invsqrt | Rewrite the 6-9 clean-wire pieces (comparators, incrementers, small ANDs) with dirty ancillae at 2x on those pieces to remove one wire | -2.8% per qubit if paid for under +43 Toffoli | about 5% |
| 5 | Controlled add-subtract n-1 vs 2n-1 (arXiv:2410.00899) | invsqrt | Verify every conditional add in family-C is already of the add-subtract form | 0 if used, otherwise up to a few percent | under 5% (probably already used) |

Honest note: ranks 3-5 are mostly checks that the public design already contains the trick. The one item with a real structural upside is rank 1; rank 2 is a cheap audit.

## 6. Other observations that may matter for strategy

- Single-task prizes ($10k each) reward winning one task outright. Chemistry is where our own pipeline equals the public best and where the structure-aware route has a published precedent.
- The Kaggle public notebooks as of 2026-12-14 (Seven Controls V2, Eight Control Inverse Shift, one-norm refits) are micro-gains: "Seven Controls V2" saves 1/16 Toffoli per input (about 2.25 units of cost out of 60,128, about 0.004%). The leaderboard top is more than 20x beyond that scale. [TEXT of notebooks, read as data only, not executed]. So the public trail will not close the gap; the top teams are using something unpublished.
- Kaggle discussion pages are JavaScript-rendered and not readable with the fetch tool; I could not read the "DQI: The baselines" or other threads.
- Papers whose text I could only read as abstracts [ABS]: 2611.31158, 2611.09822, 2510.00840, 2603.18110, 2605.20334, 2611.24885, 2611.02345, 2407.17966. Their formulas above are from abstracts and search snippets, so check the originals before relying on them.
- Resource-model note: our earlier literature note said nothing >=3% existed for dqi and chem. After reading Gu et al. in full text, that stays true for dqi (only an audit), but for chem the data-design remark (F-C1) sharpens it.

## 7. Files and downloads (all under the scratchpad)
- Competition paper text: /tmp/claude-1000/s/315755228226/scratchpad/dl/khattar2610/p.txt
- Gu et al. text: /tmp/claude-1000/s/315755228226/scratchpad/dl/gu2610/p.txt
- ECDSA.Fail text: /tmp/claude-1000/s/315755228226/scratchpad/dl/ecdsa2609/p.txt
- RSA RNS paper text: /tmp/claude-1000/s/315755228226/scratchpad/dl/rsa2611/p.txt
- Kaggle notebooks (read as JSON data via python3 -I, never executed): under /tmp/claude-1000/s/315755228226/scratchpad/dl/ in directories named author_kernel (for example kalidenaiarys_vqcc-33-63550-lb-seven-controls-for-invsqrt)
