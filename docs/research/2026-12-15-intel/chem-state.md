# dfthcsos (chemistry) state digest, 2026-12-15

Sources read: docs/progress.md, docs/research/2026-12-11-chem-generators.md, 2026-12-11-literature.md, tools/dfthcsos/README.md (all rounds), module docstrings (costs.py, model.py, inputs.py), GitHub issues #2 #5 #8 #9 #10 #11 #44 #45 #46 #59 with comments, the official verifier source (verifiers/dfthcsos/verify.py, SCORING_README.md, scoreinfra/{circuits,dfthc_math,costs_prepare}.py), competition rules/evaluation text and the paper text (Benchmark III, Sec. III.C).
Everything marked "NEW (measured today)" was computed read-only from out/dfthcsos-t8/submission.npz (our current best) with scripts in /tmp/claude-1000/s/315755228226/scratchpad/intel/ (sens.py, flip.py, flip2.py, brk.py; <1 GB RAM, CPU only).
Grades: PROVEN = follows from verifier code or exact algebra; MEASURED = a number observed on real data under a stated setup, conclusion limited to that setup; ASSUMED = an extrapolation, a model, or a premise nobody tested.

---------------------------------------------------------------------------
## 1. The verifier's exact acceptance criterion and cost formula

### 1.1 Submission contents
- zip with `invsqrt.*`, `dqi.*`, and folder `dfthcsos/` holding `angle_k_0 .. angle_k_{K-1}` (.kmb or .kmx, no gaps) plus `submission.npz`.
- `submission.npz` (plain numpy.savez, format 1.0, no pickle, total <= 2^26 bytes, each entry exactly one array): `U (R,B,76)`, `W (R,B,C)`, `H2_I (R,C)`, `H1_I ()`, `Hsym_lower (2926,)`, `tree_edges (75,2)`. Only the SHAPE of U is used (vectors are decoded from the circuits). `H1_I` and `Hsym_lower` are ignored: the verifier uses the baseline's fixed shift (S, beta_1) from `FeMoCo76o113e.fixed_shifts.npz`. An extra `angle_words` entry is ignored. `W` = w_b^{(rho c)} (R,B,C); `H2_I` = identity offset W^{(rho c)} (R,C) in the paper's notation (our model.py calls -h = w_B).
- `tree_edges`: 75 (parent, child) pairs, rooted at orbital 0, parent before child, child new.
- Circuit family: K = ceil(75/J) circuits. Register contract: `selection` with EXACTLY ceil(log2(76+R*B)) qubits; `word_0..word_{J-1}`, each exactly `brot` qubits (brot and J are READ from the circuits; this is how precision is stated); all other qubits are workspace (start and end |0>, no phase left). No Z_POW anywhere (all phases multiples of pi). Instruction whitelist: X CX CCX Z CZ CCZ NEG SWAP CSWAP R HMR BIT_INVERT BIT_STORE0/1 PUSH/POP_CONDITION INFO_TAG DEBUG_PRINT (Z_POW listed but rejected for dfthcsos). Each circuit <= 128 qubits TOTAL (selection + words + workspace). Only the ANGLE circuits are capped; state-prep qubits are not.
- Circuit k is the XOR oracle |a>|z> -> |a>|z XOR delta[k,a]>, delta[0]=batch[0], delta[k]=batch[k] XOR batch[k-1]; words beyond 75 are zero padding. Angle word w in [0, 2^brot) means theta/pi = w / 2^(brot-1) (so the 7-bit step is pi/64 over a full 2*pi range). Decoding: v = e_0, for each edge t: (v[p], v[c]) <- (cos th v[p] - sin th v[c], sin th v[p] + cos th v[c]).

### 1.2 What the simulator checks (circuits.py)
- Every address a < 76+R*B is written into `selection`, 64 shots per address (independent HMR/R outcomes), forward through circuits 0..K-1 then the SAME circuits again in reverse order (each ANGLE circuit is self-inverse, so the reverse pass literally re-applies circuit k; it does NOT apply an adjoint). Between circuits the simulator is reset and the word registers are rewritten with the true previous batch.
- Consequence (PROVEN from code): circuit k is only ever exercised on the basis states |a>|batch[k-1](a)> (forward) and |a>|batch[k](a)> (reverse), for addresses a < 1219 only. Addresses >= 1219 and all other z are unconstrained (don't care). The existing "kernel" trick (public bit5 xor bit6 etc.) is the only use of this made so far.
- After each circuit: selection unchanged, workspace clean, phase unflipped on every shot, all 64 shots of an address read the same words. Padding words zero. Reverse pass must clear the words.
- Toffoli count = mean over all shots of executed CCX/CCZ/CSWAP, forward + reverse together; a gate conditioned on a measured bit counts only on shots where the bit is set. (Public loaders give an exact integer 2*3220, so they contain no measurement-conditioned Toffolis.) HMR + conditioned CZ/Z costs 0.
- Reference: the verifier checks the FCIDUMP SHA-256 and always scores against it. FCIDUMP two-electron integrals and S are rounded to float32 on purpose.

### 1.3 Accuracy gates (strict)
- error_1 = ||H1_THC(submitted) - H1_THC||_F <= 0.020 (submitted one-body rows are matched one-to-one by |overlap| to eigenvectors of the exact h1', eigenvalues taken from h1').
- error_2 = || sum_{rho,c} X^{rho c} (x) X^{rho c} - h2 - (S(x)I + I(x)S)/2 ||_F <= 0.020, with X^{rho c} = sum_b w_b^{rho c} u_b u_b^T. (||T||_F is about 12.18, so the gate is 0.16% relative.)
- 0 < E_gap < 2*Lambda, Lambda > 49.0 strictly, E_gap > 3.914898 Ha strictly; no clamping. Any ANGLE circuit > 128 qubits rejected. Failure of any check on either leaderboard split fails the whole submission (so a Kaggle score already implies private-split validation; issue #5).
- No separate lambda_eff floor.

### 1.4 Score formulas (all PROVEN, code read)
cost = lambda_eff * T_total * Q_total.
- Lambda = ||h1'||_* (sum |eig|) + (1/4) sum_{rho,c} (sum_b |w_b| + |w_B|)^2; with our parametrization (w >= 0, w_B = -h <= 0, t = s + h = -W, s = sum_b w): Lambda = pos + neg + t2/4 where pos/neg = sum of positive / |negative| eigenvalues of h1', t2 = sum t^2.
- E_SOS = ecore - eta*beta_1 - (lambda_h1 - Tr h1') - (1/2) sum W^2; E_gap = E_upper - E_SOS = const + 2*neg + t2/2, const = E_upper - ecore + eta*beta_1 = -559.1325 (fixed by the verifier's shift).
- lambda_eff = sqrt(E_gap (2 Lambda - E_gap)) = sqrt(E_gap (2 pos - const)). A 100-digit Decimal cross-check must agree to 1e-6 relative.
- h1' = H1_THC - (eta/2) S + beta_1 I - sum W X (one-body vectors are only required to approximate its eigenvectors).
- T_total = 2 * L_pass (loader Toffolis per forward pass, counted by simulator) + outer_state_prep + inner_state_prep + 2*(N-1)*(2*brot-1) (Givens; N = 76).
- Q_total = outer_persistent + inner_persistent + J*brot + max(outer_temp, inner_temp, angles_temp), angles_temp = (circuit qubits) - selection - J*brot.
- Heuristic functions (SpinFreeData_V1, chi = 10, N = 76, b2 = ceil(log2 B) + chi + 1), see tools/dfthcsos/costs.py (validated against the official module on 400+ shapes):
  - outer: X_o = 76 + R*C, n = ceil(log2 X_o), b1 = n + 10; T_out = 8n + QR(X_o,b1) + b1 + QI(X_o) + b1 + 1; persistent = (b1+10) + (n+2); temp = ceil(log2(X_o/2^k)) + 2^k b1 + max(0, n-2).
  - inner: k is NOT free: start at the QROM optimum QR(R*C*B, b2).k, then decrease until ceil(log2(R*C*ceil(B/2^k))) + (2^k - 1)*b2 < brot*(N-1) (= 525 for brot 7). T_in = R*C*ceil((B+1)/2^k') + 2^k' b2 + [QR(RC, B+1) + (B+1) + N + b2] + 8*ceil(log2(B+1)), where k' is k lowered further until 2^k' <= B (this lowering is applied to Toffolis but NOT to the qubit formula). persistent = (b2 + 10 + ceil(log2 R) + 2) + (ceil(log2(B+1)) + 2); temp = max(0, ceil(log2(B+1)) - 2) + ceil(log2(R*C*ceil(B/2^k))) + (2^k - 1)*b2.

### 1.5 Current numbers, shape (R,B,C,brot,J) = (9,127,45,7,5)
| quantity | value |
|---|---|
| lambda_eff | 46.862528569 (cost 244,112,066.19 with margin 1e-6 on every gate) |
| Lambda | 282.4368 = pos 0.9131 + neg 12.9461 + t2/4 268.5775 (t2 = 1074.31) |
| E_gap | 3.914899004 = const -559.1325 + 2 neg 25.8923 + t2/2 537.1551 |
| error_1 / error_2 | 0.019998999990 / 0.019998999989 |
| loader per pass L_pass | 3,220 (15 circuits: 244, 239, 205, 200, 205, 239, 205, 239, 205, 199, 199, 238, 205, 199, 199) |
| T_total | 12,862 = 6,440 loader + 335 outer + 4,137 inner + 1,950 Givens |
| Q_total | 405 = 83 persistent state-prep (outer 40 + inner 43) + 35 word regs + 287 shared temp (= inner QROAM temp; outer temp 90; loader temp only 82) |
| ANGLE circuit | 128 qubits = 11 selection + 35 words + 82 workspace (cap exactly binding) |
| rows / selection | 76 + 1143 = 1,219 -> 11 qubits |

Inner QROAM detail: k = 4 (rule above), R*C*ceil(128/16) = 405*8 = 3,240 + 16*18 = 288; dag part 331 + 128 + 76 + 18 = 553; uniform 56. B = 127 sits exactly at the top of a ceil((B+1)/16) stair (B+1 = 128).

---------------------------------------------------------------------------
## 2. Shares and what a 1% move is worth

score S = (prod ratios)^(1/3), so 1% of chemistry cost = 0.333% of S = about +0.112 points at S = 33.63.
Leaderboard gaps expressed as chemistry-only cost cuts (other two tasks unchanged): 6th place 35.03 needs -11.5% cost; 3rd 35.59 needs -15.7%; 1st 36.40 needs -21.1% (equivalently -26.8% of the 3-task product).

| term | value | share of its total | 1% change = cost change |
|---|---:|---:|---:|
| lambda_eff | 46.8625 | - | 1.000% (but pinned within 0.163% of its floor, see P1) |
| loader Toffolis (both passes) | 6,440 | 50.07% of T | 0.5007% ; 1 Toffoli/pass = 0.01555% |
| inner state prep | 4,137 | 32.16% of T | 0.322% |
| Givens | 1,950 | 15.16% of T | 0.152% |
| outer state prep | 335 | 2.60% of T | 0.026% |
| inner temp qubits | 287 | 70.9% of Q | 0.709% ; 1 qubit = 0.247% |
| state-prep persistent | 83 | 20.5% of Q | 0.205% |
| word registers J*brot | 35 | 8.6% of Q | 0.086% ; one J step = 7 qubits = 1.73% |
| 1 Toffoli of T_total | - | - | 0.00777% |

Heuristic-only sensitivities (loader held at 3,220/pass; computed with costs.py): C -1: -0.63%; R -1 (8,127,45): -3.33% (and Q 404); B 127->111 (stair): -3.40% heuristic, more with fewer loader rows; B 127->126: -0.016%; B 128: +3.7%; brot 7->6: -3.54% heuristic (T 12,562, Q 400) and the loader would also lose 1/7 of its output bits (README estimate -7.2% total); brot 8: +58% (Q jumps to 697 because the rule then allows k=5); C +1: +0.61%; R +1: +3.68%.
Loader break-even per J (README #9): J=3: <= 3,450/pass, J=4: 3,333, J=5: 3,220, J=6: 3,111, J=7: 3,005, J=8: 2,903. "-3% cost" needs J=5 <= 3,027/pass.

---------------------------------------------------------------------------
## 3. Experiment ledger (every chemistry experiment)

| # | claim | evidence | grade | premise it rested on |
|---|---|---|---|---|
| #8 | Own pipeline reproduces public best at 244,112,066.19 (-0.0011% vs 244,114,635.98) | official verify PASS, 3 salts; Kaggle upload 2026-12-10 scored 33.63197 vs predicted 33.63185, both splits | PROVEN | Loaders, words, tree are the public ones; only W/H2_I refit. |
| #8 | Random-start refit cannot beat public weights | error_2 valley 0.0198-0.0208 vs 0.01969; best fully feasible run lambda_eff 48.59 | MEASURED | Public vectors were trained jointly with public weights; "vectors fixed" in this test. |
| gen. report exp.1 | margin 1e-6 -> 1e-8 gives 244,111,148.21 (-0.0004%) | official verify 2 salts PASS locally; NOT uploaded (risk judged larger than +0.00004 pts). Public ozertuu used ~4e-11 margin and scored on Kaggle (33.63200). | MEASURED (gain) / PROVEN (Kaggle accepts ~1e-10 margin) | x86 BLAS drift ~2e-16. |
| #9 | lambda_eff > 46.7862 for ANY submission | algebra: lambda_eff^2 = E_gap (2 pos - const), const = -559.1325 fixed by shift, pos >= 0, E_gap > floor; relaxations measured (error_2 +0.0005 -> -0.008%, E_gap -0.01 -> -0.13%) | PROVEN | S, beta_1 fixed by the verifier (confirmed in code). |
| #9 | No cheaper (R,B,C,brot) is feasible FROM THE PUBLIC DECOMPOSITION | error_2 valley with words fixed, weights refit (L-BFGS-B 3,000 steps; C=44 run to convergence 0.02087; word +-1 search 15 rounds 0.02062); C>=46 feasible but costs more | MEASURED (for "words fixed") | Nothing is claimed about retrained shapes; doc says so. |
| #9 | Loader Toffolis for new shapes: sqrt or linear scaling | scaling rules | ASSUMED | Public loaders ~ sqrt(rows*bits). Never checked on a real compile of a different shape. |
| #9 | J break-even table | arithmetic from validated cost model | PROVEN | Loader per pass is the only unknown. |
| #10 | CPU QAT: 4 cheaper shapes cannot reach error_2 <= 0.020 after rounding | best rounded: C=40 0.0284 (+-1 search), R=8 0.0499, B=111 0.0523, brot 6 0.0972; 11 methods tried; continuous un-rounded: 0.0142 (current shape), 0.0178 (C=40), 0.01998 (R=8), 0.02108 (B=111) | MEASURED (single thread, hours) | Rounding noise per vector u u^T about 0.04 (measured), gate is 0.16% of ||T||. Extrapolation "can't ever" was ASSUMED; the report itself says GPU QAT is untried. |
| #10 | Best Givens tree is the public one for rounding error | rounded u u^T error: public 0.041, balanced binary 0.050, chain/star 0.092 (7 bit); 6-bit 0.101 vs 0.096 binary | MEASURED | Metric = mean rounding error of one u u^T, not error_2 after re-optimization, not loader cost, not dead-word count. |
| #10 | Negative w allowed does not help | C=40 valley 0.0299 -> 0.0277 but Lambda +24 (lambda_eff +4%) | MEASURED | - |
| #44 | New shapes from DF eigen-start are worse by 1.3-2.4x at equal steps | 6,000 steps CPU: (12,95,34) 1.26x, (18,63,23) 1.64x ...; ordering equals parameter count | MEASURED; "extrapolated valley >= 0.018..0.034" ASSUMED | Even the control from DF start only reaches 0.0376 (good 0.0142 needs public start), flagged by the issue as not a proof. |
| #45 | 7-bit quantization of the current shape to error_2 0.01938-0.01944 (public 0.01969), lambda_eff 46.85916, official PASS | freeze (sensitivity order, 5% first stage, 9 stages) + lattice coordinate descent + one-body word refit; 15 recorded attempts | PROVEN (PASS) | Needs start near a lattice solution (alt45: penalty +0.0017; deep optimum j45: +0.0067). |
| #45 | The quantized words cost 25% more loader (4,502 vs 3,609 with our compiler); not submittable | compile + official verify, cost 292,752,867 | PROVEN | Coordinate descent +-1/+-2 destroyed the public kernel (bit5 xor bit6) and bit0 relations. |
| #45 | Cheaper shapes after the same method: C=44 0.02058, C=42 0.0233, C=40 0.0254-0.0264 | each shape 1-2 starts | MEASURED | One method, CPU. |
| gen. report | regauge restores the kernel exactly and free: 4,391 -> 3,965 (ThemBones compiler), 4,502 -> 4,012 (ours) | 950 flips, max vector deviation 7.2e-16, official PASS for ours | PROVEN | - |
| gen. report | brot 6 infeasible on current decomposition | freeze 5% of most sensitive angles: error_2 0.0594 vs 0.0175 at brot 7; all frozen 0.0609; direct rounding 0.366 | MEASURED (10 min CPU); "never feasible" ASSUMED | A GPU run that trains on the 6-bit lattice from the start was never done. |
| #59 | GPU continuous training: no cheaper shape gets close; current shape from public start converges to 0.01319 | scipy L-BFGS-B, GPU fp32 function+gradient, 20k-100k steps; (12,95,34) peeled 0.0233, (12,79,45) 1,024 addresses 0.0266, (18,63,23) 0.0358-0.0491, (15,63,30) 0.0614, (20,47,26) 0.0742; DF-start of the current shape 0.0307 | MEASURED | The "gate 0.013-0.014" comes from one data point (public: 0.0132 continuous -> 0.0197 rounded, +0.006). #45 saw penalty +0.0017 from alt45, so the true gate may be as loose as ~0.018 for a lattice-near start. Runs stopped at "-0.001 per 20k steps", not converged. All shapes tested have FEWER parameters than the current one. |
| #11 | Own loader compiler: 3,609/pass (gap +389 = +10.8% of loader, +5.3% of cost vs 3,220), official PASS 3 salts, cost 258,877,980; works for other tables (4,467 random dead words, 3,742 dead word bit0+bit5xor6 kept, 3,658 one live word changed) | compile + verify | PROVEN | - |
| #11 | J = 3 compiles to 4,919/pass (+14% cost) | compile + verify | MEASURED | Our compiler pays ~80 cache AND per circuit. |
| #2 | J = 6, 7 impossible | own compiler runs out of ancilla (J=6: 128-11-42 = 75 workspace; our cache needs ~80; public uses exactly 82 at J=5) | MEASURED for our compiler; general impossibility ASSUMED | Compiler architecture (cache + products). |
| #11 r2 | Dead words as pure don't-care give 0 gain | optimistic bound on 3 loaders: 723 vs 724 | MEASURED | Dead words are only ~1-2.5% of words (NEW: 2,315 = 2.53% have zero sensitivity; 3,665 words (4.0%) equal 0). |
| #11 r3 | Public group-start loader structure (bank 8 bits x low 3 bits, two-phase sliding cache) cannot be built by our decomposition | free-parameter counting: n*36 >= d*(210-n), d=66 -> n >= 136 per phase, 2*136 > 210; actual public is THREE phases | PROVEN for the two-phase scheme tried; "needs global search" ASSUMED | Our per-bank linear solve has no structure. |
| #11 r3 | Public non-group loaders: 24 stored products double as bank cache; products have tensor rank 3 with junk confined to 3 fixed low columns per loader | gate-level trace of public circuits | MEASURED (trace); our reconstruction attempt hit a circular global quadratic system | Linear+greedy solver. |
| #2 row order | Public row order is a strict local optimum, no better order exists nearby | 450 random in-block swaps: rank sum always +8..+11; annealing 180k steps from public order accepted zero moves; from random order no dependency regrows; shuffle keeping i mod 16: 4,044-4,055 | MEASURED | Objective = proxy (GF(2) rank of delta bits), proxy-vs-compiler correlation near exact (6.3 products per rank). Cliff: moving 2% of rows (24) kills all 70 position-bound relations. |
| #46 | A leaderboard cluster at 33.75 (-1.1..-1.2% on one task) uses a non-public trick | cluster is real across 4 snapshots | MEASURED (cluster) / ASSUMED (cause) | Chemistry candidate would be -145 T (loader 3,220 -> ~3,148). |
| gen. report | ThemBones generic compiler: public table 3,615 (effort 4), our new tables 4,391 (F4) / 3,965 after regauge; their C4 engine on their own table 3,468 | ran their code | MEASURED | - |
| gen. report | Any new word table pays a loader tax >= 6.1% (generic 3,615 vs 3,220) | arithmetic from above | PROVEN given 3,615 | Assumes no better compiler. |

Dead ends in one line: shapes (C, B, R, brot cuts from public start), CPU/GPU continuous training of fewer-parameter shapes, 11 rounding methods, tree swaps for rounding error, J >= 6, row reorder, top-level hash/margin games.

---------------------------------------------------------------------------
## 4. Premises nobody has questioned (and what I could check today)

P1. lambda_eff / E_gap / Lambda can be changed via the symmetry shift or a different one-body/SOS term. PROVEN no: S and beta_1 are fixed from the baseline file (SHA-256 checked), submitted H1_I / Hsym_lower ignored, E_upper and ecore are constants. At the floor E_gap = 3.914899 the identity (2*neg + t2/2 = 563.05) is forced; Lambda_min = 281.5 + pos; lambda_eff floor 46.786 (pos = 0). Present slack: pos = 0.9131 -> -0.163% cost (0.018 points) if pos were zero. Not a lever worth a day; not a place for a 5% win. NEW (measured): pos/neg/t2 decomposition above. What is open: only whether positive eigenvalue mass of h1' can be lowered by changing which vectors carry weight (tiny).

P2. Q = 405 is "locked". PROVEN locked by the rule k2 = largest k with temp(k) < brot*75 (verifier code): temp(k=4) = 282 <525 but temp(k=5) = 569 > 525. The only ways to move the 287: B <= 64 (b2 17 instead of 18: -15 qubits, and ceil((B+1)/16) = 4 or 5), B <= 32, smaller R*C (ceil(log2(RC*ceil(B/16))): 3,240 -> 12 bits, <= 2,048 -> 11 bits), R = 8 or 16 (ceil(log2 R)), J (7 qubits each), brot. The loader's workspace never touches Q (angles_temp 82 << 287); the 128-qubit cap, not the cost model, limits the loader. (So the "slack" is 205 qubits of free workspace the loader cannot use, because the cap is on the ANGLE circuit total.)

P3. Shapes: every shape tried has FEWER parameters (R*B*(C+75)) than the current 137,160. NEW (computed today with costs.py): iso-parameter shapes with the same inner Toffoli but lower Q or fewer RC exist and were NEVER trained, because the earlier ordering "error_2 follows parameter count" was only established for fewer-parameter shapes:
- (18,63,45): params 0.992x, T 12,909 (sqrt loader model), Q 390 (b2 17, k stays 4) -> T*Q -3.4% with no loss of parameters; rows 1,210 (selection 11).
- (10,127,33): params 1.000x, inner 3,499 vs 4,137 (RC 330 vs 405), rows 1,346 (+10% loader): T*Q -2.6% (sqrt loader) / +0.1% (linear loader), i.e. not a clear win at B=127. R-heavy, C-small shapes at B=63 (e.g. (25,63,12)) show -13.5% / -4.4%, but the loader scaling and the feasibility are both ASSUMED.
- Shapes at stair tops (B = 127, 111, 95, 79, 63) with R*C smaller and R larger: list in section 6. Cost of a parameter: R+1 block 0.58% cost per 1% parameters, C+1 0.76%, B 127->111 -0.51% per -1% parameters, so C-heavy shapes are the expensive way to buy parameters and R-heavy the cheapest; the tested direction (fewer R, fewer B, fewer C) removed the cheapest-to-buy capacity first.
Caveat: any new shape needs a new word table and thus our own loader (+6.1% tax at 3,615/pass), so only shapes that save > 6% net are interesting unless the loader tax is cut.

P4. "Gate for continuous error_2 is 0.013-0.014". Based on one point (public 0.0132 -> 0.0197). #45: alt45 (continuous 0.01795) -> 0.01938-0.01944 (+0.0015). The penalty depends on lattice proximity of the start, not just the shape. A lattice-aware (QAT from scratch / from a peeled lattice start) GPU run was never done; #59 trained CONTINUOUS only.

P5. brot = 6 (and the MSB). Rounding to 6 bits was tested only as (a) round the 7-bit table, (b) 10-minute CPU freeze. Not a lattice-native search. Note a known free redundancy: adding pi to an angle and negating upstream edges leaves the vector unchanged (gauge); the public table uses it to make bit6 xor bit5 a pure low-address function (5 free outputs per loader). So the effective precision is 6 bits + gauge, but brot is scored as 7 (Q: 7 per word register, Givens 13 Toffoli per rotation vs 11 at brot 6). The verifier fixes theta/pi = w/2^(brot-1), so a 6-bit word has step pi/32, not pi/64.

P6. The Givens tree. Free per paper and verifier (only parent-before-child shape checked); cost model independent of it. Tested only for mean rounding error of u u^T (4 alternative simple trees). NEW (measured on our best): the public tree is shallow and wide: max depth 6, root has 7 children, 16 vertices have 1 child, max fan-out 7. Vector localisation: two-body vectors have participation ratio 3.07 on average (they live on about 3 of 76 orbitals). Sensitivity of the decoded vector to a +-1 word step (norm of change): quantiles 1%: 0, 5%: 1.3e-4, 25%: 6.3e-4, 50%: 1.7e-3, 75%: 6.4e-3, 90%: 2.6e-2, max 4.9e-2 (a full step is 0.049 rad); 2.5% of words have exactly 0 sensitivity (dead), 35.5% < 1e-3, 80.3% < 1e-2. By batch the fraction below 1e-3: k=0 0%, k=1 10%, k=2 44%, k=3 38%, ..., k=8,9,12,13: 53-57%. So the "free bit" pool is about 14x the dead-word pool, concentrated in batches 2-14, which is exactly where the public table carries its bit0 relations (batches 2-14) and none in batch 0/1.
  Not tested: choosing the tree (shape, edge order within the topological freedom) to maximise low-sensitivity words, change batch pairings (words t and t-5 are the XOR pair, so edge order changes which words relate), or to localise vectors so that more angles die. Any tree change invalidates the public loader (words are tied to it).
  NEW calibration of how free the free bits are (current table, w fixed, no refit, random sign +-1 on two-body words in a sensitivity band): per flipped word, change of error_2^2: band <1e-4 (1,377 words) 8e-10; 1e-4..3e-4 (7,363) 5e-9; 3e-4..1e-3 (21,120) 3.6e-8; 1e-3..3e-3 (24,552) 2.4e-7. Flipping all 32k words below 1e-3 at random: error_2 0.0200 -> 0.0350. Our submitted solution has error_2^2 headroom 4e-8 (margin 1e-6); the public error 0.01969 would leave 1.2e-5, #45's 0.01938 leaves 2.5e-5. A relation across 1,219 addresses needs about 550 flips; at the cheap bands that is 4.5e-7 to 3e-6 of error_2^2 per relation. Order-of-magnitude only; w refit and optimisation of which flips would change it.

P7. The error headroom is currently spent on lambda_eff (worth only -0.008% cost per 0.0005 of error_2) instead of on loader structure. One GF(2) rank unit in one loader is worth about 6.4 Toffoli per pass = 12.8 T = 0.10% of cost; the 70 public position-bound relations are worth about 440 products (about +510 Toffoli per pass at tries=1, i.e. about 7.9% of cost). So an error_2^2 unit is worth far more as loader rank than as lambda_eff. ASSUMED: that more relations than the public 70 exist within the error budget. Never exploited jointly: the refit minimises lambda_eff at the boundary; no run tried "maximise GF(2) relations subject to error gates".

P8. The public number table is frozen. The generators report recommended Experiment 2 (structure-aware quantization: frozen words chosen by parity of the previous batch, in-group vector reordering, RM(1,4) coset code as ThemBones; "RelRank") and Experiment 3 (stronger loader synthesis). Neither was executed; progress.md redirected to GPU training first, and that failed for shapes. Joint optimisation of (table values, which GF(2) relations the table satisfies) at the CURRENT shape has not been tried. Constraint: our own compiler needs ~61 additional rank relations just to reach par (389 Toffoli gap / 6.4), so the target would be 100+ more relations than the public table, or a better compiler.

P9. The loader only needs to be correct on 2 z-values per address and addresses < 1219 (PROVEN from circuits.py). Used: 5 kernel bits per loader (public); ThemBones uses more relations. Not used: the 829 unused addresses beyond 1,219 (partly implicit: 77 banks x 16 low = 1,232 covers 1,219; R*B = 1,140 would give exactly 76 banks, a -1.3% row reduction; (12,95) = 1,140 is such a shape), nonlinear functions of the register contents, and measurement-conditioned Toffolis (count 1/2). None tested.

P10. J. J=5 is exactly where public loaders exhaust the 128-qubit cap. J=4: 89 workspace, J=3: 96. Our compiler loses more than it saves (J=3 +14%). The public loader family at J=4 or J=6 has never been constructed by anyone we know of; the J=5 choice by the community is itself a premise. Per-circuit loader floor for a generic table (~sqrt(L * bits) = sqrt(1219*35) = 206) times 15 circuits is 3,090: the public is already at that bound; the only way below is structure in the table (relations) or changing bits/rows.

P11. Different factorization family. The verifier fixes the family (R,B,C) with Outer/Inner as black-box cost formulas; there is no other family to switch to. What is free: R, B, C, brot, J, the tree, the words, the weights. The "number table" is fully ours; the only coupling to a hand-found loader is the public structure.

P12. Joint re-optimisation of the public number table WITH a loader-structure constraint (the item you asked about). Status: not done (see P7, P8). The only partial results: ThemBones/leotang09 did it for their own tables (tables worse than public in lambda_eff/shape: (9,127,46) lambda 46.9336; loader 3,468-3,550; cost 258.5M), proving the pipeline exists but at a cost of +5.9%. Our own fine-tune tool (quantize.py cd) has no constraint hook.

---------------------------------------------------------------------------
## 5. Loader gap: ours 3,609 vs public 3,220

Per-circuit (Toffolis per pass):
| circuit type | public | ours | ThemBones generic on public table (effort 4) |
|---|---|---|---|
| k=0 | 244 | 80 cache + 195 products = 275 | 269 |
| group starts (k = 1,5,7,11) | 239 (238 for k=11) | 75 + 195 = 270 | 264 |
| other (10 circuits) | 199-205 | 75 + 151..156 = 226-231 | 226-231 |
| total | 3,220 | 3,609 (+389) | 3,615 |
Rough decomposition of the 389: group-start/k=0 about 31 x 5 = 155; non-group about 26 x 10 = 235.

What is known about why:
1. Table structure (MEASURED): 525 delta bits (15 circuits x 35); 140 exact GF(2) dependencies in the public table: 70 kernel (bit5 xor bit6 = fixed low product; survive any row order, gauge-made) and 70 position-bound (bit0(word j+5) xor bit0(word j) = c(bank) + h(low), in batches 2,3,4,6,8,9,10,12,13,14 within groups {1-4}, {5,6}, {7-10}, {11-14}). Rank per loader: 23-24 for non-group starts, 30 for group starts (35 outputs); randomised order: all 30. Rank sum 385 (public) vs 455 (shuffled): 70 more ranks = +440 products = +510 Toffoli at tries=1 (3,636 vs 4,129-4,153). Each rank unit = ~6.3-6.5 products. The generic ThemBones compiler also gets only ~3,615, so no off-the-shelf compiler captures the remaining 11%.
2. Circuit structure of the public loaders (MEASURED by gate trace): non-group: 82 ancillas = 6 low ANDs + 44 pure-bank + 24 stored products that double as bank cache (each adds a new bank direction up to 76/77) + 8 (product x low indicator), then 117-123 written products whose factors have tensor rank 3 with the "junk" confined to 3 loader-specific low columns (loader 3: 6,10,14; 2: 6,7,15; 6: 3,6,12; 9: 3,6,13). Pure cache count 50 vs ours 75 (mine 69 bank + 11 low - kernel 5); products about equal (155 vs 150-155). Group-start: 239 = 144 cache + 95 products, bank 8 bits x low 3 bits, 82 ancillas hold 72 permanent + up to 71 temporary bank ANDs, then three product phases: 26 products on the initial 91-dim span, about 31 products each preceded by (HMR one direction, AND a new one), last 38 products with no swap. Counting lower bounds: general model about 202 (non-group), tensor model about 220 (ours, achieving 225-230).
3. Search (REPORTED, not available): goodpjw2008 "dead word block synthesis": 2,400 dead words used as free bits to plant low-rank elements and zero a block-2 column, one loader searched ~3 h on GPU (three-list search); Aaron Flouro re-implemented it; maoxin123 v3-5: u1-only rank-constrained GF(2) nullspace cascade (P=95) saved 1 each on group starts and k=2 "control-bracketing"; word descent that keeps each address's zero pattern and loader bit relations. Code for these searches is not public; only the final circuits. The public table's words were edited (743 + 1,741 words in maoxin v3-5) to fit the loader search, i.e. table and loaders were co-designed per loader.
4. What we tried to close it: bigger blocks, absorbing earlier products (3,651 -> 3,609), low-3-bit big block (group start would save ~26 but cache does not fit 82 ancillas), two-phase sliding span (infeasible by counting), stored products as cache (circular quadratic system). All stopped at gates.
5. Not tried: starting from the PUBLIC circuit as an initial point and doing local search on the table words while keeping the loader (the README's own suggested next step), replacing our per-bank linear solve by a global/GPU search over the factor decomposition, using ThemBones' C4 engine (placed-kill + TieKill + 68-AND cache, 20 cores, ~3 h) on the public table (their public use is on their own 63-relation table, 3,468).

---------------------------------------------------------------------------
## 6. Extra data for idea generators

### 6.1 Iso-parameter shapes (heuristic T,Q exact from costs.py; loader rows model ASSUMED sqrt/linear in rows; "TQ" = change vs current T*Q)
(R,B,C): params, T, Q, TQ (sqrt / linear loader)
- (18,63,45): 0.992x, 12,909, 390, -3.4% / -3.5%
- (18,63,40): 0.951x, 12,512, 390, -6.3% / -6.5%
- (17,63,42): 0.914x, 12,317, 390, -7.8% / -9.2%
- (16,63,45): 0.882x, 12,169, 389, -9.1% / -11.7%
- (14,79,45): 0.968x, 12,759, 407, -0.3% / -1.1%
- (11,95,45): 0.914x, 12,347, 407, -3.5% / -5.5%
- (10,111,45): 0.971x, 12,700, 407, -0.8% / -1.4%
- (12,95,34): 0.906x, 11,999, 405, -6.7% / -6.8%
- (25,63,12): ~1.0x, -13.5% / -4.4% (extreme R-heavy regime, error behaviour unknown)
None of these (except (12,95,34), (18,63,23)) has been trained even continuously; feasibility is the open question, and each new table pays the +6.1% own-loader tax.

### 6.2 Numbers worth carrying
- Public chain: 3,357 -> 3,304 -> 3,225 -> 3,224 -> 3,220 (maoxin123 v5); cost-only refit 244,111,283.61 (goodpjw2008 v12 / ozertuu 33.63200, lambda 46.8623783); ours at margin 1e-8 244,111,148.21.
- Other public chemistry: ThemBones 258.5M (13,600 T, Q 405, lambda 46.9336), Syed 295.0M, leotang09 about 321M.
- Cost of one Toffoli per pass: 0.01555%; of one qubit: 0.247%.
- GPU speed on GB10 (torch, current shape): fp32 4.9 ms per error_2 + grad evaluation (30x our CPU); 20k steps of scipy L-BFGS-B per ~20-30 min.
- All GB10 rules still apply: chemistry GPU runs used < 3 GB; nothing in this digest needs more than 4 GiB.

### 6.3 Unverified statements in the repo docs that I could not confirm
- progress.md "化學: 拆解形狀已經最好" is a statement about shapes reachable by the tried methods, not a proof; #44 and #59 both say so.
- The "dead words 1%" figure in the loader README vs 2,315 words (2.5%) measured here and the "2,400" quoted from goodpjw2008: consistent with 2.5%; the 1% figure is probably per-bank not global.
- README says "公開 word 的 bit5 xor bit6 ... k >= 1 的 loader 各有 5 個" (5 kernel bits for k>=1) while the generator report says group starts carry 5 as well (carrier 5/30 for group starts, 0/30 for k=0): consistent.
