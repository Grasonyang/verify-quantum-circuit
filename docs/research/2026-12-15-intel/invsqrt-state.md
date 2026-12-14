# invsqrt state digest (read-only brainstorm stage, 2026-12-15)

Sources read: docs/progress.md, docs/research/2026-12-11-invsqrt-{generators,maoxin-reverse,narrow-generator}.md,
results/research-2026-12-10/{invsqrt-external-research,invsqrt-council-fable,notebook-survey}, tools/invsqrt_*.py docstrings,
gh issues #4 #15 #16 #17 #27 #28 #31 #32 #36 #38 #39 #48 #55 #57 #58 #63 (all comments), the official verifier source
(/home/grason/data/google-vqcc/data/verifiers/invsqrt/verify_submission_invsqrt.py), the paper text (Sec. II, III.A),
out/profile/invsqrt-19ac00a3.csv, and 5 public Kaggle notebooks pulled as text into scratchpad/dl/ (never executed).
Nothing inside the repo was modified (git status clean; helper runs used python -B and wrote only under the scratchpad).

Language note: "C" = Toffoli + T/4 per shot (Toffoli-equivalents). cost = Q x C. All counts are per-shot averages.

--------------------------------------------------------------------------------------------------
## 0. Headline numbers

* Reference (sample submission): Q=260, 7,735 Toffoli, cost 2,076,774.23. Ours/public best 19ac00a3: Q=36, C=1670.216, cost 60,127.786 -> invsqrt ratio 34.539.
* 19ac00a3 composition: Toffoli 1433.2505 (85.8%), 33 rotations x 28.587 T = 943.4 T = 235.85 Toffoli-eq (14.1%), other T 4.5 T = 1.1.
* Sensitivity: 1 Toffoli-eq/shot = 0.0598% of cost = +0.0067 total score. 1 qubit (36->35) = 2.78% = +0.317 total score = 46.4 Toffoli-eq budget (47.7 exact break-even C<=1717.9).
  invsqrt cost -1% = +0.11 total score. Leaderboard 12-15: 1st 36.40 needs total cost -21% (geometric); 6th 35.03 needs about -11.5% on invsqrt alone, i.e. ~53.2k.
* PUBLIC FRONTIER HAS MOVED since our 12-10 upload. Our repo docs still say 60,127.77. Public notebooks 12-12..12-14 (lightningv08 "9 masks + phase reuse" 60,125.53 measured
  by its author, then varianceofx "eight controls", kalidenaiarys "seven controls V1/V2", kozykappa credit line quotes "9-mask phase reuse 60,112.00") only touch the final inverse k-shift /
  cleanup stage (saves about 1/16 to ~1 Toffoli at a time; the nine-mask notebook proves a rank lower bound of 5 new products for that network). Public plateau is therefore ~33.6355 vs our 33.63197.
  These are 0.03% moves; they confirm the structure is saturated, and that every team at the plateau shares the same 36q family-C body. (60,112.00 is quoted from notebook text, not re-verified locally.)

--------------------------------------------------------------------------------------------------
## 1. Verifier acceptance criterion (verify_submission_invsqrt.py, exact)

Inputs / domain
* Register schema: exactly one register `x`, 22 distinct qubits (width = 2*n_p+2, n_p=10), little endian. Everything else is scratch. Any qubit indices allowed; Q = circuit.num_qubits.
* Shots: shot i has x = (i mod max_x)+1, max_x = 3*(2^10-2)^2 = 3,133,452. Every x in [1, 3,133,452] is run exactly 64 times (200,540,928 shots, ~100 s on 8 cores, 0.5 GB). Values 3,133,453..4,194,303 (25.3% of the register space) are NEVER tested = free don't-care. Also (b21,b20)=(1,1) never occurs (3*2^20 > max_x).
* Test is exhaustive over x (no random sampling of x). Randomness only enters through HMR/R outcomes, seeded by SHA-256(kmb bytes) (+ salt on the leaderboard). Any single failing shot = FAIL (k=0 failures required for invsqrt, unlike dqi).

Per-shot checks
1. x register restored exactly.
2. Every scratch qubit back to |0> (an R/HMR on a |1> qubit gives a random sign flip, which then fails the phase check with prob 1/2).
3. Tracked phase theta (turns, 64-bit fixed point, mod 1) must satisfy |theta - target(x)| <= tol(x), where r = floor(2^65/sqrt(x)) (exact via isqrt), target = round(r/2) in units of 2^-64 turn,
   tol = floor(r / 2^25) = 2^-24/sqrt(x) turns (relative 2^-24), capped at 1/2 turn. Phase = e^{2 pi i / sqrt(x)}: x=1 -> 0 turns, x=3,133,452 -> 5.65e-4 turn, tol(max_x)=3.37e-11 turn (= 2^-34.8).
   Rotation angles are simulated EXACTLY (128-bit phase accumulator, Z_POW exponent rounded to 2^-127 half-turn); synthesis error is not simulated, only charged.

Cost accounting (counted by km.Simulator over the executed instruction stream, averaged over all 200.5M shots)
* Toffoli-like = CCX, CCZ, CSWAP, each 1.0, counted only if actually executed (inside `if b` / PUSH_CONDITION blocks they count only on shots where the classical condition is true).
  Everything else (X, CX, CZ, Z, S, SWAP, NEG, classical bit ops, HMR, R) is free.
* T: num_t_like (T/T-dagger, exponent multiple of 1/4 half-turn) costs 1 T each; Clifford exponents (multiple of 1/2) free.
* Rotation: any other Z_POW (hierarchy level >=4), including exactly representable ones such as 1/8 half-turn. n_rot = mean executed count per shot. Each costs 0.56*log2(1/eps)+5.3 T where
  eps = pi * min_margin / 2^64 / n_rot and min_margin = min over ALL shots of (tol(x) - |error(x)|) in 2^-64 units. So rotations are charged a flat price independent of angle; the price depends only on n_rot and the global worst-case margin.
  19ac00a3: min_margin 3.1877e-12 turn (9.5% of tol(max_x)), eps 3.0347e-13, 28.587 T/rotation = 7.147 Toffoli-eq. Halving margin = +0.56*33/4 = 4.62 Toffoli-eq.
* Z_POW has ONE target qubit; "controls" can only be classical bits. HMR outcomes are uniform random and independent of x (X-basis measurement of a basis state; there is no Z-basis measurement, no H gate, no way to create a superposition). => the executed instruction count (and thus cost) cannot depend on x; the circuit is "static in x". Expected-cost savings come only from outcome-conditioned blocks (measurement-based uncomputation: 1762 static CCX vs 1433.25 executed).
* C = Toffoli + T_total/4; score = Q*C. reaction_depth, num_ops, runtime are NOT scored. Cost is the per-shot mean, not the worst case.
* Salt: leaderboard uses salt+hash seed; public/private difference only changes the HMR outcome stream (Toffoli mean differs ~1e-7). Seed grinding by no-op edits only resamples shots, not circuit quality.

--------------------------------------------------------------------------------------------------
## 2. Cost breakdown of 19ac00a3 (36 qubits; Toffoli/shot from out/profile/invsqrt-19ac00a3.csv, 1432.93 total, cut points verified on all x in #31/#38)

"rank" = GF(2) affine rank of qubit values over 512 sampled shots (lower bound on the true information content; 36 = every wire carries independent info). "full" = number of the 35,426 instructions at rank 36.

| instr range | stage | Toffoli | peak rank | full-36 instr |
|---|---|---:|---:|---:|
| 0-875 | normalize x -> m = x*4^k in [2^20,2^22), k (4 bits, XOR-coded) | 46.00 | 36 (setup) | 59 |
| 876-2066 | in-place digit sqrt s=isqrt(m) 11 bit + signed remainder c1 | 65.00 | 36 | 6 |
| 2067-3893 | DIV1: continue sqrt digits to 2^-14, e = sqrt(m)-4D, 15 rounds (D = top 9 bits of s) | 129.00 | 35 | 0 |
| 3894-5630 | DIV2: u = e/(4D), 17 rounds (12 x 8 + truncated tail) | 122.00 | 34 | 0 |
| 5631-6420 | u^2 window (10 bit) | 53.00 | 36 | 64 |
| 6421-9195 | main division N/D, 26 rounds, divisor D = s[3..9] (9-bit add/sub = 8 Toffoli) | 202.00 | 36 | 860 |
| 9196-10576 | shift y by k (CSWAP network) | 28.50 | 36 | 223 |
| 10577-11619 | PHASE: 33 rotations m=4..36 + k mux | 63.98 (+235.85 rot) | 36 | 387 |
| 11620-24539 | core uncompute (74.2 + 13-round MBU loop 133.0 + 84.7) | 291.88 | 36 | 4,416 |
| 24540-33135 | DIV1/DIV2 uncompute (incl. `if b2124` 44.5, b141-round recompute ~29) | 327.05 | 36 | 776 |
| 33136-34688 | sqrt uncompute (exact mirror) | 65.00 | 36 | 16 |
| 34689-35425 | unnormalize | 39.52 | 33 | 0 |

* Forward compute (0-10576) = 645.5, uncompute (11620-35425) = 723.45: asymmetry +78 (5.4% of Toffoli). Of it: ~29 is the two remainder MSBs thrown away by HMR forward and recomputed backward (b141 round, #36), 44.5 is the `if b2124` block (5 plain reverse rounds + 7 deferred-phase T), rest ~5.
* 6,807 of 35,426 instructions are rank 36 (419 segments, every one starts with a CCX = a fresh AND wire on top of 35 data wires). Average entries into rank-36 segments per shot: 311.9 (5631-10576: 146.5; 10577-11619: 18.0; 11620-13492: 19.0; 13493-21114: 61.5; 21115-24539: 14.9; 24540-32806: 49.0).
  Forward DIV1/DIV2 have 1-2 spare wires; the reverse DIV is full.
* Data at the core: 33 data wires + ~3 carry/AND window = 36. At 13493: s[3..9] 7 + k 3 (k[3] folded elsewhere) + y bits 13 + remainder 10 = 33 data (#16). 22 of the 36 wires are the x register used in place (sqrt works inside x); scratch = 14.
* Rotation block: 33 Z_POW, weights m = 4..36 (one each), every shot executes each exactly once, all inside 10577-11619.

Per-class structure of the rotation qubits (NEW, measured today on all 3,133,452 x; script /tmp/claude-1000/s/315755228226/scratchpad/intel/rot_class_table.py, data in scratchpad/work/bits.npz from tools/invsqrt_angle_fit.py collect)
* Class k = number of leading zero base-4 pairs. Sizes k=0..10: 2,084,877 / 786,432 / 196,608 / 49,152 / 12,288 / 3,072 / 768 / 192 / 48 / 12 / 3 (66.5% / 25.1% / 6.3% / 1.6% / ...).
* For class k the phase value is a sentinel-framed integer: rotation qubits at weights m < 11-k hold constant 1 (sign extension of "base - V"), a sentinel 0 at m = 11-k, then 25 data bits at m = 12-k ... 36-k.
  Measured P(bit=1) per class for the 7 top rotations m=4..10: they are 1.00 for every class with 11-m >= k+1 ... i.e. for class 0 all seven are the constant 1; m=10 is constant 1 only for k=0 and carries the sentinel/data for k>=1 (33.5% of x), m=9 for k>=2 (8.4%), m=8 k>=3 (2.1%), m=7 k>=4 (0.52%), m=6 k>=5 (0.13%), m=5 k>=6 (0.033%), m=4 k>=7 (0.008%, x<=255).
* So 7 of the 33 rotations (50.0 Toffoli-eq = 3.0% of C, 2.9% of cost) are executed on every shot but their qubits carry a pure function of k (thermometer code) for >=91.6% of inputs (and for 99.99% for m=4). The union-of-windows structure (25 data bits shifted by up to 10 positions) is what forces 33 rotation sites instead of 25-26.
  Nobody in #16/#17/#48 looked at this; #48 only studied the m=33..36 low end.
* Exact-subset-sum argument (mine, not in repo): replacing the 7 thermometer rotations by n rotations on arbitrary boolean features of k needs the 10 values (2^k-1)/1024 to be subset sums of n generators; positive generators need n>=7 (geometric spacing), balanced-ternary style signed generators also need ~7. Information floor is 4 features (11 distinct values). So a pure re-encoding of the existing thermometer is probably worth 0-1 rotation; the pot (<=3%) only opens if the k dynamic range itself (10 shifts) is reduced or the rare classes are served outside the rotation block.

--------------------------------------------------------------------------------------------------
## 3. Experiment ledger with solidity grades

Grades: PROVEN = exhaustive over all x (or algebraic/LP optimum, or follows from instruction-set semantics) within the stated premise. MEASURED = one concrete implementation/estimator tried, negative is about that tool/design. ASSUMED = estimate or extrapolation, nothing built.
"Premise" = what the negative result silently rests on (most are in section 4).

| # | claim | evidence | grade | premise |
|---|---|---|---|---|
| #15 | baseline reproduced; Q=36 (not 37); stage table; 36q full segments 419/6807 | official verify PASS 60127.786; sampled 512-shot rank profile | MEASURED (facts) | rank = linear GF(2) independence only; nonlinear dependencies (a wire = AND of others) are counted as independent. This is exactly what squeeze/recompute can attack |
| #16a | 36->35 by segment-wise repair impossible: 311.9 full-segment entries/shot vs 47.7 budget => <0.15 Toffoli per entry | arithmetic on sampled profile | ASSUMED for the "each relief costs >=1 Toffoli" step; the entry counts are MEASURED | relief of a peak = recompute one AND (>=1 Toffoli); no zero-cost relief (CX-reconstructible) exists |
| #16b | 36->35 by squeeze (measure-and-recompute) on 19ac00a3 | ThemBones pp_squeeze full mode, 40 min: +238 Toffoli yet 2,757/4,225 peak instrs uncovered; affine-only: 22 candidates | MEASURED (one greedy tool) | recompute only via CX/1-AND/<=6-support smallfn; tool's phase tracking is XOR-only so it cannot certify 19ac00a3 |
| #16c | LP re-fit of the 33 angles gains nothing; removing rotation m=36 / m=35 infeasible (89 / 5,395 failing x; LP optimum -2.1e-12 turn) | exact LP, all x, 34 x at the LP vertex | PROVEN | features = the 33 bit-signals of this arithmetic; binary 2^-36 grid |
| #16d | no redundant Toffoli (constant 0/1 or XOR-equal products) | scan 4096/8192 x; sampled constants are a superset of true constants | PROVEN (exact redundancy only) | only exact redundancy; approximate deletions (a Toffoli whose product is nonzero on a tiny x-set) were NOT searched, but error is saturated in every class (see #48 table: 0.94-0.999 of tol) |
| #16e | stash k in the low bits of m freed by the shift | qubit_roles: sqrt is in place and eats m's low bits before the core | PROVEN for this arch (role analysis) | same pipeline order |
| #17a | removing 1-3 lowest rotations infeasible (margin -2.1e-12, -1.6e-11, -4.4e-11 turn) | LP over all x | PROVEN | binary-weighted features, same arithmetic error |
| #17b | conditional rotations cannot lower n_rot | ISA semantics: HMR outcomes uniform, x-independent; no Z-measurement | PROVEN | kickmix instruction set as in the paper; classical bits only come from HMR/R |
| #17c | margin can at most go x8.2 => -14.0 Toffoli-eq (-0.84%) | LP with extra free columns; exact-arithmetic ceiling 2.6e-11 turn | PROVEN (ceiling) | arithmetic precision budget at 2^-36 grid, ceiling ignores cost of better arithmetic |
| #27 | plan 1 (1-bit norm, 3rd-order Chebyshev) and plan 2 (odd-divisor bijection) no-go: Q lower bound 71 / 59, C 2007-2353 / >=3850 | bit-exact model on all x + kickmix-built blocks (add, div round, sqrt, square) | MEASURED (block costs, model) ; Q bound = counting | strict compute-all / phase / uncompute-all pipeline with every register (k, s, u 22b, two remainders, 14 extra quotient bits, main remainder) live at once; "optimistic" 0.5x multiplier is ASSUMED; no pebbling/recompute, no on-the-fly phase |
| #28 | no generator from scratch | decision only | n/a | |
| #31 | true isqrt is 876-2066, 65 Toffoli (digit j costs j+1-bit Gidney add = w-1 Toffoli); in-place nonrestoring alternatives 92-173; mirror is exactly 65 | exhaustive span verify at 876/2067/33136/34689; kickmix sqrt bench | PROVEN (cuts, 65 for digit-by-digit Gidney) / MEASURED (alternatives) | one add per root digit; MBU adders |
| #32 | w=9 narrow divisor from syed generator | dropped, premise false | n/a | |
| #36 | exact forward/backward mirror impossible at Q=36: +27 of the +31 reverse excess is one round (b141) where forward HMRs away the top two remainder bits and reverse recomputes them (29 Toffoli) | exhaustive affine-span differences (2 dims: k xor-encoding + q30 residue), per-round Toffoli | PROVEN (diff) / ASSUMED (Q=37/38 price: 60,799 / 62,442 computed by formula, not built) | keeping 2 bits needs +2 wires; cheaper recompute (popcount tree etc., est. <=10 Toffoli) NOT tried; if-b2124 shrink <=2.4 |
| #38 | 19ac00a3 already is w=9 (main-div divisor D = s[3..9], 9-bit add = 8 Toffoli); w=8 second order fails (max/tol 1.24), w=8 3rd order +89.4 & Q>=45; w=10 +14.9 & Q>=38 | bit-exact family-C model, all x; per-round cost x rounds | PROVEN (what w is used; accuracy per w) / ASSUMED (delta-C and Q bounds are cost-model extrapolations; "rank 36 instr grows by 1 => Q=37" qualitative) | Taylor-in-u structure with divisor D; u^2 window 10 b |
| #39 | Entangled 39q saving (-39.5 Toffoli, 37 division rows 8->7 CCX by dropping divisor LSB s3, +4.66 rotation Toffoli-eq) cannot be transplanted row-wise: 1 row => 0.92M x out of tolerance, LP refit infeasible | diff of 330 blocks, 5 transplant attempts on all x | MEASURED (transplant); regeneration claim inferred | 19ac00a3 has margin 0.9988; Entangled re-derived upstream (sqrt remainder rows use s3 as cin) and HO (CX q15->q16, +1 Toffoli) |
| #48 | phase "overflow" term q in {-3..4} explains 74.5% of error variance; q is a function of 25-28 wires (0.01% of x decided by 16 wires); loading it costs >=48 Toffoli or new rotations; ceiling -14/-27.5 even if q free | exhaustive decomposition, conditional-entropy support search at 9196/10577/13493, LP bound | PROVEN (decomposition, supports, ceiling) / ASSUMED (>=48 load cost) | q must be computed from existing wires, loaded via the existing 25-bit word or new rotations; remaining lever: shrink the source error dy in [-1.40,+0.35] to width<=1 (ceiling -14) |
| #55 | maoxin 37q/36q are not edits of the ThemBones emit: only 11% of Toffoli products shared (37q), 43% (37->36); six stages all differ; equality of 1,401.875 is a coincidence | product fingerprints, 2k-8k sampled x, stage cut tables | MEASURED, robust | fingerprints of AND(a,b) functions identify "same computation"; different carry encodings would hide similarity but 11% vs 89% is too lopsided |
| #57 | squeeze 68eb (Entangled 39q) to 37q: +188 Toffoli (budget +43), 4,086 peak instrs uncovered; even the calibration (ThemBones emit -> 37q, known +23) fails | ThemBones squeeze tool | MEASURED but WEAK: the tool fails its own calibration, so it shows the tool is weaker than the human method, not that 37q-by-squeeze is impossible | tool = ThemBones greedy squeeze (CX / 1-CCX rebuilds) |
| #58 | deferring conditional Toffolis to Z/CZ/few-T repair saves 0: 135.4/shot conditional; 83.6 are real computation (x not restored without them), 31.0 pure-phase blocks all fail quadratic (Z/CZ) test and cubic test | 8,192 x x 2,920 time points; false positives confirmed on all x | MEASURED (sampled; cubic necessary condition only; only all-zero measurement branch times) | public lineage (Elias/Shieh/goodpjw/Flouro) already deferred what is deferrable; test is on the degree of the phase function in live wires |
| #63 / narrow-generator report | ThemBones generator cannot emit 37/36q cheaply: front half -2q +25.5, main division -1q +197 / -2q +344 (generator's own fallback emits), H1/END +8..16 / +45 (estimates); budget +43 (37q) / +88 (36q) even if Entangled's -34.4 C transfers | generator emit runs (exact numbers) | MEASURED (emit numbers) + ASSUMED (H1, END, 3%/1% success odds, "main division is pinned at 39 wires: 37 data + 2 carry") | generator's wire scheduler (24 rows, clean-wire counts 0..4) is the best available; the human 37q/36q show the same stage can be done with an unpublished conditional-reverse-loop scheme |
| #4 / council | rank-1 plans (Gemini 45-47.5k; Fable 52-84k, Gemini plan 2 Q 30-33) | paper estimates | ASSUMED -> refuted for plan 1/2 by #27 | |
| ext. research 12-10 items 4,6 | Pade/on-line division; bijective odd-divisor step | estimates + one reviewer's algebra | ASSUMED (never built on family C; bench shows bijection step 26 Toffoli vs 8 for a plain step at w=8) | |

Status per progress.md: all invsqrt tickets closed as "assumption false" or "paused"; open issue #4 is only the direction umbrella.

--------------------------------------------------------------------------------------------------
## 4. Premises nobody has questioned (candidates for the idea teams)

P1 Algorithm family. Everything since 12-10 is inside "family C": normalize (base-4, k=0..10) -> digit sqrt -> two correction divisions (Taylor in u=e/4D, second order, centred constant) -> u^2 -> one 26-round division of N(u) by D -> shift by k -> binary-weighted rotations -> exact mirror uncompute.
  The only alternatives tried are paper-level (#27 plan 1: Q>=71; plan 2). Not tried on family C: (a) quotient-free division (odd divisor bijection R -> 2R mod d, so quotient bits are read as LSB(R) xor b and rotated immediately; removes the 22-bit y register at peak, but needs the rotation weight to depend on k and needs 2w instead of w Toffoli per step: bench 26 vs 8 at w=8); (b) phase kicked back digit-by-digit during the main division (Rithvik's 37q splits rotations into two stretches, 56 rotations, C 1647 -> +23 extra rotations shows the price); (c) pebbling / partial uncompute orders instead of one compute-all/uncompute-all.
P2 Number representation. Binary, floor/truncation arithmetic, Gidney MBU adders at 1 Toffoli/bit, base-4 normalization (k up to 10, 11 classes). Untried: redundant (carry-save) residuals (doubles data wires), other normalization radix (base 16 loses up to 3 bits of mantissa => wider everything), signed-digit phase grids. Phase grid is fixed binary weights 2^-m; the 33 sites are the union of 11 shifted 25-bit windows (see section 2).
P3 Where the phase is produced. Once, mid-circuit, from a full 25-bit register (+3 window), through k-shift CSWAPs (28.5) and rotation sites. The extra 7 high sites are the price of class dynamic range (section 2). Alternatives (class-aware early rotation, second half-angle copy on the uncompute side, merging constants) were never costed; #17b only killed conditional rotations.
P4 22-bit domain. Don't-care region 25.3% of the register and the impossible top pair (11) at k=0 are available; we do not know whether 19ac00a3 exploits them (the normalization masks R_i=[x<4^i] can use b21 xor b20 instead of an AND for R_10; scan found no constant CCX, so either exploited or absent). Exhaustive-range minimisation of adder/comparator widths was proposed (ext. research item 3) but only "exact constant/affine products" were scanned; width/carry-range pruning (a carry that can never fire for any x in the domain) shows up as "constant 0 product", which scan #16d would have caught => probably empty.
P5 Error budget. Saturated in EVERY class (max |err|/tol per class k=0,1,2,3,5,6 = 0.941, 0.965, 0.978, 0.989, 0.998, 0.9988; 34 worst x pin the LP vertex). Any approximation must be paid back elsewhere; approximate deletion is only useful when mirrored consistently in compute and uncompute (as Entangled's s3 drop). A joint precision allocation (rounds per division, widths per round, rounding offsets, rotation angles) on family C with an all-x evaluator was done only for the divisor width (#38) and plan-1 widths (#27). Per-round cost is ~8 Toffoli forward / ~14 round-trip, so each round removed is worth ~0.9% - but headroom is ~0.
P6 Probabilistic / measurement tricks. All outcome-dependent randomness is uniform and x-independent (proved from the ISA). Consequences already used: MBU halves AND/adder cleanup, expected-cost accounting of conditional blocks, deferred Z/CZ/S/T phase repair. Not usable: x-dependent branching (cost cannot favour the 66.5% k=0 inputs), dithered rounding (metric is worst-case), grinding (private salt). Open: phase repair that is degree<=2 in live wires is free; degree-3 costs a CCZ; a systematic search for MORE free MBU fix-ups beyond #58's deferral test (e.g. choose which garbage wires to HMR so that parity fix-ups are quadratic) is only partly covered by the ThemBones service passes.
P7 "Rank 36 is full". Rank counts linear independence over 512 shots; wires that are AND/AND-XOR functions of other wires count as independent although they can be recomputed for 1 Toffoli. The squeeze tool's failure (#16b, #57) used CX/1-CCX recompute only. Larger recompute supports and non-greedy global scheduling (ILP over the 419 segments, 311.9 entries/shot) were not tried.
P8 Cost at the peak. All peak-reduction attempts assume the peak wires hold necessary information. Information view: phase register 25 bits + k 4 < 33 data bits; the extra data are quotient/remainder pairs kept so the mirror can run. A scheme where the mirror consumes less state (e.g. recompute y from (s,k,x-bits) after the phase, instead of reversing 26 rounds) has no published costing.
P9 Free resources: x register used as scratch (yes, in place sqrt); the don't-care region could host a bijective re-encoding of x (x -> x') that makes one stage cheaper; untried.
P10 Q vs C trade is always assumed convex (see section 5). If a design with C ~ 1.2 x current existed at Q <= 29 it would win; nothing between 36q and 62q (C 1509) tests the low-Q/high-C corner except the dead plan 2.

--------------------------------------------------------------------------------------------------
## 5. What the 39q / 37q / 36q circuits say about where 3-10% could hide

Frontier (C = Toffoli+T/4; cost = Q*C), from manifest/#39/#55/#63:

| circuit | Q | Toffoli | rot | C | cost | note |
|---|---:|---:|---:|---:|---:|---|
| ThemBones emit (e_real) | 40 | 1401.9 | 33 | - | - | no post chain |
| ThemBones 50f0140e / c639a045 | 39 | 1378.9-1379.4 | 33 | 1616.3-1616.8 | 63,035-63,055 | generator available locally, 5 min rebuild, byte-identical |
| Entangled 68eb8c13 | 39 | 1339.9 | 33 (1 T) | 1581.9 | 61,696 | -39.5 Toffoli vs ThemBones: rows 8->7 CCX in DIV1/DIV2 fwd+rev (-17 -17 -5 other), +4.66 rotation Toffoli-eq (margin used ~half) |
| maoxin fb9f8e5a / goodpjw af767af2 | 37 | 1401.9 | 33 | 1638.9 | 60,639.9 | other generator (unpublished), conditional reverse loops |
| Rithvik d2148a7c | 37 | 1406.3 | 56 | 1647.4 | 60,955 | rotations interleaved with arithmetic |
| maoxin c52e0b94 (36q) | 36 | 1446.7 | 33 | ~1682 | 60,566 | 37->36 costs +45 Toffoli, all in divisions (fwd +16, rev +30) |
| 19ac00a3 (our base) | 36 | 1433.25 | 33 | 1670.2 | 60,127.8 | = c52e0b94 + deferred phase repairs (Elias -11.3, -1.25 (+3.5 T), Flouro CCZ fold -18 cost units, angle LP) |
| 62q Panoras 9c708f7b | 62 | - | - | 1509 | 93,555 | shows the unconstrained-Q floor of this family: C only ~10% lower than at 36q |

Reading:
1. Exchange rate. Marginal Toffoli saved per extra qubit: 39->37 (Entangled->maoxin) +28.5 C per qubit removed; 37->36 +31.3 (or +45 Toffoli pre-repairs). Break-even is 45-48 per qubit near 36, ~50 near 34. Going UP is a loser (marginal saving 31 -> 6 per qubit at 62q). Going DOWN to 35q is at break-even at best (+45 observed slope vs +47.7 allowed) => 36q family C is a local optimum of its own frontier; a frontier shift is needed, not a repack.
2. The one concrete frontier shift on the table is Entangled's divisor-row trick: -34.4 C on a 39q base (-2.1%). Applied to 36q it would give ~1636 => 58.9k (-2.0%). It is blocked because (a) there is no 36q generator (maoxin/Rithvik generators unpublished; ThemBones generator collapses to +197/+344 below 39q wires in the main division), (b) row-wise transplant into 19ac00a3 fails the tolerance (#39). Everything else the community found since is 0.03%.
3. Where the 36q design pays for its width (stage table, #55): the extra 45 Toffoli vs maoxin 37q are all in the forward and reverse divisions; the 78 compute/uncompute asymmetry of 19ac00a3 sits in the reverse DIV (+76). A design that makes the reverse DIV cost the same as the forward one (251 vs 327) is a 5% pot; #36 shows the exact mirror needs +2 wires (b141 round), but cheaper recompute of those two bits was never built (est. <=10 Toffoli saved, 0.6%).
4. 3-10% candidate pots with my own numbers (all unproven):
   * A. Entangled-type approximate rows on 36q, jointly re-derived with upstream sqrt remainder and HO and a re-fit angle set: -34 C = -2.0%.
   * B. Rotation block: 7 thermometer rotations (50 Toffoli-eq, 3.0%) - realistic 0-1 rotation from re-encoding alone; larger only if the class dynamic range or rare-class (k>=3, 2.1% of x) handling changes. Margin work: -14 ceiling (0.84%), public sub-LSB CX flip got ~3.3 of it already.
   * C. Reverse-DIV asymmetry (b141 recompute 29 -> <=19 and the 44.5 `if b2124` block): up to -10..-25 (0.6-1.5%).
   * D. Qubit -1 via a frontier shift: +2.78% per qubit; needs the peak segments (311.9 entries/shot) relieved at <0.15 Toffoli each => only possible if the peak data really shrink (quotient-free division, on-the-fly phase, partial uncompute). If it works at +30 C/qubit slope it is worth -0.9% net per qubit at 36->35 and grows if slope stays < 46.
   * E. New architecture for rare classes / digit-wise kickback: unknown, can be big (Q 30 at C <= 2000 wins), no costing exists.
   * F. Public micro-gains (shift stages 0.03%, margin 0.3%): already harvested by the plateau teams; copying them is mandatory hygiene (our submission 33.63197 vs plateau 33.6355), not a rank mover.
   The 6th-place line (35.03) needs about -11.5% on invsqrt alone, which none of A..C reaches individually (sum ~ -5..-7% if all worked); D/E are the only pots large enough, and both have a thin evidence base.
5. Evidence quality warnings for idea generators: (i) the three expensive negative claims (#16b, #57, #63) are tool/generator-bound, not impossibility proofs; (ii) #27's no-go is about two specific architectures; (iii) the profile "rank" is linear rank (see P7); (iv) block costs in #27 are kickmix-built benchmarks of single operations, not global schedules.

--------------------------------------------------------------------------------------------------
## 6. Reproduction pointers / artifacts

* Verifier: /home/grason/data/google-vqcc/data/verifiers/invsqrt/verify_submission_invsqrt.py (402 lines; reference circuit nr_reference_circuit.py).
* Circuits: ~/.datasets/vqcc-public/ozertuu-quantum-sim-linalg-cache/invsqrt.kmb (19ac00a3); ~/.datasets/vqcc-public/manwithacat-apache-invsqrt{,-extra}/circuits/invsqrt/ (166 public invsqrt circuits, manifest.csv; best per Q listed in section 5).
* Generators: ~/.datasets/vqcc-public/{danishlynxthembones-...-generators/invsqrt, mliston-.../generators/invsqrt (rebuild.sh), syed3000-.../invsqrt_generator}; previous scratch rebuild env under /tmp/claude-1000/s/074705001606/scratchpad/ may be gone.
* Profile CSV: /home/grason/code/comp/verify-quantum-circuit/out/profile/invsqrt-19ac00a3.csv (per-instruction rank, Toffoli/shot, rotation/shot).
* New today: /tmp/claude-1000/s/315755228226/scratchpad/work/bits.npz (33 rotation-qubit values for all x, 9 s via tools/invsqrt_angle_fit.py collect), /tmp/claude-1000/s/315755228226/scratchpad/intel/rot_class_table.py.
* Public notebooks pulled as text (untrusted, not executed): /tmp/claude-1000/s/315755228226/scratchpad/dl/{kalidenaiarys_vqcc-33-63550-lb-seven-controls-for-invsqrt, varianceofx_vqcc-eight-control-inverse-shift, mingkangyan_vqcc-seven-controls-with-one-norm-refit, lightningv08_33-63281-inverse-sqrt-9-masks-phase-reuse, kozykappa_vqcc-apex-triple-rotations-8-83e-8, alexchilton_33-64-lb-which-circuits-survive-private-salt}.
* Heavy items only described (not run): official verifier full run (200M shots, 0.5 GB, ~15 min on 8 cores is allowed under 4 GiB but unnecessary here); ThemBones squeeze full mode (40 min single core); generator rebuild (5 min).
