# Independent cost model for the dqi Q<=870 design study (#71). Run: python -I model.py
# Nothing here is copied from check.py; formulas are re-derived from design.md text.
# Tags: [MEAS] measured number quoted from the profile (inputs, not modelled); everything else is computed.
import math
t, m = 35, 12; n = 2*t; NQ = n*m; Np = 4025
T0, Q0 = 316112, 900
BE = lambda Q: T0*(Q0/Q)**2
fmt = lambda x: f"{x:,.0f}"
pct = lambda a, b: (a/b-1)*100            # signed % of a relative to b

# ---------- 1. GF(2^m) multiplication: concrete Toffoli counts -------------------
def karatsuba(k):                           # plain 2-/3-way Karatsuba rank (split ceil)
    if k == 1: return 1
    h = (k+1)//2; return 2*karatsuba(h) + karatsuba(k-h) if k > 1 else 1
MULT = {"schoolbook 12x12": (144, 36),      # M, M6 (6x6 schoolbook = 36)
        "plain Karatsuba (recursive)": (karatsuba(12), karatsuba(6)),
        "paper's Karatsuba": (63, 21),      # [lit.md]; M6 taken as M/3
        "Maslov-Yosri-Gavinsky 51 = 3*M(6)=3*17": (51, 17)}
USED = "Maslov-Yosri-Gavinsky 51 = 3*M(6)=3*17"
M, M6 = MULT[USED]

# ---------- 2. primitives (design sec 1.4) ---------------------------------------
def inv_primitive(M6):  return M6 + 3*M6 + 2*M6          # norm, N^-1=N^62 (Itoh-Tsujii: 3 mults), conj(a)*N^-1
def ctx(M6, h):                                            # full compute-use-erase context
    I = inv_primitive(M6)
    return I + 2*M6 + M6 if h == 30 else I + 2*M6 + M6 + 4*M6
def itoh_tsujii_mults(k): return int(math.log2(k-1)) + bin(k-1).count("1") - 1
def Qws(c, h): return NQ + 12*c + h + 1

# ---------- 3. measured 4b57 stage T (inputs [MEAS]) -----------------------------
S = dict(chain=40575+15058, expand=30885, lam=1160, top=3088, d16=[196, 250, 208, 196], s12=2893,
         prescan=32761, scan=44275, r1=23844, r2=14068, ret=109515)
def split(S, mult=1.0):
    fw = S['chain']+S['expand']+S['lam']+S['top']+S['d16'][0]+S['d16'][1]+S['s12']+S['prescan']
    rv = S['r1']+S['r2']+S['ret']+S['d16'][2]+S['d16'][3]
    return fw, S['scan'], rv
FW, SC, RV = split(S); STATIC = FW+SC+RV; PERSHOT_OFF = STATIC - T0

# ---------- 4. design penalties --------------------------------------------------
NINV = 2*t
pen_inv  = lambda h: 2*NINV*(ctx(M6, h) - inv_primitive(M6))
pen_norm1 = 2*n*M
def designA(h, pn=1.0, pi=1.0):
    Q = Qws(0, h); T = T0 + pi*pen_inv(h) + pn*2*pen_norm1; return Q, T
def designB(c, T_base=333238):
    return Qws(c, 24), T_base + (2-c)*pen_norm1

# ---------- 5. report -------------------------------------------------------------
rows = []     # (name, design value, recomputed value)
def chk(name, d, r): rows.append((name, d, r))
print("== GF(2^12) multiplier counts (Toffoli) =="); 
for k, (a, b) in MULT.items(): print(f"  {k:42s} M={a:4d} M6={b:3d}")
print(f"  used: {USED}; Itoh-Tsujii mults m=12: {itoh_tsujii_mults(12)}, m=6: {itoh_tsujii_mults(6)}")
print(f"  generic Itoh-Tsujii inverse 5*51 = {5*51} vs tower INV = {inv_primitive(M6)}")

chk("one qubit in T (702)", 702, T0*(1-(899/900)**2))
for Q, d in [(889,323983),(877,332910),(871,337512),(870,338289),(865,342211),(862,344597),(850,354395)]: chk(f"BE({Q})", d, BE(Q))
chk("chain mults/(t^2)", 0.89, S['chain']/M/t**2); chk("expand mults/(t^2)", 0.49, S['expand']/M/t**2)
chk("INV", 102, inv_primitive(M6)); chk("ctx h=30", 153, ctx(M6,30)); chk("ctx h=24", 221, ctx(M6,24))
for (c,h,d) in [(0,24,865),(0,30,871),(1,24,877),(1,30,883),(2,24,889)]: chk(f"Q(c={c},h={h})", d, Qws(c,h))
chk("scan Np*11", 44275, Np*11); chk("scan floor 840+10", 850, NQ+10); chk("scan 4b57 base 840+12+38", 890, NQ+12+38)
chk("static total", 318972, STATIC); chk("forward", 126866, FW); chk("reverse", 147831, RV); chk("static-per-shot", 2860, PERSHOT_OFF)
chk("textbook chain mults 2t^2", 2450, sum(2*(2*(t-k)+1) for k in range(1,t+1)))
chk("chain 4b57 vs textbook ratio", 2.2, 2*t*t*M/S['chain'])
TC = 2*(2*t*t*M + t*ctx(M6,30)) + 2*t*t*M + S['prescan']+S['scan']+S['lam']+S['top']+sum(S['d16'])
chk("textbook own T", 467694, TC)
chk("pen_inv h=30", 7140, pen_inv(30)); chk("pen_inv h=24", 16660, pen_inv(24)); chk("pen_norm per word", 7140, pen_norm1)
for h, dT, dm in [(30,337532,0.0),(24,347052,-1.4)]:
    Q, T = designA(h); chk(f"A h={h} Q", NQ+h+1, Q); chk(f"A h={h} T/shot", dT, T); chk(f"A h={h} margin% BE/T-1", dm, pct(BE(Q), T))
chk("A textbook margin %", -27.8, pct(BE(871), TC))
chk("A textbook 'over BE' %", 38.6, pct(TC, BE(871)))
for c, dT, dm in [(2,333238,-2.8),(1,340378,-2.2),(0,347518,-1.5)]:
    Q, T = designB(c); chk(f"B c={c} Q", Qws(c,24), Q); chk(f"B c={c} T", dT, T); chk(f"B c={c} margin%", dm, pct(BE(Q), T))
chk("B allowed dT at 865", 8972, BE(865)-333238); chk("B allowed T per step-dir", 64, (BE(865)-333238)/(2*n))
chk("mliston vs d856 %", 2.86, pct(333238*889**2, T0*900**2))
sl = (327946-T0)/10; chk("slope T/qubit 900->890", 1183, sl); chk("extrap T at 870", 351614, T0+30*sl); chk("extrap over BE(870) %", 3.8, pct(T0+30*sl, BE(870)))
QD = NQ+36*m+19; chk("D: Q", 1291, QD); chk("D: Q^2 ratio", 2.06, (QD/900)**2); chk("D: T needed", 153629, BE(QD))
chk("kill: chain per step", 1590, S['chain']/t); chk("kill: extra per step", 317, (BE(870)-T0)/(2*t)); chk("kill: sum", 1907, S['chain']/t+(BE(870)-T0)/(2*t))
chk("unhandled single-zero failures", 1750, 2*t*2**-12*102400)
chk("A h=24 half-penalty T", 331582, T0+pen_inv(24)/2+pen_norm1); chk("... gain %", 3.2, pct(BE(865), T0+pen_inv(24)/2+pen_norm1))
chk("D70 scan Q 840+24+10+25 (design) vs 889/890", 890, NQ+24+10+25)
chk("D16 sites: 4*(70+84) vs measured 850", 850, 4*(70+84))

print("\n== design vs recomputed ==")
bad = 0
for name, d, r in rows:
    tol = 0.006*abs(d)+0.06 if abs(d) < 100 else 0.0006*abs(d)+1.5   # rounding tolerance
    flag = "" if abs(d-r) <= tol else "  <== DIFF"; bad += bool(flag)
    print(f"  {name:48s} design {d:>12,.2f}  model {r:>12,.2f}{flag}")
print("  mismatches:", bad)

# ---------- 6. calibration on public d856 (same modelling style) -----------------
print("\n== calibration: textbook-style model of d856 vs measured ==")
mod_chain = 2*t*t*M + t*ctx(M6,30); mod_expand = t*t*M          # per direction
meas_fw_key = S['chain']+S['expand']
print(f"  key-eq chain  model {fmt(mod_chain)} vs meas {fmt(S['chain'])}: x{mod_chain/S['chain']:.2f}")
print(f"  expand        model {fmt(mod_expand)} vs meas {fmt(S['expand'])}: x{mod_expand/S['expand']:.2f}")
mod_fw = mod_chain+mod_expand+S['lam']+S['top']+S['d16'][0]+S['d16'][1]+S['s12']+S['prescan']
mod_rv = mod_chain+mod_expand+S['r1']*0+0 + sum(S['d16'][2:])   # mirror; reverse's measured extras (cheap parts) unmodelled
print(f"  forward       model {fmt(mod_fw)} vs meas {fmt(FW)}: x{mod_fw/FW:.2f}")
print(f"  scan          model {fmt(Np*11)} vs meas 44,275 (x1.000), vs 4026*11=44,286 (x{Np*11/44286:.4f}), vs CCZ-cut 48,029 (x{Np*11/48029:.3f})")
mod_rv = mod_chain+mod_expand+sum(S['d16'][2:])+S['prescan']       # reverse also undoes prescan
print(f"  reverse       model {fmt(mod_rv)} vs meas {fmt(RV)}: x{mod_rv/RV:.2f} (measured reverse is {RV/ (FW):.2f}x forward; model symmetric)")
print(f"  whole decoder model {fmt(TC)} vs static {fmt(STATIC)}: x{TC/STATIC:.3f} ({pct(TC,STATIC):+.1f}%); vs per-shot {fmt(T0)}: {pct(TC,T0):+.1f}%")
print(f"  D16 sites     model {4*154} vs meas {sum(S['d16'])}: x{4*154/sum(S['d16']):.3f}")
print(f"  qubits        model floor Q(0,24..30)={Qws(0,24)}..{Qws(0,30)} vs 4b57 {Q0}: model {Qws(0,24)-Q0:+d}..{Qws(0,30)-Q0:+d} ({pct(Qws(0,30)**2,Q0**2)/1:+.1f}% in Q^2 at best)")
print(f"  scan Q        model 850 vs 4b57 900 ({pct(850,900):+.1f}%)")
# Same recipe applied to a public point it was not fitted to: (c=2,h=24) = D70 family
Qp, Tp = Qws(2,24), T0 + pen_inv(24)
print(f"  recipe(d856 + pen_inv(24), c=2, Q={Qp}) = {fmt(Tp)} vs mliston 333,238: {pct(Tp,333238):+.2f}%; vs D70 a31716fa 357k: {pct(Tp,357000):+.1f}%; vs file G (890q) 327,946: {pct(Tp,327946):+.1f}%")

print("\n== sensitivity of Design A/B margin (BE/T-1, %) ==")
print("  multiplier M (penalties scale with M; chain kept at measured 4b57 value):")
for k, (a, b) in MULT.items():
    ctx_ = lambda h: (inv_primitive(b) + 3*b + (4*b if h == 24 else 0))
    pi = lambda h: 2*NINV*(ctx_(h)-inv_primitive(b)); pn = 2*n*a
    out = []
    for h in (30, 24):
        T = T0 + pi(h) + 2*pn; out.append(f"h={h}: T={fmt(T)} margin {pct(BE(Qws(0,h)),T):+.1f}%")
    print(f"   {k:42s} " + " | ".join(out))
print("  penalty scale s on both pen_inv and pen_norm (A):")
for s in (0.25, 0.5, 0.84, 1, 1.5, 2, 3):
    print(f"   s={s:4}: " + " | ".join(f"h={h}: {pct(BE(Qws(0,h)), T0+s*(pen_inv(h)+2*pen_norm1)):+.1f}%" for h in (30,24)))
allow = BE(865)-T0
print(f"  A h=24: allowed extra {fmt(allow)}; modelled {fmt(pen_inv(24)+2*pen_norm1)} -> break-even scale {allow/(pen_inv(24)+2*pen_norm1):.2f}")
print(f"  A h=30 (Q=871): allowed {fmt(BE(871)-T0)}; modelled {fmt(pen_inv(30)+2*pen_norm1)} -> scale {(BE(871)-T0)/(pen_inv(30)+2*pen_norm1):.3f}")
print(f"  kill-test budget if peak is 871 (not 870): {(BE(871)-T0)/(2*t)+S['chain']/t:.0f} T/step vs design 1907")
print(f"  inversion count: textbook row uses t={t} contexts/dir, penalties use ninv={NINV}; textbook T with ninv=70: {fmt(TC+2*t*ctx(M6,30))} ({pct(TC+2*t*ctx(M6,30),TC):+.1f}%)")
