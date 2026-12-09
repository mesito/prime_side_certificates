#!/usr/bin/env python3
"""ieee_measure.py -- prime-side measures for the ball-arithmetic verifier (arb_verify.py), computed WITHOUT any library
function of the floating-point system: only IEEE-754 binary64 +, -, *, / and sqrt (correctly rounded by the standard,
round to nearest), integer arithmetic (the sieve), and enclosures from Arb (python-flint) for the anchors
log n_k and gamma0 log n_k mod 2pi.  Independent of wdcert.py, ddphase.py, stream_1e21.py.

For a centre gamma0 and a cutoff L (all n < e^L) the output is, on the nodes x_b = b dx, dx = 2^-16 (exact doubles),
    M_b = sum_n  fl( w~_n c~_n * hat_b(x~_n) ),     A_b = sum_n fl( w~_n * hat_b(x~_n) ),
with w~_n the computed Lambda(n)/sqrt(n), c~_n the computed cos(gamma0 log n), x~_n the computed log n and hat_b the
linear hat functions of the grid (weights 1-f and f of the two nodes around x~_n).  The proved error constants are
written to the metadata and re-derived in arb_verify.py:
  * |x~_n - log n| <= eps_x := 1.02 u L + 1e-28                  (anchor enclosure, double-word log1p, final rounding)
  * |w~_n - w_n| <= eps_w w_n, eps_w := 3.1 u                     (log of the prime as above, sqrt, division)
  * |c~_n - cos(gamma0 log n)| <= eps_theta(gamma0) + eps_cos     (Section 8.1 phase bound; cosine polynomial below)
  * every computed term passes through at most Nmax + nchunks + 3 roundings in the binning (products, bincount, chunks).

Cosine: r in [0, 2pi) (the reduced phase) is reduced to y = r - k pi/2, |y| <= pi/4 + 1e-12 (k = rint(r 2/pi), the
product k (pi/2)_hi exact by Dekker, the subtraction exact by Sterbenz, two further roundings: |y~ - y| <= 2u (pi/4)
+ 1e-31), and cos y, sin y are evaluated by their Taylor polynomials of degree 18 and 19 in Horner form in t = y^2:
truncation <= R^20/20! < 4e-21; Horner (Higham, Thm 5.1) <= gam(18) cosh(R) resp. gam(18) sinh(R) + u; coefficient
rounding <= u cosh R; rounding of t <= 0.35 u.  Altogether |c~ - cos r| <= 30 u for every double r in [0, 2pi]
(eps_cos below; the code asserts |y~| <= R).
"""
import sys, os, json, time, hashlib
import numpy as np
from flint import arb, ctx

HERE = os.path.dirname(os.path.abspath(__file__))
U = 2.0**-53
DX = 2.0**-16
R_BLOCK = 5e-4
EPS_COS = 30*U
EPS_W = 3.1*U
def eps_x(L): return 1.02*U*L + 1e-28

# ---------------------------------------------------------------- error-free transformations and double words (JMP 2017)
SPLIT = 134217729.0
def two_sum(a, b):
    s = a + b; ap = s - b; bp = s - ap; return s, (a - ap) + (b - bp)
def fast_two_sum(a, b):
    s = a + b; z = s - a; return s, b - z
def split(a):
    t = SPLIT*a; hi = t - (t - a); return hi, a - hi
def two_prod(a, b):
    p = a*b; ah, al = split(a); bh, bl = split(b)
    return p, ((ah*bh - p) + ah*bl + al*bh) + al*bl
def dw_add(xh, xl, yh, yl):                       # AccurateDWPlusDW, rel. err <= 3u^2 + 13u^3
    sh, sl = two_sum(xh, yh); th, tl = two_sum(xl, yl)
    c = sl + th; vh, vl = fast_two_sum(sh, c); w = tl + vl; return fast_two_sum(vh, w)
def dw_mul_fp(xh, xl, y):                         # DWTimesFP1, rel. err <= 1.5u^2 + 4u^3
    ch, cl1 = two_prod(xh, y); cl2 = xl*y; th, tl1 = fast_two_sum(ch, cl2); tl2 = tl1 + cl1; return fast_two_sum(th, tl2)
def dw_mul(xh, xl, yh, yl):                       # DWTimesDW1, rel. err <= 7u^2
    ch, cl1 = two_prod(xh, yh); tl1 = xh*yl; tl2 = xl*yh; cl2 = tl1 + tl2; cl3 = cl1 + cl2; return fast_two_sum(ch, cl3)
def dw_div_fp(xh, xl, y):                         # DWDivFP1, rel. err <= 3.5u^2
    th = xh/y; ph, pl = two_prod(th, y); dh = xh - ph; dt = dh - pl; d = dt + xl; tl = d/y; return fast_two_sum(th, tl)

# ---------------------------------------------------------------- constants from Arb
ctx.prec = 256
def _dw(x):
    """double word of the midpoint of an arb ball and the bound |x - (hi + lo)| <= rad + 2^-104 |x|"""
    m = arb(x.mid()); hi = float(m); lo = float(m - arb(hi)); return hi, lo
TWOPI = arb.pi()*2
TP_hi = float(TWOPI); TP_lo = float(TWOPI - TP_hi); TP_lo2 = float(TWOPI - TP_hi - TP_lo)
P2_hi = float(arb.pi()/2); P2_lo = float(arb.pi()/2 - P2_hi)
TWO_OVER_PI = float(2/arb.pi())
INV = [(0.0, 0.0)] + [_dw(arb(1)/k) for k in range(1, 13)]
ORDER = 12
_FACT = [1.0]
for i in range(1, 40): _FACT.append(_FACT[-1]*i)
COS_C = [float(arb((-1)**j)/arb(_FACT[2*j])) for j in range(10)]          # (-1)^j/(2j)!,  j = 0..9 (degree 18)
SIN_C = [float(arb((-1)**j)/arb(_FACT[2*j + 1])) for j in range(10)]      # (-1)^j/(2j+1)!, j = 0..9 (degree 19)
R_COS = float(arb.pi()/4) + 1e-12

def log1p_dw(xh, xl):
    """log(1+x), 0 <= x <= 5e-4, Taylor polynomial of degree 12 in Horner form in double words"""
    ph = np.full_like(xh, INV[ORDER][0]); pl = np.full_like(xh, INV[ORDER][1])
    for k in range(ORDER - 1, 0, -1):
        qh, ql = dw_mul(xh, xl, ph, pl)
        ph, pl = dw_add(np.full_like(xh, INV[k][0]), np.full_like(xh, INV[k][1]), -qh, -ql)
    return dw_mul(xh, xl, ph, pl)

def reduce_2pi(ah, al):
    """(ah + al) mod 2pi in [0, 2pi): two reduction steps with 2pi as three doubles and exact products (Section 8.1)"""
    k = np.floor(ah/TP_hi)
    kh = np.floor(k/67108864.0)*67108864.0; kl = k - kh
    rh, rl = ah, al
    for kk in (kh, kl):
        for tp in (TP_hi, TP_lo, TP_lo2):
            p, e = two_prod(kk, tp); rh, rl = dw_add(rh, rl, -p, -e)
    k2 = np.floor(rh/TP_hi)
    assert np.all(np.abs(k2) <= 128)
    for tp in (TP_hi, TP_lo, TP_lo2):
        p, e = two_prod(k2, tp); rh, rl = dw_add(rh, rl, -p, -e)
    assert np.all((rh >= -2.0**-30) & (rh <= TP_hi + 2.0**-30))
    r = rh + rl
    r = np.where(r < 0, r + TP_hi, r); r = np.where(r >= TP_hi, r - TP_hi, r)
    return r

def cos_ieee(r):
    """cos r for doubles r in [0, 2pi], IEEE basic operations only, |error| <= EPS_COS (module docstring)"""
    k = np.rint(r*TWO_OVER_PI)
    p, e = two_prod(k, P2_hi)
    y = ((r - p) - e) - k*P2_lo
    assert np.all(np.abs(y) <= R_COS)
    t = y*y
    c = np.full_like(t, COS_C[9]); s = np.full_like(t, SIN_C[9])
    for j in range(8, -1, -1):
        c = c*t + COS_C[j]; s = s*t + SIN_C[j]
    s = s*y
    q = k.astype(np.int64) % 4
    return np.where(q == 0, c, np.where(q == 1, -s, np.where(q == 2, -c, s)))

# ---------------------------------------------------------------- anchors (Arb)
def anchor_log(n0):
    """double word of log n0 (n0 an integer < 2^53), error <= 1e-60"""
    return _dw(arb(int(n0)).log())
def anchor_theta(n0, g0):
    """double word of gamma0 log n0 - 2 pi m (m integer), error <= 1e-30 (asserted)"""
    x = arb(g0)*arb(int(n0)).log()
    m = (x/TWOPI).floor()
    mi = m.unique_fmpz()
    assert mi is not None, 'anchor: integer part not determined'
    th = x - TWOPI*arb(mi)
    assert th.rad() < 1e-30 and th > -1 and th < 8
    return _dw(th)

# ---------------------------------------------------------------- sieve
def base_primes(m):
    s = np.ones(m + 1, dtype=bool); s[:2] = False
    for p in range(2, int(m**0.5) + 1):
        if s[p]: s[p*p::p] = False
    return np.flatnonzero(s)

def prime_segments(N, seg=1 << 24):
    """primes p <= N in increasing order, by segments (exact integer arithmetic)"""
    r = int(np.floor(np.sqrt(N))) + 1
    while r*r > N: r -= 1
    bp = base_primes(r + 1)
    lo = 2
    while lo <= N:
        hi = min(lo + seg, N + 1)
        s = np.ones(hi - lo, dtype=bool)
        for p in bp:
            p = int(p)
            if p*p >= hi: break
            st = max(p*p, ((lo + p - 1)//p)*p)
            s[st - lo::p] = False
        yield (np.flatnonzero(s) + lo).astype(np.float64)
        lo = hi

def prime_powers(N):
    """(n, p) for prime powers n = p^k <= N, k >= 2"""
    r = int(np.floor(np.sqrt(N))) + 1
    out = []
    for p in base_primes(r):
        p = int(p); q = p*p
        while q <= N: out.append((q, p)); q *= p
    out.sort()
    return np.array([x[0] for x in out], dtype=np.float64), np.array([x[1] for x in out], dtype=np.float64)

# ---------------------------------------------------------------- logs and phases by blocks
def blocks(n):
    i = 0; N = len(n)
    while i < N:
        n0 = n[i]; j = int(np.searchsorted(n, n0*(1 + R_BLOCK), side='right')); yield i, j, n0; i = j

def log_dw(n):
    """double-word log n for an INCREASING array of integers (doubles); returns (lh, ll, log1p_h, log1p_l, block list)"""
    assert np.all(np.diff(n) > 0), 'log_dw: the integers must be strictly increasing'
    lh = np.empty_like(n); ll = np.empty_like(n); l1h = np.empty_like(n); l1l = np.empty_like(n); bl = []
    for i, j, n0 in blocks(n):
        seg = n[i:j]
        xh, xl = dw_div_fp(seg - n0, np.zeros_like(seg), n0)
        a, b = log1p_dw(xh, xl); l1h[i:j] = a; l1l[i:j] = b
        Ah, Al = anchor_log(n0)
        lh[i:j], ll[i:j] = dw_add(np.full_like(a, Ah), np.full_like(a, Al), a, b)
        bl.append((i, j, n0))
    return lh, ll, l1h, l1l, bl

def cos_phase_ieee(l1h, l1l, bl, g0):
    out = np.empty_like(l1h)
    for i, j, n0 in bl:
        ph, pl = dw_mul_fp(l1h[i:j], l1l[i:j], g0)
        t0h, t0l = anchor_theta(n0, g0)
        ph, pl = dw_add(ph, pl, np.full_like(ph, t0h), np.full_like(ph, t0l))
        out[i:j] = cos_ieee(reduce_2pi(ph, pl))
    return out

def accumulate(Mx, x, t):
    q = x*65536.0; b = np.floor(q).astype(np.int64); f = q - b
    Mx += np.bincount(b, weights=t*(1 - f), minlength=len(Mx)) + np.bincount(b + 1, weights=t*f, minlength=len(Mx))

def build(dataset, centres, outdir):
    """centres: list of (key, g0, Lmax); one sieve pass for all of them"""
    t0 = time.time()
    Ns = {}
    for key, g0, L in centres:
        e = arb(L).exp(); Nk = e.floor().unique_fmpz(); assert Nk is not None; Ns[key] = int(Nk)
    Nall = max(Ns.values())
    nb = {key: int(np.ceil(L*65536.0)) + 2 for key, g0, L in centres}
    M = {key: np.zeros(nb[key]) for key, _, _ in centres}; A = {key: np.zeros(nb[key]) for key, _, _ in centres}
    cnt = {key: 0 for key, _, _ in centres}; nchunks = 0
    def process(n, logp_h, w_from_logp):
        nonlocal nchunks
        lh, ll, l1h, l1l, bl = log_dw(n)
        if w_from_logp is None: w = lh/np.sqrt(n)                         # primes: Lambda = log n
        else: w = w_from_logp/np.sqrt(n)                                  # prime powers: Lambda = log p
        for key, g0, L in centres:
            m = n <= Ns[key]
            if not m.any(): continue
            c = cos_phase_ieee(l1h, l1l, bl, g0)
            accumulate(M[key], lh[m], (w*c)[m]); accumulate(A[key], lh[m], w[m]); cnt[key] += int(m.sum())
        nchunks += 1
    # prime powers first (Lambda = log p, computed by the same double-word logarithm of p)
    npp, pp = prime_powers(Nall)                                         # sorted by n = p^k
    pu, inv = np.unique(pp, return_inverse=True)                         # log_dw needs an increasing array
    lph = log_dw(pu)[0][inv]
    process(npp, None, lph)
    for seg in prime_segments(Nall):
        process(seg, None, None)
        print(f'   {dataset}: primes to {seg[-1]:.3e}, {time.time() - t0:.0f}s', flush=True)
    os.makedirs(outdir, exist_ok=True)
    metas = {}
    for key, g0, L in centres:
        base = os.path.join(outdir, f'ieee_measure_{dataset}_{key}')
        np.save(base + '_M.npy', M[key]); np.save(base + '_A.npy', A[key])
        meta = dict(dataset=dataset, key=key, g0=float.hex(g0), Lmax=float.hex(L), N=Ns[key], dx=float.hex(DX), nbins=nb[key],
                    n_prime_powers=cnt[key], nchunks=nchunks + 2, eps_x=eps_x(L), eps_w=EPS_W, eps_cos=EPS_COS, r_block=R_BLOCK,
                    sha256_M=hashlib.sha256(M[key].tobytes()).hexdigest(), sha256_A=hashlib.sha256(A[key].tobytes()).hexdigest(),
                    builder='ieee_measure.py (IEEE basic operations only; anchors in Arb)', time=time.time() - t0)
        json.dump(meta, open(base + '.json', 'w'), indent=1); metas[key] = meta
        print(f'   measure {dataset} {key}: N={Ns[key]} terms={cnt[key]} sha={meta["sha256_M"][:16]}', flush=True)
    return metas

def centres_from_certificates(certdir):
    """(dataset) -> list of (key, g0, Lmax) from the certificate files"""
    import glob
    F = float.fromhex; out = {}
    for fn in sorted(glob.glob(os.path.join(certdir, '*.json'))):
        d = json.load(open(fn)); key = str(d['idx']); g0 = F(d['g0']); L = F(d['L'])
        ent = out.setdefault(d['dataset'], {})
        if key in ent: assert ent[key][0] == g0; ent[key] = (g0, max(ent[key][1], L))
        else: ent[key] = (g0, L)
    return {ds: [(k, g, L) for k, (g, L) in sorted(v.items())] for ds, v in out.items()}

if __name__ == '__main__':
    # python3 -P ieee_measure.py [dataset ...]   (default: all datasets of certificates/)
    cen = centres_from_certificates(os.path.join(HERE, 'certificates'))
    want = sys.argv[1:] or list(cen)
    for ds in want:
        print('building', ds, cen[ds], flush=True)
        build(ds, cen[ds], os.path.join(HERE, 'data_arb'))
