"""ddphase.py -- cos(g0 log n) for integers n (exact doubles) and an exact double g0, with a proved phase error bound.

Double-word ("double-double") arithmetic with the algorithms of Joldes, Muller and Popescu (ACM TOMS 44 (2017), Art. 15),
whose relative errors are proved there (u = 2^-53):
    two_sum, fast_two_sum, two_prod (Dekker product, Veltkamp splitting)          exact
    dw_add_fp   (DWPlusFP, Alg. 4)                                               <= 2u^2
    dw_add      (AccurateDWPlusDW, Alg. 6)                                       <= 3u^2 + 13u^3
    dw_mul_fp   (DWTimesFP1, Alg. 7)                                             <= 1.5u^2 + 4u^3
    dw_mul      (DWTimesDW1, Alg. 10)                                            <= 7u^2
    dw_div_fp   (DWDivFP1, Alg. 13)                                              <= 3.5u^2
All relative errors are with respect to the exact result of the operation on the (double-word) inputs; in particular
dw_add has a relative error bound even under cancellation (the "sloppy" addition used in earlier versions has none).

Algorithm: log n = log n_k + log(1 + x),  x = (n - n_k)/n_k,  0 <= x <= r = 5e-4 (blocks [n_k, n_k(1+r)]);
theta_k = g0 log n_k mod 2pi from a 50-digit evaluation (local mpmath context), stored as a double word;
log(1+x) by its Taylor polynomial of degree 12 (remainder < x^13/13 < 1e-43) in Horner form;  psi = g0 log(1+x);
phase = (theta_k + psi) reduced modulo 2pi with 2pi stored as three doubles and the multiples formed by exact products.
The error bound eps_phase(g0) of wdcert.py is derived in Section 8.1 of the paper from the bounds above."""
import numpy as np
import mpmath as mp

SPLIT = 134217729.0  # 2^27 + 1

def two_sum(a, b):
    s = a + b; ap = s - b; bp = s - ap; return s, (a - ap) + (b - bp)
def fast_two_sum(a, b):
    s = a + b; z = s - a; return s, b - z
def split(a):
    t = SPLIT*a; hi = t - (t - a); return hi, a - hi
def two_prod(a, b):
    p = a*b; ah, al = split(a); bh, bl = split(b)
    return p, ((ah*bh - p) + ah*bl + al*bh) + al*bl
def dw_add_fp(xh, xl, y):                       # DWPlusFP (Alg. 4)
    sh, sl = two_sum(xh, y); v = xl + sl; return fast_two_sum(sh, v)
def dw_add(xh, xl, yh, yl):                     # AccurateDWPlusDW (Alg. 6)
    sh, sl = two_sum(xh, yh); th, tl = two_sum(xl, yl)
    c = sl + th; vh, vl = fast_two_sum(sh, c); w = tl + vl; return fast_two_sum(vh, w)
def dw_mul_fp(xh, xl, y):                       # DWTimesFP1 (Alg. 7)
    ch, cl1 = two_prod(xh, y); cl2 = xl*y; th, tl1 = fast_two_sum(ch, cl2); tl2 = tl1 + cl1; return fast_two_sum(th, tl2)
def dw_mul(xh, xl, yh, yl):                     # DWTimesDW1 (Alg. 10)
    ch, cl1 = two_prod(xh, yh); tl1 = xh*yl; tl2 = xl*yh; cl2 = tl1 + tl2; cl3 = cl1 + cl2; return fast_two_sum(ch, cl3)
def dw_div_fp(xh, xl, y):                       # DWDivFP1 (Alg. 13)
    th = xh/y; ph, pl = two_prod(th, y); dh = xh - ph; dt = dh - pl; d = dt + xl; tl = d/y; return fast_two_sum(th, tl)

with mp.workdps(60):
    _TWOPI = 2*mp.pi
    TP_hi = float(_TWOPI); TP_lo = float(_TWOPI - TP_hi); TP_lo2 = float(_TWOPI - TP_hi - TP_lo)
    INV = [(0.0, 0.0)] + [(float(mp.mpf(1)/k), float(mp.mpf(1)/k - mp.mpf(float(mp.mpf(1)/k)))) for k in range(1, 13)]   # 1/k as double words
ORDER = 12

def log1p_dw(xh, xl):
    """log(1+x) = x(1 - x(1/2 - x(1/3 - ... - x/12)))  for 0 <= x <= 5e-4, Horner in double-word arithmetic"""
    ph = np.full_like(xh, INV[ORDER][0]); pl = np.full_like(xh, INV[ORDER][1])
    for k in range(ORDER - 1, 0, -1):
        qh, ql = dw_mul(xh, xl, ph, pl)                                    # x p
        ph, pl = dw_add(np.full_like(xh, INV[k][0]), np.full_like(xh, INV[k][1]), -qh, -ql)   # 1/k - x p
    return dw_mul(xh, xl, ph, pl)

def reduce_2pi(ah, al):
    """(ah + al) mod 2pi as a double in [0, 2pi) (up to the final rounding); |ah| < 2^79."""
    k = np.floor(ah/TP_hi)
    kh = np.floor(k/67108864.0)*67108864.0; kl = k - kh                   # exact split, |kl| < 2^26 + 1
    rh, rl = ah, al
    for kk in (kh, kl):
        for tp in (TP_hi, TP_lo, TP_lo2):
            p, e = two_prod(kk, tp); rh, rl = dw_add(rh, rl, -p, -e)
    r = rh + rl
    r = np.where(r < 0, r + TP_hi, r); r = np.where(r >= TP_hi, r - TP_hi, r)
    return r

def cos_phase(n, g0, r=5e-4):
    """n: float64 array of exact integers (< 2^53), sorted ascending; g0: exact double. Returns cos(g0 log n)."""
    n = np.asarray(n, dtype=float); out = np.empty_like(n)
    i = 0; N = len(n)
    while i < N:
        n0 = n[i]; j = int(np.searchsorted(n, n0*(1 + r), side='right'))
        seg = n[i:j]
        with mp.workdps(50):
            th = mp.fmod(mp.mpf(g0)*mp.log(mp.mpf(int(n0))), 2*mp.pi)
            t0h = float(th); t0l = float(th - mp.mpf(t0h))
        xh, xl = dw_div_fp(seg - n0, np.zeros_like(seg), n0)            # (n - n0)/n0, numerator exact
        lh, ll = log1p_dw(xh, xl)
        ph, pl = dw_mul_fp(lh, ll, g0)                                    # psi = g0 log(1+x)
        ph, pl = dw_add(ph, pl, np.full_like(ph, t0h), np.full_like(ph, t0l))
        out[i:j] = np.cos(reduce_2pi(ph, pl))
        i = j
    return out

if __name__ == '__main__':
    import time, sys
    rng = np.random.default_rng(1); worst = {}
    for g0 in (8436261499.928301, 3.000175e12, 1e21):
        n = np.unique(np.concatenate([rng.integers(2, 13_000_000_000, int(sys.argv[1]) if len(sys.argv) > 1 else 3000), [2, 3, 5, 7, 11, 12_615_662_609]])).astype(float)
        t0 = time.time(); c = cos_phase(n, g0); dt = time.time() - t0
        with mp.workdps(60):
            ref = np.array([float(mp.cos(mp.mpf(g0)*mp.log(mp.mpf(int(x))))) for x in n])
        worst[g0] = float(np.max(np.abs(c - ref))); print(g0, 'max |cos error|', worst[g0], 'time', dt)
