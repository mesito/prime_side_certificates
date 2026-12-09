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
theta_k = g0 log n_k mod 2pi from an enclosure in mpmath interval arithmetic (50 digits), stored as a double word;
log(1+x) by its Taylor polynomial of degree 12 (remainder < x^13/13 < 1e-43) in Horner form;  psi = g0 log(1+x);
phase = (theta_k + psi) reduced modulo 2pi in two steps (see reduce_2pi), with 2pi stored as three doubles and the multiples
formed by exact products.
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

RANGE_TOL = 2.0**-30

def reduce_2pi(ah, al):
    """(ah + al) mod 2pi as a double in [0, 2pi]; ah >= 0, ah < 2^79.
    Step 1: k = floor(fl(ah/TP_hi)) is an integer double, but |fl(ah/TP_hi) - a/2pi| <= u ah/TP_hi (division)
    + 0.36 u ah/TP_hi (TP_hi vs 2pi) + |al|/2pi (al <= u|ah|, normalised pair) <= 2.4 u |a|/2pi, hence
    |k - floor(a/2pi)| <= 2.4 u |a|/2pi + 1 and |a - k T| <= (2.4 u |a|/2pi + 2) 2pi (at 10^21, a <= 5e17: < 24 * 2pi).  Step 2: k2 = floor(fl(rh/TP_hi)) is a small integer (|k2| <= 2^7 asserted), exact, and a - (k+k2) 2pi
    is formed again in double-word arithmetic; its high part is now within RANGE_TOL of [0, TP_hi] (asserted).
    Both steps subtract exact Dekker products of an integer double and the three doubles of 2pi."""
    k = np.floor(ah/TP_hi)
    kh = np.floor(k/67108864.0)*67108864.0; kl = k - kh                   # exact split, 0 <= kl < 2^26
    rh, rl = ah, al
    for kk in (kh, kl):
        for tp in (TP_hi, TP_lo, TP_lo2):
            p, e = two_prod(kk, tp); rh, rl = dw_add(rh, rl, -p, -e)
    k2 = np.floor(rh/TP_hi)                                               # second reduction (k2 = 0 leaves (rh, rl) unchanged)
    assert np.all(np.abs(k2) <= 128), 'reduction: first quotient off by more than 128'
    for tp in (TP_hi, TP_lo, TP_lo2):
        p, e = two_prod(k2, tp); rh, rl = dw_add(rh, rl, -p, -e)
    assert np.all((rh >= -RANGE_TOL) & (rh <= TP_hi + RANGE_TOL)), 'reduced phase outside [-tol, 2pi + tol]'
    r = rh + rl
    r = np.where(r < 0, r + TP_hi, r); r = np.where(r >= TP_hi, r - TP_hi, r)
    return r

ANCHOR_RAD = 1e-26

def anchor(n0, g0):
    """theta = g0 log n0 mod 2pi as a double word, from an enclosure in mpmath interval arithmetic (mpmath.iv, 50 digits):
    x = [g0] * log([n0]) is an interval containing g0 log n0, k = floor(mid(x)/2pi) an exact integer, and
    th = x - k * 2 [pi] an interval containing g0 log n0 - 2 pi k.  The double word (t0h, t0l) of its midpoint is within
    rad(th) + 2pi u^2 (1.01) of every point of th; rad(th) < ANCHOR_RAD is asserted.  The iv precision is set locally."""
    iv = mp.iv; old = iv.dps
    try:
        iv.dps = 50
        x = iv.mpf(g0)*iv.log(iv.mpf(int(n0)))
        with mp.workdps(60):
            xa = mp.mp.make_mpf(x._mpi_[0]); xb = mp.mp.make_mpf(x._mpi_[1]); k = int(mp.floor((xa + xb)/2/(2*mp.pi)))
        th = x - k*2*iv.pi
        ta, tb = th._mpi_
    finally:
        iv.dps = old
    with mp.workdps(60):
        a = mp.mp.make_mpf(ta); b = mp.mp.make_mpf(tb); mid = (a + b)/2; rad = (b - a)/2
        assert rad < ANCHOR_RAD and a > -1 and b < 8, 'anchor enclosure too wide or out of range'
        t0h = float(mid); t0l = float(mid - mp.mpf(t0h))
    return t0h, t0l

def cos_phase(n, g0, r=5e-4):
    """n: float64 array of exact integers (< 2^53), sorted ascending; g0: exact double. Returns cos(g0 log n)."""
    n = np.asarray(n, dtype=float); out = np.empty_like(n)
    i = 0; N = len(n)
    while i < N:
        n0 = n[i]; j = int(np.searchsorted(n, n0*(1 + r), side='right'))
        seg = n[i:j]
        t0h, t0l = anchor(n0, g0)
        xh, xl = dw_div_fp(seg - n0, np.zeros_like(seg), n0)            # (n - n0)/n0, numerator exact
        lh, ll = log1p_dw(xh, xl)
        ph, pl = dw_mul_fp(lh, ll, g0)                                    # psi = g0 log(1+x)
        ph, pl = dw_add(ph, pl, np.full_like(ph, t0h), np.full_like(ph, t0l))
        out[i:j] = np.cos(reduce_2pi(ph, pl))
        i = j
    return out

if __name__ == '__main__':
    # python3 -P ddphase.py [n]: (1) two-step reduction on large arguments (range and circular error against 60 digits),
    # (2) cos(g0 log n) against 60-digit values at the three heights of the paper (empirical; the bound is eps_phase)
    import time, sys
    rng = np.random.default_rng(1); worst = {}
    a = np.sort(rng.uniform(0, 5.2e17, 200000)); r = reduce_2pi(a, np.zeros_like(a))
    assert r.min() >= 0 and r.max() < 2*np.pi
    with mp.workdps(60):
        ce = 0.0
        for x, y in zip(list(a[::1000]) + [5e17, 4.9e17, 4e17, 3e17], list(r[::1000]) + list(reduce_2pi(np.array([5e17, 4.9e17, 4e17, 3e17]), np.zeros(4)))):
            d = abs(mp.mpf(y) - mp.fmod(mp.mpf(x), 2*mp.pi)); ce = max(ce, float(min(d, 2*mp.pi - d)))
    print('reduction: range [%.3g, %.6f], max circular error %.3g (= %.3f u 2pi)' % (r.min(), r.max(), ce, ce/(2**-53*2*np.pi)))
    assert ce < 6*np.pi*2**-53
    for g0 in (8436261499.928301, 3.000175e12, 1e21):
        n = np.unique(np.concatenate([rng.integers(2, 13_000_000_000, int(sys.argv[1]) if len(sys.argv) > 1 else 3000), [2, 3, 5, 7, 11, 12_615_662_609]])).astype(float)
        t0 = time.time(); c = cos_phase(n, g0); dt = time.time() - t0
        with mp.workdps(60):
            ref = np.array([float(mp.cos(mp.mpf(g0)*mp.log(mp.mpf(int(x))))) for x in n])
        worst[g0] = float(np.max(np.abs(c - ref))); print(g0, 'max |cos error|', worst[g0], 'time', dt)
