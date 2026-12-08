"""ddphase.py -- cos(g0 log n) for integer n (exact doubles) and a large exact double g0, with phase error ~1e-13,
using double-double arithmetic (Dekker/Knuth) in numpy, anchored by mpmath values at chunk boundaries.

log n = log n_k + log(1 + x),  x = (n - n_k)/n_k  (|x| <= r),  log(1+x) by its Taylor series to order 11 in dd,
g0 log n mod 2pi = [theta_k + g0 * log(1+x)] mod 2pi with theta_k = (g0 log n_k mod 2pi) from mpmath (50 digits).
The product g0 * log(1+x) (<= 1e18 in size) and its reduction mod 2pi are done in dd with exact Dekker products."""
import numpy as np
import mpmath as mp
SPLIT = 134217729.0  # 2^27 + 1

def two_sum(a, b):
    s = a + b; bb = s - a; e = (a - (s - bb)) + (b - bb); return s, e
def quick_two_sum(a, b):
    s = a + b; e = b - (s - a); return s, e
def split(a):
    t = SPLIT*a; hi = t - (t - a); lo = a - hi; return hi, lo
def two_prod(a, b):
    p = a*b; ah, al = split(a); bh, bl = split(b)
    e = ((ah*bh - p) + ah*bl + al*bh) + al*bl; return p, e
def dd_add(ah, al, bh, bl):
    s, e = two_sum(ah, bh); e = e + al + bl; return quick_two_sum(s, e)
def dd_mul(ah, al, bh, bl):
    p, e = two_prod(ah, bh); e = e + ah*bl + al*bh; return quick_two_sum(p, e)
def dd_mul_d(ah, al, b):
    p, e = two_prod(ah, b); e = e + al*b; return quick_two_sum(p, e)
def dd_div_d(ah, al, b):
    q1 = ah/b; p, e = two_prod(q1, b); r = (ah - p - e + al); q2 = r/b; return quick_two_sum(q1, q2)

mp.mp.dps = 50
TWOPI = mp.mpf(2)*mp.pi
TP_hi = float(TWOPI); TP_lo = float(TWOPI - mp.mpf(TP_hi)); TP_lo2 = float(TWOPI - mp.mpf(TP_hi) - mp.mpf(TP_lo))

def log1p_dd(xh, xl, order=12):
    """log(1+x) for dd x with |x| <= 5e-4, Horner in dd:  x(1 - x(1/2 - x(1/3 - ...)))"""
    ph, pl = np.full_like(xh, 1.0/order), np.zeros_like(xh)
    for k in range(order-1, 0, -1):
        # p = 1/k - x*p
        qh, ql = dd_mul(xh, xl, ph, pl)
        ph, pl = dd_add(np.full_like(xh, 1.0/k), np.full_like(xh, float(mp.mpf(1)/k - mp.mpf(1.0/k))), -qh, -ql)
    return dd_mul(xh, xl, ph, pl)

def reduce_2pi(ah, al):
    """(ah + al) mod 2pi for |ah| up to ~1e18, result in [0, 2pi) as a double with error ~ 1e-14."""
    k = np.floor(ah/TP_hi)            # may exceed 2^53: split k into exact parts
    kh = np.floor(k/67108864.0)*67108864.0; kl = k - kh     # k = kh + kl, |kl| < 2^26, kh multiple of 2^26
    # subtract k*2pi = (kh+kl)*(TP_hi + TP_lo + TP_lo2) with exact products
    rh, rl = ah, al
    for kk in (kh, kl):
        for tp in (TP_hi, TP_lo, TP_lo2):
            p, e = two_prod(kk, tp); rh, rl = dd_add(rh, rl, -p, -e)
    r = rh + rl
    r = np.where(r < 0, r + TP_hi, r); r = np.where(r >= TP_hi, r - TP_hi, r)
    return r

def cos_phase(n, g0, r=5e-4):
    """n: float64 array of exact integers, sorted ascending; g0: exact double. returns cos(g0 log n)."""
    n = np.asarray(n, dtype=float); out = np.empty_like(n)
    i = 0; N = len(n)
    g0m = mp.mpf(g0)
    while i < N:
        n0 = n[i]; j = int(np.searchsorted(n, n0*(1+r), side='right'))
        seg = n[i:j]
        th0 = float(mp.fmod(g0m*mp.log(mp.mpf(int(n0))), TWOPI))
        xh, xl = dd_div_d(seg - n0, np.zeros_like(seg), n0)         # exact integer difference / n0
        lh, ll = log1p_dd(xh, xl)
        ph, pl = dd_mul_d(lh, ll, g0)                                # g0 * log(1+x)
        ph, pl = dd_add(ph, pl, np.full_like(ph, th0), np.zeros_like(ph))
        out[i:j] = np.cos(reduce_2pi(ph, pl))
        i = j
    return out

if __name__ == '__main__':
    import time
    for g0 in (8436261499.928301, 3.000175e12, 1e21):
        n = np.sort(np.unique(np.concatenate([np.random.randint(2, 2**33, 2000), [2, 3, 5, 7, 11, 2**33-1]]))).astype(float)
        t0 = time.time(); c = cos_phase(n, g0); dt = time.time()-t0
        ref = np.array([float(mp.cos(mp.mpf(g0)*mp.log(mp.mpf(int(x))))) for x in n])
        print(g0, 'max err', np.max(np.abs(c-ref)), 'time', dt)
