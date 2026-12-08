"""dh_function.py -- the Davenport-Heilbronn function in double precision (numpy), for the negative control only.
f(s) = 5^{-s} sum_r a_r zeta(s, r/5), a = (1, kappa, -kappa, -1, 0);  Lambda_H(s) = (5/pi)^{(s+1)/2} Gamma((s+1)/2) f(s),
real on the critical line.  Hurwitz zeta by Euler-Maclaurin (N ~ |Im s|/2 + 40 terms, 14 Bernoulli corrections; relative
error ~1e-12, checked against mpmath in dh_control7.py).  Zeros on the line are located by sign changes of
Lambda_H(1/2+it) compared through np.sign (the values are of size e^{-pi t/4} and their products underflow beyond t ~ 450)."""
import numpy as np
from scipy.special import loggamma, bernoulli
_BERN = bernoulli(30)
KAPPA = (np.sqrt(10 - 2*np.sqrt(5)) - 2)/(np.sqrt(5) - 1)
def hurwitz(s, a, K=14):
    s = np.asarray(s, dtype=complex)
    N = int(np.max(np.abs(s.imag)))//2 + 40
    n = np.arange(N)[:, None] + a
    out = np.sum(n**(-s[None, :]), axis=0)
    Na = N + a
    out += Na**(1 - s)/(s - 1) + 0.5*Na**(-s)
    poch, fact = s.copy(), 2.0
    for k in range(1, K + 1):
        out += _BERN[2*k]/fact*poch*Na**(-s - 2*k + 1)
        poch = poch*(s + 2*k - 1)*(s + 2*k); fact *= (2*k + 1)*(2*k + 2)
    return out
def dh_f(s):
    s = np.asarray(s, dtype=complex)
    return 5.0**(-s)*sum(c*hurwitz(s, r/5) for r, c in ((1, 1.0), (2, KAPPA), (3, -KAPPA), (4, -1.0)))
def dh_Lambda(s):
    s = np.asarray(s, dtype=complex)
    return np.exp((s + 1)/2*np.log(5/np.pi) + loggamma((s + 1)/2))*dh_f(s)
def online_zeros(tmax, step=0.05, block=2000):
    from scipy.optimize import brentq
    ts = np.arange(0.5, tmax + 2*step, step); vals = np.concatenate([dh_Lambda(0.5 + 1j*ts[i:i+block]).real for i in range(0, len(ts), block)])
    sg = np.sign(vals); idx = np.flatnonzero(sg[:-1]*sg[1:] < 0)
    g = lambda t: float(dh_Lambda(np.array([0.5 + 1j*t]))[0].real)*np.exp(np.pi*t/4)     # rescaled: same zeros, no underflow
    return np.array([brentq(g, ts[j], ts[j+1], xtol=1e-12) for j in idx]), float(np.max(np.abs(np.diff(sg[sg != 0])))) if len(sg) else 0
