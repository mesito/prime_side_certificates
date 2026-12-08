"""validate_E2.py -- the explicit-formula identity (2.5) at height 8.44e9 against the 772 719 LMFDB zeros (Section 9).
The zeros are stored as float64; at 8.4e9 their rounding is <= ulp/2 = 2^-20 ~ 9.5e-7, which moves each term k_v(u_i)
by at most 2|vhat(u_i)| T1(0) 2^-20; the sum of these bounds is printed next to the observed difference."""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from wdcert import *
z = np.load(os.path.join(HERE, 'data/lmfdb_zeros_parsed.npy')).astype(float)
T = float(np.median(z)); Lc = np.log(T/(2*np.pi)); L = Lc
print('T', T, 'zeros', len(z), z[0], z[-1], 'Lc', Lc, flush=True)
t0 = time.time(); n, Lam = sieve_prime_powers(np.exp(L)); print('sieve', len(n), f'{time.time()-t0:.0f}s', flush=True)
ps = PrimeSide(L, n, Lam)
g0 = z[len(z)//2]; out = []
for y in [2.0, 3.5, 5.0]:
    h = y/L; v = TestFn(1.0, 0.0, h, L)
    W, Werr, parts = W_total(v, g0, ps)
    Z = zero_sum(v, z, g0)
    u = z - g0; rnd = float(np.sum(2*np.abs(v.vhat(u + 0j))*v.T1(0.0)))*2.0**-20
    beyond = tail_bound(v, g0, float(min(z[-1] - g0, g0 - z[0])))[0]
    rec = dict(y=y, P=parts['prime'], A=parts['arch'], W=W, Werr=Werr, Z=Z, diff=Z - W, ratio=Z/W, ordinate_rounding_bound=rnd, tail_beyond_window=beyond)
    out.append(rec); print(rec, flush=True)
json.dump(dict(g0=g0, L=L, n_prime_powers=int(len(n)), rows=out), open(os.path.join(HERE, 'results/validate_E2.json'), 'w'), indent=1)
