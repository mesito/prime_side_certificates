import sys; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np, time
from wdcert import *
z = np.load('data/lmfdb_zeros_parsed.npy').astype(float)
T = float(np.median(z)); Lc = np.log(T/(2*np.pi)); L = Lc
print('T', T, 'zeros', len(z), z[0], z[-1], 'Lc', Lc)
t0 = time.time(); n, Lam = sieve_prime_powers(np.exp(L)); print('sieve', len(n), time.time()-t0)
ps = PrimeSide(L, n, Lam)
g0 = z[len(z)//2]
for y in [2.0, 3.5, 5.0]:
    h = y/L
    v = TestFn(1.0, 0.0, h, L)
    Wt, parts = W_total(v, g0, ps)
    Z = zero_sum(v, z, g0)
    print(f'y={y}: W_total={Wt:.6f} parts={parts}  Z={Z:.6f} ratio={Z/Wt:.7f}')
    # tail of zero sum outside window check
    print('   zero-sum beyond |u|>40:', zero_sum(v, z, g0) - zero_sum(v, z, g0, U=40.0), ' tail bound', tail_bound(v, g0, 40.0)[0])
