"""Streaming prime side for g0 = 10^21 (no zero data): segmented sieve to N = e^{L}, L = alpha*Lc, binned measure with
double-double phases; then the certificate bisection.  python3 -P stream_1e21.py alpha ylo yhi iters"""
import sys, time, json, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from wdcert import *
from ddphase import cos_phase
alpha = float(sys.argv[1])
g0 = 1e21; Lc = np.log(g0/(2*np.pi)); L = alpha*Lc; N = int(np.exp(L))
print('Lc', Lc, 'L', L, 'N', N, flush=True)
ps = PrimeSide(L, dx=2e-5)
M = np.zeros(ps.nb); wsum = 0.0
# base primes
R = int(N**0.5) + 1
s = np.ones(R+1, dtype=bool); s[:2] = False
for p in range(2, int(R**0.5)+1):
    if s[p]: s[p*p::p] = False
base = np.flatnonzero(s)
# prime powers p^k <= N, k>=2 (p <= sqrt N)
pp = []; lam = []
for p in base:
    q = p*p
    while q <= N: pp.append(q); lam.append(np.log(p)); q *= p
pp = np.array(sorted(zip(pp, lam))); 
nn = pp[:,0].astype(float); ww = pp[:,1]/np.sqrt(nn)
ps.accumulate(M, np.log(nn), ww*cos_phase(nn, g0)); wsum += float(np.sum(np.abs(ww)))
print('prime powers k>=2:', len(nn), flush=True)
SEG = 1 << 26; t0 = time.time(); cnt = 0
lo = 2
while lo <= N:
    hi = min(lo + SEG, N + 1)
    seg = np.ones(hi - lo, dtype=bool)
    for p in base:
        if p*p >= hi: break
        start = max(p*p, ((lo + p - 1)//p)*p)
        seg[start - lo::p] = False
    if lo <= 1: seg[:2-lo] = False
    pr = (np.flatnonzero(seg) + lo).astype(float)
    w = np.log(pr)/np.sqrt(pr)
    ps.accumulate(M, np.log(pr), w*cos_phase(pr, g0)); wsum += float(np.sum(w)); cnt += len(pr)
    lo = hi
    if (lo // SEG) % 20 == 0: print(f'  segment to {lo:.3e}: primes so far {cnt}, {time.time()-t0:.0f}s', flush=True)
print('primes', cnt, 'wsum', wsum, 'time', time.time()-t0, flush=True)
np.save(os.path.join(HERE, f'results/measure_1e21_a{alpha}.npy'), M)
json.dump(dict(alpha=alpha, L=L, Lc=Lc, N=N, nprimes=cnt, wsum=wsum, time=time.time()-t0, nchunks=int(np.ceil(N/SEG)) + 2, nbins=ps.nb), open(os.path.join(HERE, f'results/measure_1e21_a{alpha}.json'), 'w'))
print('DONE measure', flush=True)
