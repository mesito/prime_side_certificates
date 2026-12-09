"""stream_1e21.py -- binned prime measure at g0 = 10^21 (no zero data): segmented sieve to N = floor(e^L), L = alpha*Lc,
binned measure M_b = sum_n Lambda(n) n^(-1/2) cos(10^21 log n) omega_b(log n) with the double-word phases of ddphase.py.
python3 -P stream_1e21.py alpha       (writes results/measure_1e21_a<alpha>.npy and .json, with the SHA-256 of the array)
build_measure(alpha) is also called by verify_cert.py --rebuild-measure."""
import sys, time, json, os, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import mpmath as mp
from wdcert import *
SEG = 1 << 26                        # sieve segment length
from ddphase import cos_phase

def build_measure(alpha, log=print):
    g0 = 1e21; Lc = np.log(g0/(2*np.pi)); L = alpha*Lc; N = int(np.exp(L))
    with mp.workdps(40): assert N + 1 > mp.exp(mp.mpf(L)), 'N must be >= e^L - 1'
    log('Lc', Lc, 'L', L, 'N', N)
    ps = PrimeSide(L, dx=2e-5); M = np.zeros(ps.nb); wsum = 0.0; t0 = time.time()
    R = int(N**0.5) + 1
    s = np.ones(R+1, dtype=bool); s[:2] = False
    for p in range(2, int(R**0.5)+1):
        if s[p]: s[p*p::p] = False
    base = np.flatnonzero(s)
    pp = []; lam = []
    for p in base:
        q = p*p
        while q <= N: pp.append(q); lam.append(np.log(p)); q *= p
    pp = np.array(sorted(zip(pp, lam)))
    nn = pp[:, 0].astype(float); ww = pp[:, 1]/np.sqrt(nn)
    ps.accumulate(M, np.log(nn), ww*cos_phase(nn, g0)); wsum += float(np.sum(np.abs(ww)))
    log('prime powers k>=2:', len(nn))
    cnt = 0; lo = 2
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
        if (lo // SEG) % 40 == 0: log(f'  segment to {lo:.3e}: primes so far {cnt}, {time.time()-t0:.0f}s')
    nchunks = int(np.ceil(N/SEG)) + 2
    # wsum is a COMPUTED sum: every term passes through at most SEG additions inside its np.sum and nchunks + 2 later ones;
    # the verifier converts it into an upper bound with wdcert.sum_upper(wsum, sum_path_max)
    meta = dict(alpha=alpha, L=L, Lc=Lc, N=N, nprimes=cnt, wsum=wsum, seg=SEG, sum_path_max=SEG + nchunks + 2, time=time.time()-t0, nchunks=nchunks, nbins=ps.nb,
                sha256=hashlib.sha256(M.tobytes()).hexdigest(), phase_code='ddphase.py v9 (JMP double-word algorithms, two-step reduction, interval anchors)')
    return M, meta

if __name__ == '__main__':
    alpha = float(sys.argv[1]); M, meta = build_measure(alpha, log=lambda *a: print(*a, flush=True))
    np.save(os.path.join(HERE, f'results/measure_1e21_a{alpha}.npy'), M)
    json.dump(meta, open(os.path.join(HERE, f'results/measure_1e21_a{alpha}.json'), 'w'), indent=1)
    print('DONE measure', meta, flush=True)
