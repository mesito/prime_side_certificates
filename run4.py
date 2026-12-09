"""run4.py -- certificates at the grid targets (Tables 2-5): python3 -P run4.py <E2|E3|B|1e21> <alpha> <idx,...> [--region]
(dataset in E2, E3, B, 1e21; writes results/results4_<dataset>_a<alpha>.jsonl)"""
import sys, json, time, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from certify2 import *
from cells import D_eval
DATA = {'E2': os.path.join(HERE, 'data/lmfdb_zeros_parsed.npy'), 'E3': os.path.join(HERE, 'data/zeros_E3.npy'), 'B': os.path.join(HERE, 'data/zeros_B.npy')}
YS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
ds, alpha, spec = sys.argv[1], float(sys.argv[2]), sys.argv[3]; region = '--region' in sys.argv
if ds in DATA:
    z = np.load(DATA[ds]).astype(float); T = float(np.median(z)); Lc = np.log(T/(2*np.pi)); L = alpha*Lc
    n, Lam = sieve_prime_powers(np.exp(L)); ps = PrimeSide(L, n, Lam); kind = 'zeta'; U = 30.0
    centres = [(int(s), float(z[int(s)])) for s in spec.split(',')] if not spec.startswith('g0:') else [(None, float(s)) for s in spec[3:].split(',')]
elif ds == '1e21':
    T = 1e21; Lc = np.log(T/(2*np.pi)); L = alpha*Lc; ps = PrimeSide(L, dx=2e-5)
    M = np.load(os.path.join(HERE, f'results/measure_1e21_a{alpha}.npy')); meta = json.load(open(os.path.join(HERE, f'results/measure_1e21_a{alpha}.json')))
    ps.set_measure(T, M, meta['wsum'], nchunks=meta['nchunks'], xmax=meta['L']); kind = 'zeta'; U = 30.0; centres = [(None, T)]
else:
    raise SystemExit('dataset')
out = open(os.path.join(HERE, f'results/results4_{ds}_a{alpha}.jsonl'), 'a')
for idx, g0 in centres:
    C = Centre(ps, g0, Lc, L, U=U, kind=kind)
    scan = []; ystar = None; certs = {}
    for y in YS:
        r = C.certify(0.0, y/Lc); scan.append({k: v for k, v in r.items() if k not in ('a', 'active')})
        if r.get('excluded'):
            certs[y] = r
            if ystar is None: ystar = y
        print(f'  y={y}: excluded={r.get("excluded")} slack={r.get("slack")} phi_lp={r.get("phi_lp")}', flush=True)
    rec = dict(dataset=ds, alpha=alpha, T=T, Lc=Lc, L=L, g0=g0, idx=idx, ystar=ystar, scan=scan, certs={str(y): r for y, r in certs.items()},
               dict_size=len(C.fam), dict_time=C.time, Wj=[float(x) for x in C.W], Tj=[float(x) for x in C.T], Ej=[float(x) for x in C.E], lab=C.lab)
    if region and certs:
        # union over the certified a's of the excluded regions on |u| <= 1, h' <= 1/2
        du = dh = 1e-3; ug = np.arange(-1.0, 1.0 + du/2, du); hg = np.arange(dh/2, 0.5, dh); rad = np.hypot(du/2, dh/2)
        union = np.zeros((len(ug), len(hg)), dtype=bool)
        def Lam_(v, hm): return 2*max(v.T1(hm), v.T1(-hm))*max(v.N1(hm), v.N1(-hm))
        for y, r in certs.items():
            a = np.array(r['a']); act = np.flatnonzero(a != 0)
            for jh, hh in enumerate(hg):
                hm = hh + dh/2; Lip = 2*sum(abs(a[j])*Lam_(C.fam[j], hm) for j in act)
                D = np.zeros_like(ug)
                Dc, Ec = D_eval(C.fam, a, ug, np.full_like(ug, hh)); D += Dc
                union[:, jh] |= (D + Ec + Lip*rad < r['Marg'])
        col0 = union[np.argmin(np.abs(ug))]
        hmin = np.array([hg[np.flatnonzero(union[i])].min() if union[i].any() else np.nan for i in range(len(ug))])
        hmax_ = np.array([hg[np.flatnonzero(union[i])].max() if union[i].any() else np.nan for i in range(len(ug))])
        full = np.array([union[i].all() for i in range(len(ug))])
        rec['region'] = dict(u0_covered_from_y=float(hg[np.flatnonzero(col0)].min()*Lc) if col0.any() else None, u0_all=bool(col0.all()),
                             u_full_cover=[float(ug[np.flatnonzero(full)].min()), float(ug[np.flatnonzero(full)].max())] if full.any() else None,
                             band=[(float(u), float(a_*Lc) if a_ == a_ else None, float(b_*Lc) if b_ == b_ else None) for u, a_, b_ in zip(ug[::20], hmin[::20], hmax_[::20])])
        np.save(os.path.join(HERE, f'results/union4_{ds}_a{alpha}_{idx}.npy'), union)
        print('  region: u=0 covered from y =', rec['region']['u0_covered_from_y'], 'all depths at u=0:', rec['region']['u0_all'], 'full-cover u-range:', rec['region']['u_full_cover'], flush=True)
    out.write(json.dumps(rec) + '\n'); out.flush()
    print('RESULT', ds, alpha, idx, g0, 'ystar', ystar, flush=True)
