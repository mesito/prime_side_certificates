"""Sub-strip certificates (Theorem 1.1(d)):  find a with
     (i)  on-line domination  sum_j a_j k_j(u) <= 0 on [-U,U]                       (cells.verify_online)
     (ii) D_a(u,h') <= 0 on [-U1,U1] x (0,h1], checked on the boundary (Lemma 5.3)   (cells.verify_strip_boundary)
     (iii) D_a(0,h0) + eps_D + Cap_a < Marg_a  (Cap_a: at most q off-line pairs in the ring U1 <= |u| <= U, count (Z) of Section 4)
Then a pair at (g0,h0) forces another off-line pair of depth > h1 within |gamma-g0| <= U.  For the same a the set of
depths h at the centre with D_a(0,h) + eps_D + Cap_a < Marg_a is certified as well (cells.depth_coverage).
python3 -P strip_cert.py <dataset> <alpha> <idx> <h1,h1,...> <y0,y0,...:y0,...>  (one y0 list per h1, separated by colons)"""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from scipy.optimize import linprog
from certify2 import *
from cells import StripConsts, verify_online, verify_strip_boundary, depth_coverage, D_eval
DATA = {'E2': 'data/lmfdb_zeros_parsed.npy', 'E3': 'data/zeros_E3.npy', 'B': 'data/zeros_B.npy'}
ds, alpha, idx = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]); H1S = [float(x) for x in sys.argv[4].split(',')]; YSS = [[float(x) for x in g.split(',')] for g in sys.argv[5].split(':')]
U, U1 = 30.0, 12.0
if ds == '1e21':
    T = 1e21; Lc = np.log(T/(2*np.pi)); L = alpha*Lc; ps = PrimeSide(L, dx=2e-5)
    M = np.load(os.path.join(HERE, f'results/measure_1e21_a{alpha}.npy')); meta = json.load(open(os.path.join(HERE, f'results/measure_1e21_a{alpha}.json')))
    ps.set_measure(T, M, meta['wsum'], nchunks=meta.get('nchunks', 200), xmax=meta['L']); g0 = T
else:
    z = np.load(os.path.join(HERE, DATA[ds])).astype(float); T = float(np.median(z)); Lc = np.log(T/(2*np.pi)); L = alpha*Lc
    n, Lam = sieve_prime_powers(np.exp(L)); ps = PrimeSide(L, n, Lam); g0 = float(z[idx])
C = Centre(ps, g0, Lc, L, U=U); J = len(C.fam); TE = C.T + C.E
for h1, ys in zip(H1S, YSS):
    sc = StripConsts(C.fam, range(J), h1)
    # ring U1 <= |u| <= U: number of zeros <= Nbar by (Z) (M(b) - M(a) <= (b - a) log(b/2pi)/2pi, no cancellation at 1e21)
    Nbar = up((U - U1)*(np.log((g0 + U)/(2*np.pi)) + np.log((g0 - U1)/(2*np.pi)))/(2*np.pi) + 2*(E_max(g0 + U) + E_max(g0 - U1)), 20)
    qfar = np.floor(Nbar/2); ringK = np.array([sc.ringK(j, U1) for j in range(J)])
    # LP nodes on the boundary of the rectangle (Lemma 5.3): top edge h' = h1, step du_c, and the side u = U1, step dh_c (symmetry in u)
    du_c, dh_c, r_f = 0.002, 0.001, 5e-4; r_lp = du_c/2 + r_f
    uc = np.arange(0.0, U1 + du_c/2, du_c); hc = np.arange(dh_c, h1 + dh_c/2, dh_c)
    Ub = np.concatenate([uc, np.full_like(hc, U1)]); Hb = np.concatenate([np.full_like(uc, h1), hc])
    K2 = np.array([2*v.K(Ub, Hb) for v in C.fam])
    LamBar = np.array([2*sc.grad(j, np.maximum(np.abs(Ub) - r_lp, 0.0)) for j in range(J)]).T
    print(f'centre {g0} alpha {alpha} h1 {h1}: q = {qfar:.0f}, boundary LP nodes {K2.shape[1]}', flush=True)
    def solve(h0):
        Kp = C.Kpair(0.0, h0); cost = np.concatenate([Kp - C.W + TE, -Kp + C.W + TE])
        A1 = np.hstack([1.02*C.Kn.T, -C.Kn.T])
        A2 = np.hstack([K2.T + LamBar*r_lp, -K2.T + LamBar*r_lp])
        A = np.vstack([A1, A2]); s_ = np.maximum(np.abs(A).max(1), 1e-300); A = A/s_[:, None]      # row scaling (HiGHS needs it here)
        res = linprog(cost, A_ub=A, b_ub=np.zeros(A.shape[0]), A_eq=np.ones((1, 2*J)), b_eq=[1.0], bounds=[(0, None)]*(2*J), method='highs')
        if not res.success: return None
        p, m = res.x[:J].copy(), res.x[J:].copy(); mx = max(p.max(), m.max()); p[p < 1e-6*mx] = 0; m[m < 1e-6*mx] = 0
        return p, m, Kp, float(res.fun)
    out = []
    for y0 in ys:
        h0 = y0/Lc; t0 = time.time(); r = solve(h0)
        if r is None: print(f'  y0={y0}: LP infeasible', flush=True); out.append(dict(y0=y0, feasible=False)); continue
        p, m, Kp, phi = r
        s, info = verify_online(C.fam, p - m, U, C.oc)
        if not np.isfinite(s): print(f'  y0={y0}: on-line domination not certifiable', flush=True); out.append(dict(y0=y0, feasible=True, excluded=False)); continue
        a = p - m*s*(1 + 1e-12)
        w2, nc = verify_strip_boundary(C.fam, a, sc, U1, h1)
        cap = up(qfar*float(np.abs(a) @ ringK), 4)
        Dc, Ec = D_eval(C.fam, a, np.array([0.0]), np.array([h0])); D = float(Dc[0] + Ec[0])
        Marg = float(a @ C.W - np.abs(a) @ TE) - gam(2*J)*float(np.abs(a) @ (np.abs(C.W) + TE))
        excl = bool(D + cap < Marg and w2 <= 0)
        cov = depth_coverage(C.fam, a, Marg, cap, h0) if excl else None
        act = np.flatnonzero(a != 0)
        rec = dict(y0=y0, h0=h0, h1=h1, q_far=float(qfar), Nbar=float(Nbar), eps_D=float(Ec[0]), phi=phi, scale1d=float(s), online_cells=info['cells'],
                   worst2d=w2, boundary_cells=nc, D=D, cap_far=cap, Marg=Marg, slack=Marg - D - cap, excluded=excl, h_cover=cov,
                   n_active=int(len(act)), sum_abs_a=float(np.abs(a).sum()), a=[float(x) for x in a],
                   active=[dict(j=int(j), lab=C.lab[j], a=float(a[j]), params=C.params([j])[0], W=float(C.W[j]), Err=float(C.E[j]), Tail=float(C.T[j])) for j in act],
                   time=time.time() - t0)
        out.append(rec); print({k: v for k, v in rec.items() if k not in ('a', 'active')}, flush=True)
    json.dump(dict(dataset=ds, alpha=alpha, idx=idx, g0=g0, Lc=Lc, L=L, h1=h1, U=U, U1=U1, results=out),
              open(os.path.join(HERE, f'results/results_strip_{ds}_a{alpha}_{idx}_h{h1}.json'), 'w'), indent=1)
