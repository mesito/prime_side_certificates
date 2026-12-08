"""Certified sub-strip domination (Theorem 1.1(d)):  find a with
     (i)  on-line domination  sum_j a_j k_j(u) <= 0 on [-U,U]            (1D cells, as before)
     (ii) D_a(u,h') <= 0 on [-U,U] x (0,h1]                               (2D cells with Lipschitz inflation)
     (iii) D_a(0,h0) + eps_D < Marg_a.
Then: a pair at (g0,h0) forces another off-line pair of depth > h1 within |gamma-g0| <= U (no isolation hypothesis).
python3 -P strip_cert.py <dataset> <alpha> <idx> <h1> <y0,y0,...>"""
import sys, json, time; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np
from scipy.optimize import linprog
from certify2 import *
DATA = {'E2': 'data/lmfdb_zeros_parsed.npy', 'E3': 'data/zeros_E3.npy', 'B': 'data/zeros_B.npy'}
ds, alpha, idx, h1 = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]); ys = [float(x) for x in sys.argv[5].split(',')]; MF = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0
if ds == '1e21':
    T = 1e21; Lc = np.log(T/(2*np.pi)); L = alpha*Lc; ps = PrimeSide(L, dx=2e-5)
    M = np.load(f'results/measure_1e21_a{alpha}.npy'); meta = json.load(open(f'results/measure_1e21_a{alpha}.json')); ps.set_measure(T, M, meta['wsum']); g0 = T
else:
    z = np.load(DATA[ds]).astype(float); T = float(np.median(z)); Lc = np.log(T/(2*np.pi)); L = alpha*Lc
    n, Lam = sieve_prime_powers(np.exp(L)); ps = PrimeSide(L, n, Lam); g0 = float(z[idx])
C = Centre(ps, g0, Lc, L, U=30.0); J = len(C.fam); U = C.U; TE = C.T + C.E
# per-kernel Lipschitz data at depth h1 (rigorous norms)
# certified suprema over |c| <= h1 (N1, T1 convex in c; D2, D2t, D3, D3t by grid + Lipschitz-in-c correction, wdcert.TestFn._supc)
N1 = np.array([v.N1s(h1) for v in C.fam]); T1 = np.array([v.T1s(h1) for v in C.fam])
D2 = np.array([v.D2s(h1) for v in C.fam]); D2t = np.array([v.D2ts(h1) for v in C.fam])
D3 = np.array([v.D3s(h1) for v in C.fam]); D3t = np.array([v.D3ts(h1) for v in C.fam])
U1 = 12.0                                                   # cells on |u| <= U1; the ring U1 <= |u| <= U is handled by counting
def Lam_j(u, r):
    """gradient bound of K_j on a cell of radius r centred at (u, .):  <= 2 min(T1, D2t/au^2, D3t/au^3) min(N1, D2/au^2, D3/au^3)"""
    au = np.maximum(np.abs(u) - r, 1e-9)[:, None]
    return 2*np.minimum(np.minimum(T1[None, :], D2t[None, :]/au**2), D3t[None, :]/au**3)*np.minimum(np.minimum(N1[None, :], D2[None, :]/au**2), D3[None, :]/au**3)
# far ring U1 <= |u| <= U: |2 K_j| <= 2 (D3/U1^3)^2 per pair; number of pairs <= floor(Nbar/2), Nbar from (Z)
# M(b)-M(a) = int_a^b log(t/2pi)/(2pi) dt <= (b-a) log(b/2pi)/(2pi)  (no cancellation at 1e21)
Nbar = (U - U1)*(np.log((g0+U)/(2*np.pi)) + np.log((g0-U1)/(2*np.pi)))/(2*np.pi) + 2*(E_max(g0+U) + E_max(g0-U1))
qfar = np.floor(Nbar/2); supK = 2*np.minimum(D2/U1**2, D3/U1**3)**2
print('far ring: Nbar', Nbar, 'q_far', qfar, flush=True)
# coarse 2D node grid for the LP, fine cells for the verification
du_c, dh_c = 0.002, 0.001; du_f, dh_f = 1e-3, 1e-3; r_f = du_f/2; r_lp = du_c/2 + r_f   # LP margin covers node spacing + cell radius
# LP nodes on the boundary of the rectangle only (max principle): top edge (step du_c) and the two sides (step dh_c)
uc = np.arange(-U1, U1 + du_c/2, du_c); hc = np.arange(dh_c, h1 + dh_c/2, dh_c)
Ub = np.concatenate([uc, np.full_like(hc, U1), np.full_like(hc, -U1)]); Hb = np.concatenate([np.full_like(uc, h1), hc, hc])
Uc, Hc = Ub, Hb; K2 = np.array([2*v.K(Ub, Hb) for v in C.fam])                                         # (J, n2)
LamBar = 2*Lam_j(Ub, r_f)                                                                              # (n2, J)
print(f'centre {g0} alpha {alpha} h1 {h1}: boundary LP nodes {K2.shape[1]}', flush=True)
def solve(h0, margin_fac=1.0):
    Kp = C.Kpair(0.0, h0); cost = np.concatenate([Kp - C.W + TE, -Kp + C.W + TE])
    A1 = np.hstack([1.02*C.Kn.T, -C.Kn.T])
    A2 = np.hstack([K2.T + margin_fac*LamBar*r_lp, -K2.T + margin_fac*LamBar*r_lp])    # D_a + r*Lip(p+m) <= 0
    A = np.vstack([A1, A2]); sc = np.maximum(np.abs(A).max(1), 1e-300); A = A/sc[:, None]; b = np.zeros(A.shape[0])   # row scaling (HiGHS is unreliable without it here)
    res = linprog(cost, A_ub=A, b_ub=b, A_eq=np.ones((1, 2*J)), b_eq=[1.0], bounds=[(0, None)]*(2*J), method='highs')
    if not res.success: return None
    p, m = res.x[:J].copy(), res.x[J:].copy(); p[p < 1e-9] = 0; m[m < 1e-9] = 0
    return p, m, Kp, float(res.fun)
def verify2d(a):
    """Boundary reduction (max principle: D_a = 2 Re F_a(u - i h') is harmonic in (u,h')): max over the closed rectangle
    [-U1,U1] x [0,h1] of D_a is attained on its boundary.  The bottom edge h'=0 is the on-line domination (certified
    separately); the top edge h'=h1 and the two sides u=+-U1 are checked on cells with the Lipschitz inflation and the
    rounding bound K_err.  Returns the worst certified value (must be <= 0)."""
    act = np.flatnonzero(a != 0); worst = -np.inf
    def cells_val(uc, hc, r):
        Lam_u = Lam_j(uc, r)[:, act]; Lip = 2*(np.abs(a[act])[None, :]*Lam_u).sum(1)
        D = np.zeros_like(uc); E = np.zeros_like(uc)
        for j in act: D += 2*a[j]*C.fam[j].K(uc, hc); E += abs(a[j])*C.fam[j].K_err(uc, hc)
        return float(np.max(D + Lip*r + E))
    # top edge: cells of width du_f at h' = h1 (radius du_f/2, no extent in h')
    uf = np.arange(-U1 + du_f/2, U1, du_f); worst = max(worst, cells_val(uf, np.full_like(uf, h1), du_f/2))
    # sides: cells of height dh_f at u = +-U1 (radius dh_f/2)
    hf = np.arange(dh_f/2, h1, dh_f)
    for su in (U1, -U1): worst = max(worst, cells_val(np.full_like(hf, su), hf, dh_f/2))
    return worst
out = []
for y0 in ys:
    h0 = y0/Lc; t0 = time.time(); r = solve(h0, margin_fac=MF)
    if r is None: print(f'  y0={y0}: LP infeasible', flush=True); out.append(dict(y0=y0, feasible=False)); continue
    p, m, Kp, phi = r
    s = C.verify(p, m)                       # 1D on-line domination (fine adaptive cells)
    m2 = m*s*(1 + 1e-12); a = p - m2
    w2 = verify2d(a)                         # 2D sub-strip domination
    fpD = float(sum(abs(a[j])*C.fam[j].K_err(np.array([0.0]), np.array([h0]))[0] for j in np.flatnonzero(a != 0))); capfar = float(qfar*(np.abs(a) @ supK))
    D = float(a @ Kp) + fpD + capfar; Marg = float(a @ C.W - np.abs(a) @ TE)
    rec = dict(y0=y0, h0=h0, h1=h1, q_far=float(qfar), Nbar=float(Nbar), eps_D=fpD, phi=phi, scale1d=float(s), worst2d=w2, D=D, cap_far=capfar, Marg=Marg, slack=Marg - D, excluded=bool(D < Marg and w2 <= 0 and np.isfinite(s)),
               n_active=int(np.sum(a != 0)), sum_abs_a=float(np.abs(a).sum()), a=[float(x) for x in a], time=time.time() - t0)
    out.append(rec); print({k: v for k, v in rec.items() if k != 'a'}, flush=True)
json.dump(dict(dataset=ds, alpha=alpha, idx=idx, g0=g0, Lc=Lc, L=L, h1=h1, U=U, results=out), open(f'results/results_strip_{ds}_a{alpha}_{idx}_h{h1}_mf{MF}.json', 'w'), indent=1)
