"""dh_control.py -- Davenport-Heilbronn negative control (Section 11): identity and certificates at true and wrong targets.
Conditional on Hypothesis 11.1 (|E_f(t)| <= 0.5 log t + 10 for t >= 10) for the zeros outside the window."""
import sys, os, json; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from scipy.optimize import brentq
from wdcert import *; from certify2 import *
from dh_function import dh_Lambda, online_zeros
from cells import D_eval
LW = 6.0; HH = 0.9052   # all nontrivial zeros of f have |Re rho - 1/2| < sigma_1 - 1/2, sigma_1 = 1.39514 (Lemma: sum_{n>=2}|c_n| n^{-sigma_1} = 1)
n, LamH, kap = dh_lambda(int(np.exp(LW)) + 1); m = LamH != 0; ps = PrimeSide(LW, n[m], LamH[m])
TMAX = 800.0; zon, _ = online_zeros(TMAX)
import mpmath as mp; mp.mp.dps = 30; kap = (mp.sqrt(10 - 2*mp.sqrt(5)) - 2)/(mp.sqrt(5) - 1)
fmp = lambda s: (mp.mpf(5)/mp.pi)**((s + 1)/2)*mp.gamma((s + 1)/2)*5**(-s)*sum(c*mp.zeta(s, mp.mpf(r)/5) for r, c in ((1, 1), (2, kap), (3, -kap), (4, -1)))
evchk = max(abs(complex(dh_Lambda(np.array([0.5 + 1j*t]))[0]) - complex(fmp(mp.mpc(0.5, t))))/abs(complex(fmp(mp.mpc(0.5, t)))) for t in (10.3, 85.7, 233.1, 451.7, 777.7))
print('Lambda_H evaluator vs mpmath, max relative error', evchk, flush=True)
OFF = [(0.8085171825, 85.69934849), (0.6508300806, 114.1633427), (0.5743560505, 166.4793059), (0.7242576946, 176.7024612),
       (0.8695305796, 240.4046724), (0.8195495921, 320.8764897), (0.7682231236, 331.0502594), (0.6285081083, 366.6409076)]
off = [(g, s - 0.5) for (s, g) in OFF]
print('on-line zeros <', TMAX, len(zon), '<400', int(np.sum(zon < 400)), flush=True)
Mf = lambda T: T/(2*np.pi)*np.log(5*T/(2*np.pi*np.e)); counts = {int(T): dict(online=int(np.sum(zon < T)), Mf=float(Mf(T))) for T in (100, 200, 300, 400, 500, 600, 700, 800)}
# observed E_f(t) = N_f(t) - (t/2pi) log(5t/2pi e) for 10 <= t <= 400, where the off-line zeros are known (Spira):
# on-line zeros from sign changes (close pairs can be missed) plus 2 zeros per off-line pair; evaluated just below and at
# every jump of the step function, and on a grid
tj = np.sort(np.concatenate([zon[(zon >= 10) & (zon <= 400)], [g for (g, _) in off if g <= 400]]))
tt = np.unique(np.concatenate([np.linspace(10, 400, 39001), tj, np.nextafter(tj, 0)]))
Nf = np.searchsorted(np.sort(zon), tt, side='right') + 2*np.searchsorted(np.sort([g for (g, _) in off]), tt, side='right')
Eobs = Nf - Mf(tt); E_obs = dict(min=float(Eobs.min()), max=float(Eobs.max()), tmin=10.0, tmax=400.0, hyp=dict(A=0.5, B=10.0))
print('observed E_f on [10, 400]:', E_obs, flush=True)
ident = []
for (g0, h) in [(85.69934849, 0.3085171825), (114.1633427, 0.1508300806), (60.0, 0.3085171825), (60.0, 0.15)]:
    vs = TestFn(0.0, 1.0, h, LW); W, E, parts = W_total(vs, g0, ps, kind='dh'); Z = zero_sum(vs, zon, g0, offline=off); Tb, _ = tail_bound(vs, g0, 25.0, hmax=HH, kind='dh', S_H=(0.5, 10.0))
    ident.append(dict(g0=g0, h=h, W=W, Z=Z, diff=Z-W, tail=Tb, errA=E)); print('identity', ident[-1], flush=True)
res = {}
for g0 in (85.69934849, 114.1633427, 166.4793059, 60.0, 200.0, 300.0, 140.0):
    C = Centre(ps, g0, LW, LW, U=25.0, kind='dh', S_H=(0.5, 10.0), hmax=HH)
    targets = {85.69934849: [('true', 0.3085171825), ('wrong_0.15', 0.15), ('wrong_0.45', 0.45), ('wrong_0.05', 0.05)], 114.1633427: [('true', 0.1508300806), ('wrong_0.3', 0.3), ('wrong_0.05', 0.05)],
               166.4793059: [('true', 0.0743560505), ('wrong_0.2', 0.2)], 60.0: [('h0.3085', 0.3085171825), ('h0.15', 0.15), ('h0.05', 0.05)], 200.0: [('h0.3', 0.3), ('h0.1', 0.1), ('h0.05', 0.05)], 300.0: [('h0.2', 0.2), ('h0.05', 0.05)], 140.0: [('h0.3', 0.3), ('h0.1', 0.1), ('h0.05', 0.05)]}[g0]
    for lab, h in targets:
        r = C.certify(0.0, h); res[f'{g0}_{lab}'] = {k: v for k, v in r.items() if k not in ('active',)}; print(g0, lab, {k: v for k, v in r.items() if k in ('excluded', 'D', 'Marg', 'slack', 'phi_lp', 'scale', 'n_active')}, flush=True)
json.dump(dict(res=res, identity=ident, n_online=int(len(zon)), online_lt_400=int(np.sum(zon < 400)), counts=counts, evaluator_check=evchk, E_obs=E_obs), open(os.path.join(HERE, 'results/results_dh.json'), 'w'), indent=1)
