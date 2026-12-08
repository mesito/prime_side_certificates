#!/usr/bin/env python3
"""certify2.py -- the general sign-structured certificate.

Dictionary of kernels v_0..v_J in V_L.  For a in R^{J+1} with  sum_j a_j k_j(u) <= 0  on |u| <= U  (certified by cells),
an isolated pair at (g0+u0, h0) satisfies
        D_a(u0,h0) := 2 sum_j a_j K_j(u0,h0)  >=  Marg_a := sum_j a_j W_j - sum_j |a_j| (Tail_j + Err_j).
Target (0,h0) is excluded iff some admissible a has D_a(0,h0) < Marg_a.  With a = p - m, p,m >= 0, this is the LP
        minimise  Phi(p,m) = 2 sum (p_j - m_j) K_j(0,h0) - sum (p_j - m_j) W_j + sum (p_j + m_j)(Tail_j + Err_j)
        s.t.      sum_j p_j k_j(u) <= sum_j m_j k_j(u)  on [-U,U],   sum (p_j + m_j) = 1,
and exclusion iff Phi_min < 0.
"""
import sys, time, json
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np
from scipy.optimize import linprog
from wdcert import *

def dictionary(Lc, L, yrefs=(1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0), hfacs=(0.5, 1.0, 2.0, 4.0), Lfacs=(1.0, 0.7, 0.4), ycosh=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)):
    fam, lab = [], []
    for y in yrefs:
        h = y/Lc
        for Lf in (1.0, 0.7):
            v = TestFn(0.0, 1.0, h, Lf*L); nrm = np.sqrt(v.norm2()); fam.append(TestFn(0.0, 1.0/nrm, h, Lf*L)); lab.append(('quad', y, 1.0, Lf, 0.0))
        for hf in hfacs:
            for Lf in Lfacs:
                hj, Lj = hf*h, Lf*L
                C = TestFn(1.0, 0.0, hj, Lj).vhat(np.array([-1j*h]))[0].real; S = TestFn(0.0, 1.0, hj, Lj).vhat(np.array([-1j*h]))[0].real
                for sg in (+1,):          # v^- is the reflection of v^+: identical W, k, K(0,h'); only one is kept
                    b = sg*C/S; v = TestFn(1.0, b, hj, Lj); nrm = np.sqrt(v.norm2()); fam.append(TestFn(1.0/nrm, b/nrm, hj, Lj)); lab.append(('pn', y, hf, Lf, sg))
    for y in ycosh:
        for Lf in Lfacs:
            v = TestFn(1.0, 0.0, y/Lc, Lf*L); nrm = np.sqrt(v.norm2()); fam.append(TestFn(1.0/nrm, 0.0, y/Lc, Lf*L)); lab.append(('cosh', y, 1.0, Lf, 0.0))
    return fam, lab

class Centre:
    """all prime-side quantities of the dictionary at one centre"""
    def __init__(self, ps, g0, Lc, L, U=30.0, kind='zeta', S_H=3.0, fam=None, lab=None, verbose=True, hmax=0.5):
        t0 = time.time()
        self.ps, self.g0, self.Lc, self.L, self.U, self.kind, self.hmax = ps, g0, Lc, L, U, kind, hmax
        self.fam, self.lab = (fam, lab) if fam is not None else dictionary(Lc, L)
        J = len(self.fam)
        self.W = np.zeros(J); self.E = np.zeros(J); self.T = np.zeros(J)
        for j, v in enumerate(self.fam):
            self.W[j], self.E[j], _ = W_total(v, g0, ps, kind=kind)
            self.T[j] = tail_bound(v, g0, U, hmax=hmax, kind=kind, S_H=S_H)[0]
        self.lam1 = np.array([v.T1(0.0) for v in self.fam]); self.lamt = np.array([v.D2t() for v in self.fam])
        # coarse grid node values
        self.ug = np.arange(-U, U + 2e-3, 4e-3); self.Kn = np.array([v.kline(self.ug) for v in self.fam])
        self.time = time.time() - t0
        if verbose: print(f'centre {g0}: dictionary {J} kernels, {self.time:.0f}s', flush=True)
    def Kpair(self, u0, h0):
        return np.array([2*float(v.K(np.array([u0]), np.array([h0]))[0]) for v in self.fam])
    def lp(self, u0, h0, safety=1.02):
        J = len(self.fam); Kp = self.Kpair(u0, h0); TE = self.T + self.E
        cost = np.concatenate([Kp - self.W + TE, -Kp + self.W + TE])            # [p; m]
        A_ub = np.hstack([safety*self.Kn.T, -self.Kn.T]); b_ub = np.zeros(len(self.ug))
        A_eq = np.ones((1, 2*J)); b_eq = np.array([1.0])
        res = linprog(cost, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=[(0, None)]*(2*J), method='highs')
        if not res.success: return None
        p, m = res.x[:J].copy(), res.x[J:].copy(); p[p < 1e-13] = 0; m[m < 1e-13] = 0
        return p, m, float(res.fun), Kp
    def verify(self, p, m, bands=((6,1e-4),(12,5e-5),(20,2e-5),(30,1e-5),(60,5e-6),(1e9,1e-3))):
        """rigorous cell check of  sum p_j k_j <= sum m_j k_j  on [-U,U]; returns the scale s>=1 to apply to m."""
        U = self.U; scale = 1.0; lo = 0.0
        P = np.flatnonzero(p > 0); M = np.flatnonzero(m > 0)
        for (hi, d) in bands:
            if lo >= U: break
            hi = min(hi, U)
            for sgn in (1, -1):
                u = sgn*np.arange(lo + d/2, hi, d); au = np.maximum(np.abs(u) - d/2, 1e-9)
                up = np.zeros_like(u); low = np.zeros_like(u)
                for j in P:
                    lj = np.minimum(self.lam1[j], self.lamt[j]/au**2); up += p[j]*(np.abs(self.fam[j].vhat(u + 0j)) + lj*d/2)**2
                for j in M:
                    lj = np.minimum(self.lam1[j], self.lamt[j]/au**2); low += m[j]*np.maximum(np.abs(self.fam[j].vhat(u + 0j)) - lj*d/2, 0)**2
                r = np.where(low > 0, up/np.where(low > 0, low, 1), np.where(up > 0, np.inf, 0.0))
                scale = max(scale, float(np.max(r)))
            lo = hi
        return scale
    def _evaluate(self, p, m, Kp):
        """verify and scale; return certificate dict for a = p - s m"""
        s = self.verify(p, m)
        if not np.isfinite(s): return None
        m = m*s*(1 + 1e-12); a = p - m; TE = self.T + self.E
        u0_, h0_ = self._target
        fpD = float(sum(abs(a[j])*self.fam[j].K_err(np.array([u0_]), np.array([h0_]))[0] for j in np.flatnonzero(a != 0)))   # rigorous rounding bound for D_a
        D = float(a @ Kp) + fpD; Marg = float(a @ self.W - np.abs(a) @ TE); sa = float(np.sum(np.abs(a)))
        return dict(feasible=True, excluded=bool(D < Marg), D=D, Marg=Marg, slack=float(Marg - D), slack_norm=float((Marg - D)/sa), scale=float(s),
                    n_active=int(np.sum(a != 0)), sum_abs_a=sa, n_pos=int(np.sum(a > 0)),
                    active=[(self.lab[j], float(a[j]), float(self.W[j]), float(Kp[j])) for j in np.flatnonzero(a != 0)], a=[float(x) for x in a],
                    tails=float(np.abs(a) @ self.T), errs=float(np.abs(a) @ self.E) + fpD)
    def certify(self, u0, h0, verbose=False):
        self._target = (u0, h0)
        r = self.lp(u0, h0)
        if r is None: return dict(u0=u0, h0=h0, feasible=False)
        p, m, phi_lp, Kp = r
        base = dict(u0=float(u0), h0=float(h0), y0=float(h0*self.Lc), phi_lp=phi_lp)
        if phi_lp >= 0:
            return dict(base, feasible=True, excluded=False, D=None, Marg=None, slack=None)
        # clean tiny entries, then two candidates: the full solution (scaled) and the pure negative part (no domination needed)
        p[p < 1e-6*max(p.max(), m.max())] = 0; m[m < 1e-6*max(p.max(), m.max())] = 0
        cands = [self._evaluate(p, m, Kp)]
        if m.any(): cands.append(self._evaluate(np.zeros_like(p), m/m.sum(), Kp))
        cands = [c for c in cands if c is not None]
        if not cands: return dict(base, feasible=False)
        best = max(cands, key=lambda c: c['slack_norm'])
        out = dict(base, **best)
        if verbose: print({k: v for k, v in out.items() if k not in ('a', 'active')}, flush=True)
        return out
    def threshold(self, ys=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0), u0=0.0):
        """smallest y on the grid at which (u0, y/Lc) is certified excluded; returns (ystar, certificate, all)"""
        allr = []
        for y in ys:
            r = self.certify(u0, y/self.Lc); allr.append(r)
            if r.get('excluded'): return y, r, allr
        return None, None, allr
