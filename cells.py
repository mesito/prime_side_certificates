"""cells.py -- certified cell verifications used by the certificate generators and by the independent verifier.

All functions bound EXACT quantities of the kernels defined by their stored parameters (a, b, hv, L), using
  * the Fourier/Lipschitz constants of Lemmas 2.2, 5.1, 5.2 (wdcert.TestFn: T1, D2t, D3t, N1s, T1s, D2s, ... -- certified upper bounds),
  * the absolute floating-point bounds vhat_err, K_err of Section 8.5 (hypothesis (F)),
  * the symmetry k_v(-u) = k_v(u), D_a(-u,h') = D_a(u,h') of real kernels (exact values), so only u >= 0 is checked.
"""
import numpy as np
from wdcert import U_RND, ETA, gam, up


# ------------------------------------------------------------------------------------------------------------------
# on-line domination  sum_j a_j k_j(u) <= 0  on [-U, U]   (Lemma 5.1, adaptive bisection)
# ------------------------------------------------------------------------------------------------------------------
class OnlineConsts:
    def __init__(self, fam):
        self.T1 = np.array([v.T1(0.0) for v in fam]); self.D2t = np.array([v.D2t(0.0) for v in fam]); self.D3t = np.array([v.D3t(0.0) for v in fam])


def verify_online(fam, a, U, consts=None, d0=1e-2, rmin=2.5e-7, max_cells=4_000_000):
    """Certify sum_j p_j k_j(u) <= s * sum_j m_j k_j(u) on [0, U] (hence on [-U, U]) for p = a^+, m = a^-.
    Returns (s, info): s >= 1 is the smallest factor this partition certifies (s = 1 means a itself is certified);
    s = inf if some cell has no lower bound for the negative side.  For a cell of radius r centred at uc,
    | |vhat(u)| - |fl vhat(uc)| | <= vhat_err(uc) + ETA |fl vhat(uc)| + r lambda,  lambda = min(T1, D2t/au^2, D3t/au^3), au = uc - r."""
    act = np.flatnonzero(a != 0); P = [j for j in act if a[j] > 0]; M = [j for j in act if a[j] < 0]
    if consts is None: consts = OnlineConsts(fam)
    nJ = len(act); fac = 1 + gam(3*nJ + 10)
    uc = np.arange(d0/2, U, d0); r = np.full(uc.shape, d0/2)
    uc = uc[uc - r < U]
    s = 1.0; ncells = 0; nleaf = 0; worst_u = None
    while len(uc):
        ncells += len(uc)
        if ncells > max_cells: return np.inf, dict(cells=ncells, reason='too many cells')
        au = np.maximum(uc - r, 0.0)
        with np.errstate(divide='ignore'):
            inv2 = np.where(au > 0, 1/np.maximum(au, 1e-300)**2, np.inf); inv3 = np.where(au > 0, 1/np.maximum(au, 1e-300)**3, np.inf)
        UPv = np.zeros(uc.shape); LOWv = np.zeros(uc.shape)
        for j in act:
            v = fam[j]; V = np.abs(v.vhat(uc + 0j)); dV = v.vhat_err(uc + 0j) + ETA*V
            lam = np.minimum(consts.T1[j], np.minimum(consts.D2t[j]*inv2, consts.D3t[j]*inv3))
            if a[j] > 0: UPv += a[j]*(V + dV + lam*r)**2
            else:        LOWv += (-a[j])*np.maximum(V - dV - lam*r, 0.0)**2
        UPv *= fac; LOWv /= fac
        ok = UPv <= LOWv
        bad = ~ok
        if not bad.any(): break
        ub, rb = uc[bad], r[bad]
        leaf = rb <= rmin
        if leaf.any():
            nleaf += int(leaf.sum())
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = np.where(LOWv[bad][leaf] > 0, UPv[bad][leaf]/np.where(LOWv[bad][leaf] > 0, LOWv[bad][leaf], 1), np.inf)
            k = int(np.argmax(ratio));
            if ratio[k] > s: s = float(ratio[k]); worst_u = float(ub[leaf][k])
        ub, rb = ub[~leaf], rb[~leaf]
        uc = np.concatenate([ub - rb/2, ub + rb/2]); r = np.concatenate([rb/2, rb/2])
    return s, dict(cells=ncells, unresolved_leaves=nleaf, worst_u=worst_u)


# ------------------------------------------------------------------------------------------------------------------
# off-line constants at depth h1 and Lipschitz bounds of K_j (Lemma 5.2)
# ------------------------------------------------------------------------------------------------------------------
class StripConsts:
    def __init__(self, fam, idx, H):
        self.H = H; self.idx = list(idx)
        g = lambda f: {j: f(fam[j]) for j in self.idx}
        self.N1 = g(lambda v: v.N1s(H)); self.T1 = g(lambda v: v.T1s(H))
        self.D2 = g(lambda v: v.D2s(H)); self.D2t = g(lambda v: v.D2ts(H))
        self.D3 = g(lambda v: v.D3s(H)); self.D3t = g(lambda v: v.D3ts(H))
    def grad(self, j, au):
        """bound for |grad K_j| on {|u| >= au, |h'| <= H}:  2 min(T1, D2t/au^2, D3t/au^3) min(N1, D2/au^2, D3/au^3)"""
        au = np.asarray(au, dtype=float)
        with np.errstate(divide='ignore'):
            i2 = np.where(au > 0, 1/np.maximum(au, 1e-300)**2, np.inf); i3 = np.where(au > 0, 1/np.maximum(au, 1e-300)**3, np.inf)
        return up(2*np.minimum(self.T1[j], np.minimum(self.D2t[j]*i2, self.D3t[j]*i3))*np.minimum(self.N1[j], np.minimum(self.D2[j]*i2, self.D3[j]*i3)), 6)
    def ringK(self, j, U1):
        """sup |2 K_j| on U1 <= |u|, |h'| <= H  (|vhat| <= min(D2/u^2, D3/|u|^3) on both factors)"""
        return up(2*min(self.D2[j]/U1**2, self.D3[j]/U1**3)**2, 4)


def D_eval(fam, a, u, h):
    """computed D_a(u,h) and a certified bound for |computed - exact| (K_err of each kernel + summation)"""
    act = np.flatnonzero(a != 0); u = np.asarray(u, dtype=float); h = np.asarray(h, dtype=float)
    D = np.zeros(np.broadcast(u, h).shape); E = np.zeros(D.shape); S = np.zeros(D.shape)
    for j in act:
        K2 = 2*fam[j].K(u, h); D += a[j]*K2; E += abs(a[j])*fam[j].K_err(u, h); S += np.abs(a[j]*K2)
    E = up(E*(1 + U_RND) + gam(len(act) + 2)*S, 6)
    return D, E


def verify_strip_boundary(fam, a, sc, U1, h1, d0=1e-3, rmin=5e-6):
    """Lemma 5.3: D_a <= 0 on the top edge {h' = h1, 0 <= u <= U1} and the side {u = U1, 0 < h' <= h1} (symmetry in u).
    Adaptive cells; returns the largest certified cell value (must be <= 0) and the number of cells."""
    act = np.flatnonzero(a != 0); worst = -np.inf; ncells = 0
    def run(uc, hc, r, side):
        nonlocal worst, ncells
        while len(uc):
            ncells += len(uc)
            D, E = D_eval(fam, a, uc, hc)
            au = np.maximum(np.abs(uc) - (r if not side else 0.0), 0.0)
            Lip = sum(2*abs(a[j])*sc.grad(j, au) for j in act)
            val = up(D + Lip*r + E, 4) if False else D + up(Lip*r, 3) + E + gam(4)*np.abs(D)
            bad = val > 0
            done = ~bad | (r <= rmin)
            if done.any(): worst = max(worst, float(np.max(val[done])))
            keep = bad & (r > rmin)
            if not keep.any(): break
            uk, hk, rk = uc[keep], hc[keep], r[keep]
            if side: uc, hc = np.concatenate([uk, uk]), np.concatenate([hk - rk/2, hk + rk/2])
            else:    uc, hc = np.concatenate([uk - rk/2, uk + rk/2]), np.concatenate([hk, hk])
            r = np.concatenate([rk/2, rk/2])
    uc = np.arange(d0/2, U1, d0); run(uc, np.full(uc.shape, h1), np.full(uc.shape, d0/2), side=False)
    hc = np.arange(d0/2, h1, d0); run(np.full(hc.shape, U1), hc, np.full(hc.shape, d0/2), side=True)
    return worst, ncells


def depth_coverage(fam, a, Marg, cap, h0, hmax=0.5, d0=1e-3, rmin=1e-5, block=0.01):
    """certified set of depths h in (0, hmax] at u = 0 with D_a(0,h) + Cap_a < Marg_a (cells with the Lipschitz constant
    |d/dh D_a| <= 4 sum |a_j| T1s(H) N1s(H), H the upper end of the 0.01-block of the cell).  Returns the maximal
    certified interval containing h0 (or None) as [lo, hi]."""
    act = np.flatnonzero(a != 0)
    lipblk = {}
    def lip(hc, r):
        H = np.minimum(np.ceil((hc + r)/block)*block, hmax + block)
        out = np.zeros(hc.shape)
        for Hb in np.unique(H):
            if Hb not in lipblk: lipblk[Hb] = up(4*sum(abs(a[j])*fam[j].T1s(Hb)*fam[j].N1s(Hb) for j in act), 6)
            out[H == Hb] = lipblk[Hb]
        return out
    good = []                       # list of certified intervals
    hc = np.arange(d0/2, hmax, d0); r = np.full(hc.shape, d0/2)
    while len(hc):
        D, E = D_eval(fam, a, np.zeros(hc.shape), hc)
        val = D + up(lip(hc, r)*r, 3) + E + cap + gam(4)*(np.abs(D) + cap)
        ok = val < Marg - gam(4)*abs(Marg)
        for h_, r_ in zip(hc[ok], r[ok]): good.append((h_ - r_, h_ + r_))
        keep = ~ok & (r > rmin)
        hk, rk = hc[keep], r[keep]
        hc = np.concatenate([hk - rk/2, hk + rk/2]); r = np.concatenate([rk/2, rk/2])
    if not good: return None
    good.sort(); merged = [list(good[0])]
    for lo, hi in good[1:]:
        if lo <= merged[-1][1] + 1e-15: merged[-1][1] = max(merged[-1][1], hi)
        else: merged.append([lo, hi])
    for lo, hi in merged:
        if lo <= h0 <= hi: return [float(lo), float(min(hi, hmax))]
    return None


def kerr_uniform(v, umax, hmax):
    """uniform bound of K_err(u,h') over |u| <= umax, 0 <= h' <= hmax (for the region computation): |vhat| <= N1s(hmax),
    and vhat_err bounded termwise with |q| <= |c_k| + umax + hmax, |Re q| <= |Re c_k| + hmax."""
    from wdcert import ETA_C, DIV_C
    L = v.L; r = 1.01*(ETA_C + DIV_C + 2*U_RND); tot = 0.0; S = 0.0
    for k in range(len(v.c)):
        aq = abs(v.c[k]) + umax + hmax; dq = gam(3)*aq*1.001 + v.dc[k]
        B = (L*L/4)*np.exp((abs(v.c[k].real) + hmax + dq)*L/2); Ek = L*np.exp((abs(v.c[k].real) + hmax)*L/2)
        kap = abs(v.coef[k]); tot += kap*(1 + U_RND)*(dq*B + r*Ek/(1 - r)) + U_RND*kap*Ek; S += kap*Ek
    d = up(tot + (np.sqrt(2)*gam(7) + U_RND)*S, 6); N = v.N1s(hmax)
    return up(2*(2*N*d + d*d + gam(2)*N*N), 8)
