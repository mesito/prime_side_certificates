"""cells.py -- certified cell verifications used by the certificate generators and by the LP-independent verifier.

Cells are closed intervals [lo, hi] with EXACT double endpoints.  Initial partitions use dyadic steps 2^-k, so that
lo = i 2^-k and hi = (i+1) 2^-k are exact and consecutive cells share their endpoint; a failing cell is bisected at
m = fl((lo+hi)/2) into [lo, m] and [m, hi], which again share m.  A cell is evaluated at its midpoint m with the radius
rad = max(hi - m, m - lo) rounded up (np.nextafter), so every point of the cell is within rad of m, and the union of the
cells is exactly the interval to be covered: there are no gaps, and no merging tolerance is used anywhere.

All functions bound EXACT quantities of the kernels defined by their stored parameters (a, b, hv, L), using
  * the Fourier/Lipschitz constants of Lemmas 2.2, 5.1, 5.2 (wdcert.TestFn: T1, D2t, D3t, N1s, T1s, D2s, ... -- certified upper bounds),
  * the absolute floating-point bounds vhat_err, K_err of Section 8.5 (hypothesis (F)),
  * the symmetry k_v(-u) = k_v(u), D_a(-u,h') = D_a(u,h') of real kernels (exact values), so only u >= 0 is checked.
"""
import numpy as np
from wdcert import U_RND, ETA, gam, up, nsum, small_q_err, exp_ops

def _mid_rad(lo, hi):
    m = 0.5*(lo + hi)
    rad = np.nextafter(np.maximum(hi - m, m - lo), np.inf)
    return m, rad

def dyadic_cells(a, b, k):
    """cells [i 2^-k, (i+1) 2^-k] covering [a, b] (a = 0 or a multiple of 2^-k), the last one clipped to b if b is not dyadic"""
    d = 2.0**-k; i0 = int(np.floor(a/d)); i1 = int(np.ceil(b/d))
    lo = np.arange(i0, i1)*d; hi = np.minimum((np.arange(i0, i1) + 1)*d, b)
    assert lo[0] <= a and hi[-1] >= b and np.all(lo[1:] == hi[:-1]), 'cells do not tile the interval'
    return lo, hi


# ------------------------------------------------------------------------------------------------------------------
# on-line domination  sum_j a_j k_j(u) <= 0  on [-U, U]   (Lemma 5.1, adaptive bisection)
# ------------------------------------------------------------------------------------------------------------------
class OnlineConsts:
    def __init__(self, fam):
        self.T1 = {j: v.T1(0.0) for j, v in enumerate(fam)}; self.D2t = {j: v.D2t(0.0) for j, v in enumerate(fam)}; self.D3t = {j: v.D3t(0.0) for j, v in enumerate(fam)}


def verify_online(fam, a, U, consts=None, k0=7, kmin=21, max_cells=4_000_000):
    """Certify sum_j p_j k_j(u) <= s * sum_j m_j k_j(u) on [0, U] (hence on [-U, U]) for p = a^+, m = a^-.
    Returns (s, info): s >= 1 is the smallest factor this partition certifies (s = 1 means a itself is certified);
    s = inf if some cell has no lower bound for the negative side.  For a cell [lo, hi] with midpoint m and radius rad,
    | |vhat(u)| - |fl vhat(m)| | <= vhat_err(m) + ETA |fl vhat(m)| + rad lambda,  lambda = min(T1, D2t/lo^2, D3t/lo^3)
    (Lemma 5.1; the D3t term needs the hypotheses of Lemma 2.2, which hold for every kernel of the dictionary)."""
    act = np.flatnonzero(a != 0)
    if consts is None: consts = OnlineConsts(fam)
    nJ = len(act); fac = 1 + gam(3*nJ + 10); wmin = 2.0**-kmin
    lo, hi = dyadic_cells(0.0, U, k0)
    s = 1.0; ncells = 0; nleaf = 0; worst_u = None
    while len(lo):
        ncells += len(lo)
        if ncells > max_cells: return np.inf, dict(cells=ncells, reason='too many cells')
        m, rad = _mid_rad(lo, hi); au = lo
        with np.errstate(divide='ignore'):
            inv2 = np.where(au > 0, 1/np.maximum(au, 1e-300)**2, np.inf); inv3 = np.where(au > 0, 1/np.maximum(au, 1e-300)**3, np.inf)
        UPv = np.zeros(lo.shape); LOWv = np.zeros(lo.shape)
        for j in act:
            v = fam[j]; V = np.abs(v.vhat(m + 0j)); dV = up(v.vhat_err(m + 0j) + ETA*V, 8)       # ||vhat(m)| - V| <= dV
            lam = up(np.minimum(consts.T1[j], np.minimum(consts.D2t[j]*inv2, consts.D3t[j]*inv3)), 8)   # inv2, inv3 rounded
            lr = np.nextafter(lam*rad, np.inf)                                                # >= lambda * radius
            if a[j] > 0: UPv += a[j]*(V + dV + lr)**2                                          # sums of non-negative terms: covered by fac
            else:
                # lower value V - dV - lambda*rad: a difference, so a relative factor does not cover its rounding
                # (V = 1, dV = 9*2^-54, lambda*rad = 1 - 5u: the rounded difference is u instead of u/2); both
                # subtractions are rounded downward, so lowj <= V - dV - lr exactly, and the square of the non-negative
                # part, its product with the weight and the sum carry relative errors only (covered by fac)
                lowj = np.nextafter(np.nextafter(V - dV, -np.inf) - lr, -np.inf)
                LOWv += (-a[j])*np.maximum(lowj, 0.0)**2
        UPv *= fac; LOWv /= fac
        bad = ~(UPv <= LOWv) | ~np.isfinite(UPv) | ~np.isfinite(LOWv)
        if not bad.any(): break
        lb, hb, mb = lo[bad], hi[bad], m[bad]
        leaf = (hb - lb) <= wmin
        if leaf.any():
            nleaf += int(leaf.sum())
            with np.errstate(divide='ignore', invalid='ignore'):
                lw = LOWv[bad][leaf]; uw = UPv[bad][leaf]; fin = np.isfinite(lw) & np.isfinite(uw) & (lw > 0)
                ratio = np.where(fin, uw/np.where(fin, lw, 1), np.inf)
            k = int(np.argmax(ratio))
            if ratio[k] > s: s = float(ratio[k]); worst_u = float(mb[leaf][k])
        lb, hb, mb = lb[~leaf], hb[~leaf], mb[~leaf]
        lo = np.concatenate([lb, mb]); hi = np.concatenate([mb, hb])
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
    nJ = nsum(len(act), 3)                                               # E and S: sums of len(act) non-negative terms
    E = up(up(E, nJ)*(1 + U_RND) + gam(len(act) + 2)*up(S, nJ), 6)
    return D, E


def verify_strip_boundary(fam, a, sc, U1, h1, k0=10, kmin=17):
    """Lemma 5.3 with the symmetry in u: D_a <= 0 on the top edge {h' = h1, 0 <= u <= U1} and on the side
    {u = U1, 0 <= h' <= h1}.  Adaptive cells with exact endpoints; returns the largest certified cell value (must be <= 0)."""
    act = np.flatnonzero(a != 0); worst = -np.inf; ncells = 0; wmin = 2.0**-kmin
    def run(lo, hi, side):
        nonlocal worst, ncells
        while len(lo):
            ncells += len(lo)
            m, rad = _mid_rad(lo, hi)
            if side: uc, hc, au = np.full(m.shape, U1), m, np.full(m.shape, U1)
            else:    uc, hc, au = m, np.full(m.shape, h1), lo
            D, E = D_eval(fam, a, uc, hc)
            Lip = up(sum(2*abs(a[j])*sc.grad(j, au) for j in act), nsum(len(act), 2))
            lr = up(Lip*rad, 3)
            val = D + lr + E + gam(4)*(np.abs(D) + lr + E)
            val = np.where(np.isfinite(val), val, np.inf)                 # a non-finite value is never accepted
            bad = ~(val <= 0); leaf = (hi - lo) <= wmin
            done = ~bad | leaf
            if done.any(): worst = max(worst, float(np.max(val[done])))
            keep = bad & ~leaf
            if not keep.any(): break
            lk, hk, mk = lo[keep], hi[keep], m[keep]
            lo = np.concatenate([lk, mk]); hi = np.concatenate([mk, hk])
    run(*dyadic_cells(0.0, U1, k0), side=False)
    run(*dyadic_cells(0.0, h1, k0), side=True)
    return worst, ncells


def depth_coverage(fam, a, Marg, cap, h0, hmax=0.5, k0=10, kmin=17, kblock=6):
    """certified set of depths h in [0, hmax] at u = 0 with D_a(0,h) + Cap_a < Marg_a (cells with exact endpoints and the
    Lipschitz constant |d/dh D_a| <= 4 sum |a_j| T1s(H) N1s(H), H = the upper end of the dyadic block of width 2^-kblock
    containing the cell).  Returns the maximal certified interval [lo, hi] containing h0 (or None); adjacent certified
    cells are merged only when they share an endpoint exactly."""
    act = np.flatnonzero(a != 0); wmin = 2.0**-kmin; B = 2.0**-kblock
    lipblk = {}
    def lip(hi):
        H = np.ceil(hi/B)*B                                  # exact dyadic, >= hi
        out = np.zeros(hi.shape)
        for Hb in np.unique(H):
            if Hb not in lipblk: lipblk[Hb] = up(4*sum(abs(a[j])*fam[j].T1s(Hb)*fam[j].N1s(Hb) for j in act), nsum(len(act), 4))
            out[H == Hb] = lipblk[Hb]
        return out
    good = []
    lo, hi = dyadic_cells(0.0, hmax, k0)
    while len(lo):
        m, rad = _mid_rad(lo, hi)
        D, E = D_eval(fam, a, np.zeros(m.shape), m)
        lr = up(lip(hi)*rad, 3)
        val = D + lr + E + cap + gam(5)*(np.abs(D) + lr + E + cap)
        ok = np.isfinite(val) & (val < Marg - gam(4)*abs(Marg))
        good += list(zip(lo[ok], hi[ok]))
        keep = ~ok & ((hi - lo) > wmin)
        lk, hk, mk = lo[keep], hi[keep], m[keep]
        lo = np.concatenate([lk, mk]); hi = np.concatenate([mk, hk])
    if not good: return None
    good.sort(); merged = [list(good[0])]
    for l_, h_ in good[1:]:
        if l_ <= merged[-1][1]: merged[-1][1] = max(merged[-1][1], h_)       # exact adjacency or overlap only
        else: merged.append([l_, h_])
    for l_, h_ in merged:
        if l_ <= h0 <= h_: return [float(l_), float(h_)]
    return None


def kerr_uniform(v, umax, hmax):
    """uniform bound of K_err(u,h') over |u| <= umax, 0 <= h' <= hmax (for the region computation): |vhat| <= N1s(hmax),
    and vhat_err bounded termwise with |q| <= |c_k| + umax + hmax, |Re q| <= |Re c_k| + hmax, including the small-|q| case."""
    from wdcert import ETA_C, DIV_C
    L = v.L; r = 1.01*(ETA_C + DIV_C + 2*U_RND); tot = 0.0; S = 0.0; X = 0.0
    for k in range(len(v.c)):
        aq = abs(v.c[k]) + umax + hmax; dq = gam(3)*aq*1.001 + v.dc[k]
        xB = (abs(v.c[k].real) + hmax + dq)*L/2; X = max(X, xB)
        B = (L*L/4)*np.exp(xB); Ek = L*np.exp((abs(v.c[k].real) + hmax)*L/2)
        sq = small_q_err(1e-12 + gam(3)*1e-12*1.001 + v.dc[k], L)       # the code returns L = E(0) where |q~| < 1e-12
        kap = abs(v.coef[k]); tot += kap*(1 + U_RND)*(dq*B + r*Ek/(1 - r) + sq) + U_RND*kap*Ek; S += kap*Ek
    d = up(tot + (np.sqrt(2)*gam(7) + U_RND)*S, nsum(len(v.c) + 1, 14 + exp_ops(X))); N = v.N1s(hmax)
    return up(2*(2*N*d + d*d + gam(2)*N*N), 8)
