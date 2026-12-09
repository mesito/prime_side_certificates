#!/usr/bin/env python3
"""arb_verify.py -- verifier of the certificates in ball arithmetic (Arb via python-flint).  It does not use hypothesis
(F): every analytic quantity (Fourier transforms, autocorrelations, norms, Lipschitz constants, Psi, tails, margins,
the cell inequalities of Lemmas 5.1-5.3) is an Arb enclosure.  The only floating-point input is the prime measure of
ieee_measure.py, computed with the IEEE-754 basic operations and Arb anchors; its error constants are re-derived here.
Independent of wdcert.py, cells.py, ddphase.py, certify2.py and verify_cert.py.

Prime side.  With the measure M_b on x_b = b dx (dx = 2^-16) and a kernel of support L_v, B = ceil(L_v/dx):
    sum_b M_b g_v(x_b) = Re sum_{k,l} kappa_k kappa_l T_kl,
    T_kl = [e^{sL/2} mu(-c_l) - e^{-sL/2} mu(c_k)]/s   (s = c_k + c_l != 0),   T_kl = L mu(-c_l) - dx mu1(-c_l)   (s = 0),
    mu(beta) = sum_{b<B} M_b z^b,  mu1(beta) = sum_{b<B} b M_b z^b,  z = e^{beta dx},
evaluated as polynomials in z (blocks of 4096 coefficients, Horner over the blocks).  W_v = -2 sum_b M_b g_v(x_b)
+ Psi(g0)||v||^2 (+ the pole term 0), with the error bounds of the paper (interpolation, positions, weights and phases,
binning; Lemma 8.1; pole bound)."""
import sys, os, json, time, hashlib, glob
from fractions import Fraction
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flint import arb, acb, arb_poly, ctx
from arb_kernel import AKernel, max_arb, PI

ctx.prec = 128
HERE = os.path.dirname(os.path.abspath(__file__))
F = float.fromhex
U_ = arb(2)**-53
DX = arb(2)**-16
BS = 4096
ZC_BW = (arb('0.10076'), arb('0.24460'), arb('8.08344'))      # Bellotti-Wong zero counting, all T >= e

def gam(n): n = arb(n); return n*U_/(1 - n*U_)
def up(x): return arb(x).upper()
def lo(x): return arb(x).lower()
def min_arb(*xs):
    m = xs[0]
    for x in xs[1:]:
        if x < m: m = x
    return m
def E_max(T): A, B, C = ZC_BW; T = arb(T); return A*T.log() + B*T.log().log() + C

# ---------------------------------------------------------------- measures
class Measure:
    def __init__(self, ds, key, g0, Lneed):
        base = os.path.join(HERE, 'data_arb', f'ieee_measure_{ds}_{key}')
        self.meta = json.load(open(base + '.json')); self.M = np.load(base + '_M.npy'); self.A = np.load(base + '_A.npy')
        assert hashlib.sha256(self.M.tobytes()).hexdigest() == self.meta['sha256_M'], 'measure M: SHA-256 differs'
        assert hashlib.sha256(self.A.tobytes()).hexdigest() == self.meta['sha256_A'], 'measure A: SHA-256 differs'
        assert F(self.meta['g0']) == g0 and F(self.meta['Lmax']) >= Lneed and F(self.meta['dx']) == 2.0**-16
        self.g0 = g0; self.Lmax = arb(F(self.meta['Lmax']))
        self.nchunks = self.meta['nchunks']
        # proved constants (ieee_measure.py docstring; Section 8.1 for the phase)
        u = U_
        self.eps_x = 1.02*u*self.Lmax + arb('1e-28')
        self.eps_w = 3.1*u
        r = arb(self.meta['r_block'])
        self.eps_c = 1.01*(6*PI*u + 24*u*u*arb(g0)*r) + arb('1e-20') + 30*u
        Nmax = 2*DX*(self.Lmax + 2*DX).exp() + 2
        self.Kbin = int(Nmax.upper().floor().unique_fmpz()) + self.nchunks + 3
        self._P = {}; self._Q = {}; self._S = {}
    def _block(self, j, B):
        """block polynomials P_j(z) = sum_i M z^i, Q_j(z) = sum_i i M z^i over b in [j BS, min((j+1) BS, B))"""
        e = min((j + 1)*BS, B); full = (e == (j + 1)*BS)
        if full and j in self._P: return self._P[j], self._Q[j]
        seg = self.M[j*BS:e]
        P = arb_poly(seg.tolist()); Q = arb_poly([arb(float(x))*i for i, x in enumerate(seg)])
        if full: self._P[j], self._Q[j] = P, Q
        return P, Q
    def mu(self, beta, B):
        """(mu, mu1) = (sum_{b<B} M_b z^b, sum_{b<B} b M_b z^b), z = e^{beta dx}"""
        z = (beta*DX).exp(); zB = z**BS; nb = (B + BS - 1)//BS
        a0 = acb(0); a1 = acb(0)
        for j in range(nb - 1, -1, -1):
            P, Q = self._block(j, B); p = P(z); q = Q(z)
            a0 = a0*zB + p; a1 = a1*zB + (j*BS)*p + q
        return a0, a1
    def S_w(self, B):
        """upper bound of sum w_n (exact and computed weights) over the n that touch a node b <= B + 1"""
        if B not in self._S:
            s = float(np.sum(self.A[:B + 2]))
            Sx = arb(s)/(1 - gam(B + 3))                                  # exact sum of the A_b (non-negative terms)
            self._S[B] = up(Sx/((1 - gam(self.Kbin + 1))*(1 - self.eps_w)))
        return self._S[B]

# ---------------------------------------------------------------- kernels and centre data
_KER = {}
def kernel(params):
    key = tuple(params)
    if key not in _KER: _KER[key] = AKernel(*[F(x) for x in params])
    return _KER[key]

def W_kernel(ak, meas, g0, U):
    """(W ball, Err (W radius + arch + pole + measure errors), Tail) for one kernel at one centre"""
    key = ('W', meas.meta['dataset'], meas.meta['key'], float(U))
    if key in ak._cache: return ak._cache[key]
    Lv = float(ak.L.mid()); B = int(np.ceil(Lv*65536.0))                  # nodes x_b < L_v (exact: L_v * 2^16 is a double)
    mus = {}
    def mu(sig, eps):
        if eps < 0: m0, m1 = mu(sig, -eps); return m0.conjugate(), m1.conjugate()
        if (sig, eps) not in mus: mus[(sig, eps)] = meas.mu(acb(sig*ak.hv, eps*ak.theta), B)
        return mus[(sig, eps)]
    L = ak.L; tot = acb(0)
    for k in range(ak.K):
        for l in range(ak.K):
            kk = ak.kap[k]*ak.kap[l]
            m_l0, m_l1 = mu(-ak.sig[l], -ak.eps[l])                          # mu(-c_l)
            if ak.s_is_zero(k, l):
                T = L*m_l0 - DX*m_l1
            else:
                s = ak.c[k] + ak.c[l]; m_k0, _ = mu(ak.sig[k], ak.eps[k])   # mu(c_k)
                T = ((s*L/2).exp()*m_l0 - (-s*L/2).exp()*m_k0)/s
            tot += kk*T
    WP = -2*tot.real
    n2 = ak.norm2(); d2 = ak.dnorm2(); n2u = up(n2); d2u = up(d2)
    Sw = meas.S_w(B)
    e_meas = up(2*Sw*(DX*DX/8*d2u + (n2u*d2u).sqrt()*meas.eps_x)
                + 2*Sw*n2u*(meas.eps_w + meas.eps_c*(1 + meas.eps_w) + gam(meas.Kbin)*(1 + meas.eps_c)*(1 + meas.eps_w)))
    g0a = arb(g0)
    Psi = acb(arb('0.25'), g0a/2).digamma().real - PI.log()
    WA = Psi*n2
    D20 = ak.cached('D2', lambda h, N: ak.D2(h, N), 0.0, 512)
    e_arch = up(6/g0a*(n2u*d2u).sqrt() + 20*D20*D20/(PI*g0a*g0a))
    Dp = ak.cached('D2', lambda h, N: ak.D2(h, N), 0.5, 512); Dm = ak.cached('D2', lambda h, N: ak.D2(h, N), -0.5, 512)
    e_pole = up(2*Dp*Dm/g0a**4)
    W = WP + WA
    Err = up(W.rad() + e_arch + e_pole + e_meas)
    Tail = tail_bound(ak, g0, U)
    out = (W, Err, Tail, dict(prime=float(WP.mid()), arch=float(WA.mid()), err_meas=float(e_meas), err_arch=float(e_arch), err_pole=float(e_pole), Sw=float(Sw)))
    ak._cache[key] = out
    return out

def tail_bound(ak, g0, U, hmax=0.5):
    """Lemma 4.1 (all zeros with |gamma - g0| > U, depth <= hmax), Bellotti-Wong zero counting"""
    C = ak.Cv(hmax); g0 = arb(g0); U = arb(U)
    B = lambda u: C*C/u**4
    dens = ((g0 + U)/(2*PI)).log()/(2*PI); Sm = E_max(g0 + U); dS = arb('0.3')
    main = 2*(dens*C*C/(3*U**3) + C*C/(2*PI*g0*2*U*U))
    Sterm = 2*Sm*2*B(U) + dS*4*C*C/(3*g0*U**3)
    far = 16*C*C*(g0/2).log()/g0**3 + (32*C*C/(27*g0**3))*((arb('1.5')*g0).log()/3 + arb(1)/9)
    return up(main + Sterm + far)

def D_point(aks, a, u, h):
    s = arb(0)
    for ak, w in zip(aks, a): s += w*ak.Kv(u, h)
    return 2*s

# ---------------------------------------------------------------- Lemma 5.1: domination on the line
def online(aks, a, U, k0=7, kmin=21):
    T1 = [ak.cached('T1', lambda h, N: ak.T1(h, N), 0.0, 512) for ak in aks]
    D2t = [ak.cached('D2t', lambda h, N: ak.D2t(h, N), 0.0, 512) for ak in aks]
    D3t = [ak.cached('D3t', lambda h, N: ak.D3t(h, N), 0.0, 512) for ak in aks]
    stack = [(arb(i)*arb(2)**-k0, arb(i + 1)*arb(2)**-k0) for i in range(int(U*2**k0))]
    wmin = arb(2)**-kmin; ncells = 0
    while stack:
        l, h = stack.pop(); ncells += 1
        m = (l + h)/2; rad = (h - l)/2
        UPv = arb(0); LOWv = arb(0)
        for ak, w, t1, d2, d3 in zip(aks, a, T1, D2t, D3t):
            lam = t1 if l == 0 else min_arb(t1, up(d2/(l*l)), up(d3/(l*l*l)))
            V = abs(ak.vhat(acb(m)))
            if w > 0: UPv += w*(V + rad*lam)**2
            else:
                lv = V.lower() - up(rad*lam)
                if lv > 0: LOWv += (-w)*lo(lv*lv)
        if not ((UPv - LOWv).upper() <= 0):
            if (h - l) <= wmin: return False, ncells
            stack += [(l, m), (m, h)]
    return True, ncells

# ---------------------------------------------------------------- Lemmas 5.2-5.3: sub-strip boundary, capacity, depths
def grad(ak, au, H):
    T1s, N1s = ak.T1s(H), ak.N1s(H); D2s, D2ts, D3s, D3ts = ak.D2s(H), ak.D2ts(H), ak.D3s(H), ak.D3ts(H)
    if au == 0: return up(2*T1s*N1s)
    return up(2*min_arb(T1s, up(D2ts/au**2), up(D3ts/au**3))*min_arb(N1s, up(D2s/au**2), up(D3s/au**3)))

def strip_boundary(aks, a, U1, h1, k0=10, kmin=17):
    worst = None; ncells = 0; wmin = arb(2)**-kmin
    for side in (False, True):
        top = arb(U1) if not side else arb(h1); n0 = int(np.ceil(float(top.mid())*2**k0))
        stack = []
        for i in range(n0):
            l = arb(i)*arb(2)**-k0; h = min_arb(arb(i + 1)*arb(2)**-k0, top); stack.append((l, h))
        while stack:
            l, h = stack.pop(); ncells += 1; m = (l + h)/2; rad = (h - l)/2
            if side: uc, hc, au = arb(U1), m, arb(U1)
            else:    uc, hc, au = m, arb(h1), l
            Lip = arb(0)
            for ak, w in zip(aks, a): Lip += 2*abs(w)*grad(ak, au, h1)
            val = up(D_point(aks, a, uc, hc) + Lip*rad)
            if val <= 0 or (h - l) <= wmin:
                worst = val if worst is None else max_arb(worst, val)
            else: stack += [(l, m), (m, h)]
    return worst, ncells

def coverage(aks, a, Mg, cap, h0, hmax=0.5, k0=10, kmin=17, kblock=6):
    Bk = arb(2)**-kblock; lips = {}
    def lip(hi):
        Hb = (hi/Bk).ceil()*Bk; key = float(Hb.mid())
        if key not in lips:
            s = arb(0)
            for ak, w in zip(aks, a): s += abs(w)*ak.T1s(key)*ak.N1s(key)
            lips[key] = up(4*s)
        return lips[key]
    good = []; wmin = arb(2)**-kmin
    stack = [(arb(i)*arb(2)**-k0, arb(i + 1)*arb(2)**-k0) for i in range(int(hmax*2**k0))]
    while stack:
        l, h = stack.pop(); m = (l + h)/2; rad = (h - l)/2
        val = D_point(aks, a, 0, m) + lip(h)*rad + cap
        if val.upper() < Mg: good.append((float(l.mid()), float(h.mid())))
        elif (h - l) > wmin: stack += [(l, m), (m, h)]
    if not good: return None
    good.sort(); merged = [list(good[0])]
    for l_, h_ in good[1:]:
        if l_ <= merged[-1][1]: merged[-1][1] = max(merged[-1][1], h_)
        else: merged.append([l_, h_])
    for l_, h_ in merged:
        if l_ <= float(h0) <= h_: return [l_, h_]
    return None

# ---------------------------------------------------------------- Table 5 regions: confirm the claimed cells
def region_confirm(claimed, used, Lc, k=10, blk=5):
    nu, nh = claimed.shape; cw = arb(2)**-k
    ok = np.zeros_like(claimed); lips = {}
    def lipH(i, Hkey):
        if (i, Hkey) not in lips:
            aks, a, _, _ = used[i]; s = arb(0)
            for ak, w in zip(aks, a): s += abs(w)*ak.T1s(Hkey)*ak.N1s(Hkey)
            lips[(i, Hkey)] = up(4*s)
        return lips[(i, Hkey)]
    def check(i0, i1, j0, j1):
        sub = claimed[i0:i1, j0:j1]
        if not sub.any() or ok[i0:i1, j0:j1][sub].all(): return
        um = arb(i0 + i1)/2*cw; hm = arb(j0 + j1)/2*cw
        du = arb(i1 - i0)/2*cw; dh = arb(j1 - j0)/2*cw; rad = up((du*du + dh*dh).sqrt())
        Hkey = float(((arb(j1)*cw*64).ceil()/64).mid())
        order = sorted(range(len(used)), key=lambda i: abs(used[i][3] - float(hm.mid())))
        for i in order:
            aks, a, Mg, _ = used[i]
            if (D_point(aks, a, um, hm) + lipH(i, Hkey)*rad).upper() < Mg:
                ok[i0:i1, j0:j1] |= sub; return
        if i1 - i0 == 1 and j1 - j0 == 1: return
        im = (i0 + i1)//2 if i1 - i0 > 1 else i1; jm = (j0 + j1)//2 if j1 - j0 > 1 else j1
        for (a0, a1) in ((i0, im), (im, i1)):
            for (b0, b1) in ((j0, jm), (jm, j1)):
                if a1 > a0 and b1 > b0: check(a0, a1, b0, b1)
    step = 2**blk
    for i0 in range(0, nu, step):
        for j0 in range(0, nh, step): check(i0, min(i0 + step, nu), j0, min(j0 + step, nh))
    return ok

def region_summary(union, Lc, k=10):
    cw = 2.0**-k; nu, nh = union.shape
    col0 = union[0]; full = union.all(axis=1); nfull = int(np.argmin(full)) if not full.all() else len(full)
    blocks = []; j = 0
    while j < nh:
        if col0[j]:
            j0 = j
            while j < nh and col0[j]: j += 1
            blocks.append([j0*cw, j*cw])
        else: j += 1
    return dict(u0_blocks_h=blocks, u0_blocks_y=[[b[0]*Lc, b[1]*Lc] for b in blocks], u0_all=bool(col0.all()),
                u_full_cover=[0.0, nfull*cw] if nfull > 0 else None, cell=cw, u_edges=[0.0, nu*cw], h_edges=[0.0, nh*cw])

# ---------------------------------------------------------------- files
def validate(d):
    g0, L, U = F(d['g0']), F(d['L']), float(d['U'])
    assert g0 >= 20 and L > 0 and 1 <= U <= g0/2
    for c in d['certificates']:
        h0, u0 = F(c['h0']), F(c['u0']); assert 0 < h0 <= 0.5 and abs(u0) <= U and len(c['kernels']) > 0
        for kk in c['kernels']:
            p = [F(x) for x in kk['params']]; assert all(np.isfinite(p)) and 0 < p[3] <= L and F(kk['weight']) != 0
    if d['kind'] == 'strip':
        U1, h1 = float(d['U1']), F(d['h1_exact'])
        assert 1 <= U1 < U and 0 < h1 < 0.5 and Fraction(h1) >= Fraction(repr(d['h1']))
        assert all(F(c['u0']) == 0.0 for c in d['certificates'])

def gkey(y): return round(float(y), 9)

def verify_file(fn, outdir):
    d = json.load(open(fn)); t0 = time.time(); validate(d)
    U = float(d['U']); g0 = F(d['g0']); Lc = F(d['Lc']); L = F(d['L'])
    meas = Measure(d['dataset'], str(d['idx']), g0, L)
    name = os.path.basename(fn).replace('cert4_', 'verified4_').replace('cert_strip_', 'verified_strip_')
    base = dict(dataset=d['dataset'], alpha=d['alpha'], idx=d['idx'], kind=d['kind'], g0=g0, Lc=Lc, L=L, U=U,
                prime_side=dict(measure=f"ieee_measure_{d['dataset']}_{d['idx']}", sha256_M=meas.meta['sha256_M'], n_prime_powers=meas.meta['n_prime_powers'],
                                N=meas.meta['N'], eps_c=float(meas.eps_c.mid()), Kbin=meas.Kbin), verifier='arb_verify.py v13 (ball arithmetic)')
    def certdata(c):
        aks = [kernel(kk['params']) for kk in c['kernels']]; a = [arb(F(kk['weight'])) for kk in c['kernels']]
        return aks, a
    def margin(aks, a):
        S = arb(0); TE = arb(0); tails = arb(0); errs = arb(0); parts = []
        for ak, w in zip(aks, a):
            W, Err, Tail, info = W_kernel(ak, meas, g0, U)
            S += w*W.mid(); TE += abs(w)*(Tail + Err); tails += abs(w)*Tail; errs += abs(w)*Err
            parts.append(dict(W=float(W.mid()), Err=float(Err), Tail=float(Tail), **info))
        return lo(S - TE), float(up(tails)), float(up(errs)), parts
    if d['kind'] == 'isolated':
        certs = []; used = []
        for c in d['certificates']:
            aks, a = certdata(c); u0, h0 = F(c['u0']), F(c['h0'])
            okline, nc = online(aks, a, U)
            Mg, tails, errs, parts = margin(aks, a)
            Db = D_point(aks, a, u0, h0); D = up(Db)
            excl = bool(okline and D < Mg)
            rec = dict(y0=c['y0'], u0=u0, h0=h0, excluded=excl, s=1.0 if okline else float('inf'), online_cells=nc, D=float(D), eps_D=float(Db.rad()),
                       Marg=float(Mg), tails=tails, errs=errs, slack=float(lo(Mg - D)), n_active=len(a), n_pos=int(sum(1 for w in a if w > 0)),
                       sum_abs_a=float(sum(abs(float(w.mid())) for w in a)), kernels=parts)
            certs.append(rec)
            if excl: used.append((aks, a, Mg, h0))
            print(f"  [arb] {d['dataset']} a{d['alpha']} {d['idx']} y={c['y0']:g}: excluded={excl} slack={rec['slack']:.6g} cells={nc} ({time.time()-t0:.0f}s)", flush=True)
        ok = {gkey(c['y0']): c['y0'] for c in certs if c['excluded']}
        scan = [dict(y0=gkey(s['y0']), excluded=gkey(s['y0']) in ok, lp_feasible=s['lp_feasible']) for s in d['scan']]
        ys = sorted(ok); out = dict(base, scan=scan, ystar=ok[ys[0]] if ys else None, certs=certs)
        if d.get('region') and used:
            claimed = np.load(os.path.join(HERE, 'verified', name.replace('.json', '_union.npy')))
            okr = region_confirm(claimed, used, Lc)
            out['region'] = region_summary(okr, Lc); out['region_claimed_cells'] = int(claimed.sum()); out['region_confirmed_cells'] = int((okr & claimed).sum())
            np.save(os.path.join(outdir, name.replace('.json', '_union.npy')), okr)
            print('  [arb] region:', out['region'], 'confirmed', out['region_confirmed_cells'], 'of', out['region_claimed_cells'], flush=True)
    else:
        U1, h1 = float(d['U1']), F(d['h1_exact'])
        g0a = arb(g0); U_a = arb(U); U1a = arb(U1)
        Nbar = (U_a - U1a)*(((g0a + U_a)/(2*PI)).log() + ((g0a - U1a)/(2*PI)).log())/(2*PI) + 2*(E_max(g0a + U_a) + E_max(g0a - U1a))
        q = int((Nbar.upper()/2).floor().unique_fmpz())
        certs = []
        for c in d['certificates']:
            aks, a = certdata(c); h0 = F(c['h0'])
            okline, nc = online(aks, a, U)
            w2, nb = strip_boundary(aks, a, U1, h1)
            cap = arb(0)
            for ak, w in zip(aks, a): cap += abs(w)*2*min_arb(up(ak.D2s(h1)/U1a**2), up(ak.D3s(h1)/U1a**3))**2
            cap = up(q*cap)
            Mg, tails, errs, parts = margin(aks, a)
            Db = D_point(aks, a, 0, h0); D = up(Db)
            excl = bool(okline and w2 <= 0 and up(D + cap) < Mg)
            cov = coverage(aks, a, Mg, cap, h0) if excl else None
            rec = dict(y0=c['y0'], h0=h0, h1=d['h1'], h1_exact=float.hex(h1), excluded=excl, s=1.0 if okline else float('inf'), online_cells=nc,
                       worst2d=float(w2), boundary_cells=nb, cap_far=float(cap), D=float(D), eps_D=float(Db.rad()), Marg=float(Mg), tails=tails, errs=errs,
                       slack=float(lo(Mg - D - cap)), h_cover=cov, n_active=len(a), sum_abs_a=float(sum(abs(float(w.mid())) for w in a)), kernels=parts)
            certs.append(rec)
            print(f"  [arb] strip {d['dataset']} h1={d['h1']} y0={c['y0']:g}: excluded={excl} slack={rec['slack']:.6g} worst {float(w2):.3g} cap {float(cap):.3g} cover {cov} ({time.time()-t0:.0f}s)", flush=True)
        out = dict(base, U1=U1, h1=d['h1'], h1_exact=float.hex(h1), Nbar=float(up(Nbar)), q_far=float(q), lp_infeasible=d.get('lp_infeasible', []), certs=certs)
    out['time'] = time.time() - t0
    json.dump(out, open(os.path.join(outdir, name), 'w'), indent=1)
    print(f"VERIFIED-ARB {name}: {sum(c['excluded'] for c in out['certs'])}/{len(out['certs'])}, {out['time']:.0f}s", flush=True)

if __name__ == '__main__':
    outdir = os.path.join(HERE, 'verified_arb'); os.makedirs(outdir, exist_ok=True)
    for fn in [x for x in sys.argv[1:] if not x.startswith('--')]: verify_file(fn, outdir)
