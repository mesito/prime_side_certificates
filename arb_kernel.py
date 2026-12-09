#!/usr/bin/env python3
"""arb_kernel.py -- the kernels of the certificates in ball arithmetic (Arb, python-flint): closed forms and rigorous
norms.  Independent of wdcert.py: every quantity is an Arb enclosure; no floating-point library function is used.

A kernel is DEFINED by four doubles (a, b, h_v, L), taken as exact reals:
    v(t) = (a cosh(h_v t) + b sinh(h_v t)) cos^2(pi t/L) on |t| <= L/2, v = 0 otherwise,
    v(t) = sum_k kappa_k e^{c_k t},  c_k = sigma_k h_v + i eps_k theta,  theta = 2 pi/L,  sigma = +-1, eps in {0, +1, -1},
    kappa = (a/2 + sigma b/2) * (1/2 if eps = 0 else 1/4).
Closed forms (Section 2 of the paper):
    vhat(w) = sum_k kappa_k E(c_k + i w),  E(q) = int_{-L/2}^{L/2} e^{qt} dt = L sinc(i q L/2)   (entire; sinc(z) = sin z/z),
    K_v(u, h') = Re[ vhat(u - i h') vhat(-u + i h') ],
    g_v(x) = Re sum_{k,l} kappa_k kappa_l e^{-c_l x} F(c_k + c_l; x),  F(s; x) = int_{x-L/2}^{L/2} e^{st} dt  (0 <= x <= L),
    ||v||_2^2 = g_v(0),  ||v'||_2^2 = Re sum kappa_k kappa_l c_k c_l E(c_k + c_l).
L^1 norms of f(t) = Re sum alpha t^p e^{gamma t} on [-L/2, L/2] are bounded rigorously: on each of N subintervals
[m - r, m + r],  |f(m + s)| <= |A + B s| + s^2/2 sup|f''|  with A = f(m), B = f'(m), and
    int_{-r}^{r} |A + B s| ds = 2r|A| if |A| >= r|B|,  (A^2 + r^2 B^2)/|B| otherwise   (increasing in |A| and |B|),
so  int |f| <= sum_i [ J(|A_i|, |B_i|, r) + r^3 sup_{I_i}|f''| / 3 ],  every term an upper bound of a ball."""
from math import comb, factorial
from flint import arb, acb, ctx

ctx.prec = 128
PI = arb.pi()

def A(x):
    """exact arb of a double / int / str"""
    return arb(x) if not isinstance(x, str) else arb(x)

class AKernel:
    def __init__(self, a, b, hv, L):
        self.a, self.b, self.hv, self.L = arb(a), arb(b), arb(hv), arb(L)
        self.hv_is_zero = (float(hv) == 0.0)
        self.theta = 2*PI/self.L
        self.kap, self.c, self.sig, self.eps = [], [], [], []
        for sig, ca, cb in ((+1, self.a/2, self.b/2), (-1, self.a/2, -self.b/2)):
            for eps, wgt in ((0, arb(0.5)), (1, arb(0.25)), (-1, arb(0.25))):
                self.kap.append(acb((ca + cb)*wgt)); self.c.append(acb(sig*self.hv, eps*self.theta))
                self.sig.append(sig); self.eps.append(eps)
        self.K = len(self.c)
        self._cache = {}

    # ------------------------------------------------------------------ Fourier side
    def E(self, q):
        return self.L*(acb(0, 1)*q*self.L/2).sinc()
    def vhat(self, w):
        w = acb(w); s = acb(0)
        for k in range(self.K): s += self.kap[k]*self.E(self.c[k] + acb(0, 1)*w)
        return s
    def Kv(self, u, hp):
        w = acb(arb(u), -arb(hp))
        return (self.vhat(w)*self.vhat(-w)).real
    def s_is_zero(self, k, l):
        """c_k + c_l = 0 exactly (decided on the indices, not numerically)"""
        return self.eps[k] + self.eps[l] == 0 and (self.sig[k] + self.sig[l] == 0 or self.hv_is_zero)

    def norm2(self):
        if 'n2' not in self._cache:
            s = acb(0)
            for k in range(self.K):
                for l in range(self.K): s += self.kap[k]*self.kap[l]*self.E(self.c[k] + self.c[l])
            self._cache['n2'] = s.real
        return self._cache['n2']
    def dnorm2(self):
        if 'd2' not in self._cache:
            s = acb(0)
            for k in range(self.K):
                for l in range(self.K): s += self.kap[k]*self.kap[l]*self.c[k]*self.c[l]*self.E(self.c[k] + self.c[l])
            self._cache['d2'] = s.real
        return self._cache['d2']

    # ------------------------------------------------------------------ L^1 norms
    def l1(self, terms, N=512):
        """rigorous upper bound (arb, exact upper endpoint) of int_{-L/2}^{L/2} |Re sum alpha t^p e^{gamma t}| dt"""
        L = self.L; r = L/(2*N); tot = arb(0)
        # per term: e^{gamma t_i} by recurrence, t_i = -L/2 + (2i+1) r
        st = []
        for (al, ga, p) in terms:
            al = acb(al); ga = acb(ga)
            E0 = (ga*(-L/2 + r)).exp(); Q = (ga*2*r).exp(); Wb = (ga*arb(0, r)).exp()
            st.append([al, ga, p, E0, Q, Wb])
        for i in range(N):
            t = -L/2 + (2*i + 1)*r
            tball = t + arb(0, r)
            f = acb(0); fp = acb(0); f2 = acb(0)
            for s in st:
                al, ga, p, Ei, Q, Wb = s
                if p == 0:   tp, tp1, tp2 = acb(1), acb(0), acb(0); bp, bp1, bp2 = acb(1), acb(0), acb(0)
                elif p == 1: tp, tp1, tp2 = acb(t), acb(1), acb(0); bp, bp1, bp2 = acb(tball), acb(1), acb(0)
                elif p == 2: tp, tp1, tp2 = acb(t*t), acb(2*t), acb(2); bp, bp1, bp2 = acb(tball*tball), acb(2*tball), acb(2)
                else:
                    tp = acb(t**p); tp1 = acb(p*t**(p - 1)); tp2 = acb(p*(p - 1)*t**(p - 2))
                    bp = acb(tball**p); bp1 = acb(p*tball**(p - 1)); bp2 = acb(p*(p - 1)*tball**(p - 2))
                f += al*tp*Ei
                fp += al*(tp1 + ga*tp)*Ei
                f2 += al*(bp2 + 2*ga*bp1 + ga*ga*bp)*Ei*Wb
                s[3] = Ei*Q
            Aa = abs(f.real).upper(); Bb = abs(fp.real).upper(); M2 = abs(f2.real).upper()
            if Aa >= r*Bb: J = 2*r*Aa
            else: J = (Aa*Aa + r*r*Bb*Bb)/Bb
            tot += J + r*r*r*M2/3
        return tot.upper()

    def _sh(self, h):
        return [ck + acb(h) for ck in self.c]
    def N1(self, h, N=512):
        cs = self._sh(h); return self.l1([(self.kap[k], cs[k], 0) for k in range(self.K)], N)
    def T1(self, h, N=512):
        cs = self._sh(h); return self.l1([(self.kap[k], cs[k], 1) for k in range(self.K)], N)
    def D2(self, h, N=512):
        cs = self._sh(h); return self.l1([(self.kap[k]*cs[k]**2, cs[k], 0) for k in range(self.K)], N)
    def D2t(self, h, N=512):
        cs = self._sh(h)
        return self.l1([(self.kap[k]*cs[k]**2, cs[k], 1) for k in range(self.K)] + [(2*self.kap[k]*cs[k], cs[k], 0) for k in range(self.K)], N)
    def edge(self, cs):
        """sum over e = +-L/2 of |(v e^{ht})''(e)| = |sum kappa_k c_k^2 e^{c_k e}| (jump of the second derivative)"""
        tot = arb(0)
        for e in (self.L/2, -self.L/2):
            s = acb(0)
            for k in range(self.K): s += self.kap[k]*cs[k]**2*(cs[k]*e).exp()
            tot += abs(s)
        return tot.upper()
    def D3(self, h, N=512):
        cs = self._sh(h)
        return (self.l1([(self.kap[k]*cs[k]**3, cs[k], 0) for k in range(self.K)], N) + self.edge(cs)).upper()
    def D3t(self, h, N=512):
        cs = self._sh(h)
        return (self.l1([(self.kap[k]*cs[k]**3, cs[k], 1) for k in range(self.K)] + [(3*self.kap[k]*cs[k]**2, cs[k], 0) for k in range(self.K)], N)
                + self.L/2*self.edge(cs)).upper()
    # sup over |c| <= H
    def _dpoly(self, p, j, s):
        T = []
        for k in range(self.K):
            for i in range(0, min(p, j) + 1):
                T.append((self.kap[k]*comb(j, i)*(factorial(p)//factorial(p - i))*self.c[k]**(j - i), self.c[k] + acb(s), p - i))
        return T
    def lipc(self, p, n, H, N=512):
        """sup_{|c|<=H} || d^n/dt^n (t^p v e^{ct}) ||_1 <= sum_{s=+-H} sum_m C(n,m) H^m || d^{n-m}(t^p v) e^{st} ||_1"""
        H = arb(H); tot = arb(0)
        for s in (H, -H):
            for m in range(0, n + 1): tot += comb(n, m)*H**m*self.l1(self._dpoly(p, n - m, s), N)
        return tot.upper()
    def edge2(self, H):
        return (self.edge(self.c)*(arb(H)*self.L/2).exp()).upper()
    def _supc(self, fn, lipu, H, N, ngrid=41):
        H = arb(H); dc = 2*H/(ngrid - 1); best = arb(0)
        for i in range(ngrid):
            v = fn(-H + i*dc, N)
            best = max_arb(v, best)
        return (best + dc/2*lipu).upper()
    def key(self, name, *args):
        return (name,) + tuple(float(x) if not isinstance(x, int) else x for x in args)
    def cached(self, name, fn, *args):
        k = self.key(name, *args)
        if k not in self._cache: self._cache[k] = fn(*args)
        return self._cache[k]
    def N1s(self, H, N=512):
        return self.cached('N1s', lambda H, N: max_arb(self.N1(H, N), self.N1(-H, N)), H, N)   # convex in c
    def T1s(self, H, N=512):
        return self.cached('T1s', lambda H, N: max_arb(self.T1(H, N), self.T1(-H, N)), H, N)
    def D2s(self, H, N=256):
        return self.cached('D2s', lambda H, N: self._supc(self.D2, self.lipc(1, 2, H, N), H, N), H, N)
    def D2ts(self, H, N=256):
        return self.cached('D2ts', lambda H, N: self._supc(self.D2t, self.lipc(2, 2, H, N), H, N), H, N)
    def D3s(self, H, N=256):
        return self.cached('D3s', lambda H, N: self._supc(self.D3, self.lipc(1, 3, H, N) + self.L/2*self.edge2(H), H, N), H, N)
    def D3ts(self, H, N=256):
        return self.cached('D3ts', lambda H, N: self._supc(self.D3t, self.lipc(2, 3, H, N) + (self.L/2)**2*self.edge2(H), H, N), H, N)
    def Cv(self, hmax=0.5, N=512):
        """C_v >= sup_{|c|<=hmax} D2(c): 41-point grid + (dc/2) sup_c ||(t v e^{ct})''||_1"""
        return self.cached('Cv', lambda hmax, N: self._supc(self.D2, self.lipc(1, 2, hmax, N), hmax, N), hmax, N)

def max_arb(x, y):
    """upper bound of max of two exact uppers"""
    return x if x > y else (y if y > x else x)
