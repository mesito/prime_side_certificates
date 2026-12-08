#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wdcert.py -- prime-side depth certificates for off-line zeros of zeta (and of the
Davenport-Heilbronn function), with pair-null kernels and certified kernel domination.

All test functions are of the form
    v(t) = (a cosh(h_v t) + b sinh(h_v t)) * cos^2(pi t / L_v),   |t| <= L_v/2,   v = 0 otherwise,
so that v is real, C^1 on R, supported on [-L_v/2, L_v/2], v and v' vanish at the end points.
Every quantity below is evaluated from CLOSED FORMS (exponential integrals), not quadrature,
except the archimedean integral (fine-grid quadrature with an explicit error estimate) and the
L^1 norms used in the Lipschitz / tail constants (fine grid, inflated by a safety factor).

Notation.  For a test function v and a complex w we write
    vhat(w) = int v(t) e^{i w t} dt .
For g = v * v~ (autocorrelation) and the frequency-shifted G(x) = e^{-i g0 x} g(x) the explicit
formula of Weil-Guinand (unconditional) reads
    sum_rho Ghat(gamma_rho) = Ghat(i/2) + Ghat(-i/2) - sum_n Lambda(n) n^{-1/2} (G(log n)+G(-log n))
                              + (1/2pi) int Ghat(r) [Re psi(1/4 + i r/2) - log pi] dr ,
with gamma_rho = (rho - 1/2)/i, Ghat(z) = vhat(z-g0) vhat(-(z-g0)).  A zero rho = 1/2 + h' + i(g0+u)
contributes  K_v(u,h') := Re[ vhat(u - i h') vhat(-u + i h') ]  (its mirror 1 - conj(rho) at the same
height contributes the same amount, which is why the real part is taken).  On the line K_v(u,0) = |vhat(u)|^2.
"""
import numpy as np, time, json, sys, os
from scipy.special import digamma
from scipy.optimize import linprog
from ddphase import cos_phase

# ----------------------------------------------------------------------------------------------
# explicit constants
# ----------------------------------------------------------------------------------------------
# zero-counting input (Z):  N(t) = (t/2pi) log(t/(2 pi e)) + E(t),  |E(t)| <= A log t + B log log t + C  for t >= e.
ZC_ISMAIL = (0.134791, 0.159606, 2.380817)   # Ismail, Explicit bounds for S(T) at finite heights, Cor. 1.4 (row 2 of Thm 1.1 + 7/8 + O(1/t))
ZC_HSW    = (0.1038, 0.2573, 9.3675 + 0.875 + 0.01)   # Hasanalizade-Shen-Wong 2022 |S| bound + 7/8 + remainder (t >= e)
ZC_BW     = (0.10076, 0.24460, 8.08344)   # Bellotti-Wong, arXiv:2412.15470, zero-counting form, all T >= e  (DEFAULT, independent input)
ZC = ZC_BW
def E_max(T, zc=None):
    A, B, C = zc or ZC
    return A*np.log(T) + B*np.log(np.log(T)) + C
def S_max(T): return E_max(T)
def rho_max(T): return 0.0

# ----------------------------------------------------------------------------------------------
# test functions in exponential-sum form
# ----------------------------------------------------------------------------------------------
class TestFn:
    """v(t) = sum_k coef_k exp(c_k t) on |t| <= L/2 (zero outside).  Built from
    (a cosh(hv t) + b sinh(hv t)) cos^2(pi t/L)."""
    def __init__(self, a, b, hv, L):
        self.a, self.b, self.hv, self.L = float(a), float(b), float(hv), float(L)
        th = 2*np.pi/L
        coefs, cs = [], []
        for s, ca, cb in ((+1, a/2, b/2), (-1, a/2, -b/2)):          # cosh = (e^{ht}+e^{-ht})/2, sinh = (e^{ht}-e^{-ht})/2
            for eps, wgt in ((0, 0.5), (1, 0.25), (-1, 0.25)):         # cos^2(th t/2) = 1/2 + e^{i th t}/4 + e^{-i th t}/4
                coefs.append((ca+cb)*wgt); cs.append(s*hv + 1j*eps*th)
        self.coef = np.array(coefs, dtype=complex); self.c = np.array(cs, dtype=complex)
    # --- values on a grid (for norms / checks) ---
    def val(self, t):
        t = np.asarray(t, dtype=float)
        out = np.zeros_like(t, dtype=complex)
        m = np.abs(t) <= self.L/2
        for k in range(len(self.c)): out[m] += self.coef[k]*np.exp(self.c[k]*t[m])
        return out.real
    # --- exponential integral E(c) = int_{-L/2}^{L/2} e^{c t} dt ---
    @staticmethod
    def _E(c, L):
        c = np.asarray(c, dtype=complex)
        out = np.empty_like(c)
        small = np.abs(c) < 1e-12
        out[~small] = 2*np.sinh(c[~small]*L/2)/c[~small]
        out[small] = L
        return out
    def vhat(self, w):
        """vhat(w) = int v(t) e^{i w t} dt, w complex array."""
        w = np.asarray(w, dtype=complex)
        out = np.zeros_like(w)
        for k in range(len(self.c)): out += self.coef[k]*self._E(self.c[k] + 1j*w, self.L)
        return out
    def K(self, u, hp):
        """per-zero contribution of a zero at 1/2 + hp + i(g0+u): Re[vhat(u - i hp) vhat(-u + i hp)]"""
        u = np.asarray(u, dtype=float); hp = np.asarray(hp, dtype=float)
        return (self.vhat(u - 1j*hp)*self.vhat(-u + 1j*hp)).real
    def kline(self, u):
        return np.abs(self.vhat(np.asarray(u, dtype=float)+0j))**2
    def autocorr(self, x):
        """a(x) = int v(t) v(t-x) dt  (even in x), closed form; x array >= 0."""
        x = np.abs(np.asarray(x, dtype=float))
        out = np.zeros_like(x, dtype=complex)
        L = self.L; m = x < L
        xm = x[m]
        for k in range(len(self.c)):
            for l in range(len(self.c)):
                ck, cl = self.c[k], self.c[l]; s = ck + cl
                if abs(s) < 1e-12:
                    term = (L - xm)
                else:
                    term = (np.exp(s*L/2) - np.exp(s*(xm - L/2)))/s
                out[m] += self.coef[k]*self.coef[l]*np.exp(-cl*xm)*term
        return out.real
    def norm2(self):
        return float(self.autocorr(np.array([0.0]))[0])
    def dnorm2(self):
        """||v'||_2^2 = (1/2pi) int u^2 |vhat|^2 : closed form through the derivative's exponential sum."""
        d = TestFn.__new__(TestFn); d.a, d.b, d.hv, d.L = self.a, self.b, self.hv, self.L
        d.coef = self.coef*self.c; d.c = self.c.copy()
        return float(d.autocorr(np.array([0.0]))[0])
    # --- L1 constants: trapezoidal rule with a PROVED error bound -------------------------------------
    # For f(t) = sum_k kappa_k t^{p_k} e^{c_k t} on [-L/2, L/2], the integrand |f| is Lipschitz with constant
    # <= sup|f'| <= M1 := sum_k |kappa_k| [ |c_k| (L/2)^{p_k} + p_k (L/2)^{p_k-1} ] e^{|Re c_k| L/2},
    # and the composite trapezoidal rule with step h on an interval of length L has error <= L h M1 / 4 for a
    # Lipschitz integrand.  A relative 1e-12 is added for the floating-point evaluation of the sums.
    NGRID = 40001
    def _terms(self, hp, power=0, dcoef=None):
        """terms (kappa, c, p) of  t^power * (v e^{hp t})  or, with dcoef, of a modified coefficient list"""
        coef = self.coef if dcoef is None else dcoef
        return [(coef[k], self.c[k] + hp, power) for k in range(len(self.c))]
    def _rignorm(self, terms):
        L = self.L; t = np.linspace(-L/2, L/2, self.NGRID); h = t[1] - t[0]
        f = np.zeros_like(t, dtype=complex); M1 = 0.0
        for (kap, c, p) in terms:
            f += kap*t**p*np.exp(c*t)
            M1 += abs(kap)*(abs(c)*(L/2)**p + (p*(L/2)**(p-1) if p > 0 else 0.0))*np.exp(abs(c.real)*L/2)
        val = float(np.trapezoid(np.abs(f.real), t))
        return val*(1 + 1e-12) + L*h*M1/4
    def N1(self, hp):
        """||v e^{hp t}||_1  (>= sup_w |vhat(w)| on Im w = -hp)"""
        return self._rignorm(self._terms(hp, 0))
    def T1(self, hp):
        """||t v e^{hp t}||_1  (>= sup |d/dw vhat(w)| on Im w = -hp)"""
        return self._rignorm(self._terms(hp, 1))
    def D2(self, hp):
        """||(v e^{hp t})''||_1 : |vhat(u - i hp)| <= D2(hp)/u^2."""
        return self._rignorm([(self.coef[k]*(self.c[k]+hp)**2, self.c[k]+hp, 0) for k in range(len(self.c))])
    def D2t(self, hp=0.0):
        """||(t v e^{hp t})''||_1 : |d/du vhat(u - i hp)| <= D2t/u^2."""
        return self._rignorm([(self.coef[k]*(self.c[k]+hp)**2, self.c[k]+hp, 1) for k in range(len(self.c))]
                             + [(2*self.coef[k]*(self.c[k]+hp), self.c[k]+hp, 0) for k in range(len(self.c))])
    def D3(self, hp):
        # |vhat(u - i hp)| <= D3(hp)/|u|^3,  D3 = L1 norm of f-triple-prime + |f''(L/2)| + |f''(-L/2)|, f = v e^{hp t}
        # (v is C^1 and v'' jumps to 0 at the end points; three integrations by parts)
        cs = self.c + hp; L = self.L
        val = self._rignorm([(self.coef[k]*cs[k]**3, cs[k], 0) for k in range(len(cs))])
        for e in (L/2, -L/2): val += abs(sum(self.coef[k]*cs[k]**2*np.exp(cs[k]*e) for k in range(len(cs))))*(1 + 1e-12)
        return val
    def D3t(self, hp):
        # |d/du vhat(u - i hp)| <= D3t(hp)/|u|^3,  D3t = L1 norm of (t f)-triple-prime + jumps of (t f)'' = (L/2)|f''(+-L/2)|
        cs = self.c + hp; L = self.L
        val = self._rignorm([(self.coef[k]*cs[k]**3, cs[k], 1) for k in range(len(cs))] + [(3*self.coef[k]*cs[k]**2, cs[k], 0) for k in range(len(cs))])
        for e in (L/2, -L/2): val += (L/2)*abs(sum(self.coef[k]*cs[k]**2*np.exp(cs[k]*e) for k in range(len(cs))))*(1 + 1e-12)
        return val
    # ---- uniform (in |c| <= H) versions of the Fourier constants: proved bounds, no convexity used ----
    def _unif(self, terms_fn, H):
        # sup_{|c|<=H} of a norm int |sum_k kappa_k(c) t^p e^{(c_k+c)t}| with |kappa_k(c)| <= kbar_k (polynomial in H):
        # bounded by int (sum_k kbar_k |t^p e^{c_k t}|) e^{H|t|} dt <= sum over s=+-H of the rigorous norm with shift s and coefficients kbar_k
        tot = 0.0
        for s_ in (H, -H):
            tot += self._rignorm([(kb, ck + s_, p) for (kb, ck, p) in terms_fn(H)])
        return tot
    def N1u(self, H): return self._unif(lambda H: [(abs(self.coef[k]), self.c[k], 0) for k in range(len(self.c))], H)
    def T1u(self, H): return self._unif(lambda H: [(abs(self.coef[k]), self.c[k], 1) for k in range(len(self.c))], H)
    def D2u(self, H):
        # sup_{|c|<=H} ||(v e^{ct})2||_1 <= int (|v2| + 2H|v1| + H^2|v|) e^{H|t|} dt
        f = lambda H: ([(abs(self.coef[k]*self.c[k]**2), self.c[k], 0) for k in range(len(self.c))] + [(2*H*abs(self.coef[k]*self.c[k]), self.c[k], 0) for k in range(len(self.c))]
                       + [(H**2*abs(self.coef[k]), self.c[k], 0) for k in range(len(self.c))])
        return self._unif(f, H)
    def D2tu(self, H):
        # sup_{|c|<=H} ||(t v e^{ct})2||_1 <= int (|t v2| + 2|v1| + 2H(|t v1| + |v|) + H^2 |t v|) e^{H|t|} dt
        f = lambda H: ([(abs(self.coef[k]*self.c[k]**2), self.c[k], 1) for k in range(len(self.c))] + [(2*abs(self.coef[k]*self.c[k]), self.c[k], 0) for k in range(len(self.c))]
                       + [(2*H*abs(self.coef[k]*self.c[k]), self.c[k], 1) for k in range(len(self.c))] + [(2*H*abs(self.coef[k]), self.c[k], 0) for k in range(len(self.c))]
                       + [(H**2*abs(self.coef[k]), self.c[k], 1) for k in range(len(self.c))])
        return self._unif(f, H)
    def _edge2(self, H):
        # sup_{|c|<=H} (|f2(L/2)| + |f2(-L/2)|), f = v e^{ct}: v = v1 = 0 at the ends, so f2(+-L/2) = v2(+-L/2) e^{+-cL/2}
        L = self.L; tot = 0.0
        for e in (L/2, -L/2): tot += abs(sum(self.coef[k]*self.c[k]**2*np.exp(self.c[k]*e) for k in range(len(self.c))))*np.exp(H*L/2)*(1 + 1e-12)
        return tot
    def D3u(self, H):
        # sup_{|c|<=H} D3(c) <= int (|v3| + 3H|v2| + 3H^2|v1| + H^3|v|) e^{H|t|} dt + e^{HL/2}(|v2(L/2)| + |v2(-L/2)|)
        f = lambda H: ([(abs(self.coef[k]*self.c[k]**3), self.c[k], 0) for k in range(len(self.c))] + [(3*H*abs(self.coef[k]*self.c[k]**2), self.c[k], 0) for k in range(len(self.c))]
                       + [(3*H**2*abs(self.coef[k]*self.c[k]), self.c[k], 0) for k in range(len(self.c))] + [(H**3*abs(self.coef[k]), self.c[k], 0) for k in range(len(self.c))])
        return self._unif(f, H) + self._edge2(H)
    def D3tu(self, H):
        # sup_{|c|<=H} D3t(c): (t f)3 = t f3 + 3 f2, f3 = sum_m C(3,m) c^m v^(3-m) e^{ct}; jumps (L/2)|f2(+-L/2)|
        def f(H):
            T = []
            for k in range(len(self.c)):
                kap, ck = abs(self.coef[k]), self.c[k]
                for mdeg, cf in ((0, 1), (1, 3*H), (2, 3*H**2), (3, H**3)): T.append((cf*kap*abs(ck)**(3-mdeg), ck, 1))
                for mdeg, cf in ((0, 1), (1, 2*H), (2, H**2)): T.append((3*cf*kap*abs(ck)**(2-mdeg), ck, 0))
            return T
        return self._unif(f, H) + (self.L/2)*self._edge2(H)
    def K_err(self, u, hp):
        """Absolute floating-point error bound for 2 K_v(u,hp) = 2 Re[vhat(w) vhat(-w)], w = u - i hp (eps = 2^-53).
        vhat(w) = sum_k kappa_k E_k,  E_k = 2 sinh(z_k)/q_k,  q_k = c_k + i w,  z_k = q_k L/2.
        Model: each real elementary function (exp/sinh/cosh/sin/cos) and each arithmetic operation has relative error <= 2 eps
        (the C library guarantees < 1 ulp for these on the arguments used); complex sinh is sinh(x)cos(y) + i cosh(x)sin(y).
        * argument: q_k is formed with one rounding, z_k = q_k L/2 with one more: |dz| <= 2.01 eps |z_k|;
          |sinh(z+dz) - sinh(z)| <= |dz| cosh(|Re z| + |dz|)   (mean value on the segment, |cosh| <= cosh(Re));
        * evaluation of sinh(z): each component carries relative error <= 7 eps, so the absolute error is
          <= 7 eps sqrt(sinh^2 x cos^2 y + cosh^2 x sin^2 y) <= 7 eps cosh x;
          total  |d sinh| <= eps (2.01|z| + 7) cosh(|Re z| + 3 eps |z|)  =: eps * S_k   (ABSOLUTE, valid near the zeros of sinh);
        * division by q (one rounding of q, one of the quotient): |dE_k| <= 2.01 |d sinh|/|q_k| + 2.01 eps |E_k|
            = eps [ 1.005 L S_k/|z_k| + 2.01 |E_k| ];
          for |z_k| <= 1 the quotient sinh(z)/z is well conditioned (|sinh z| >= 0.8248|z|, |z coth z| <= 1.87) and the
          relative bound  |dE_k| <= 16 eps |E_k|  is used instead (it is the smaller of the two there);
          for |q_k| < 1e-12 the code returns L: |E_k - L| <= L|z_k|^2 cosh|z_k|/6 is added;
        * the product kappa_k E_k and the 5 additions add <= 6 eps |kappa_k E_k| each term (crude).
        Then |d vhat(w)| <= eps * S(w) and the product/real part add 3 eps relative."""
        eps = 2.0**-53; w = np.asarray(u, dtype=float) - 1j*np.asarray(hp, dtype=float); L = self.L
        def S(wv):
            tot = 0.0
            for k in range(len(self.c)):
                qk = self.c[k] + 1j*wv; zk = qk*L/2; az = np.abs(zk); Ek = np.abs(self._E(qk, L)); kap = abs(self.coef[k])
                Sk = (2.01*az + 7)*np.cosh(np.abs(zk.real) + 3*eps*az)
                big = 1.005*L*Sk/np.maximum(az, 1e-300) + 2.01*Ek
                small = 16*Ek + np.where(np.abs(qk) < 1e-12, L*az**2*np.cosh(az)/6/eps, 0.0)
                dE = np.where(az <= 1, small, big)
                tot = tot + kap*dE + 6*kap*Ek
            return tot
        v1, v2 = self.vhat(w), self.vhat(-w); d1, d2 = eps*S(w), eps*S(-w)
        return 2*(np.abs(v1)*d2 + np.abs(v2)*d1 + d1*d2 + 3*eps*np.abs(v1)*np.abs(v2))
    # ---- certified suprema over |c| <= H: grid maximum + Lipschitz correction in c, the Lipschitz constant being the
    #      crude uniform bound of the c-derivative (d/dc of a norm of t^p f is the norm of t^{p+1} f) ----
    def _dterms(self, p, n, H):
        # terms bounding the n-th t-derivative of t^p v e^{ct} uniformly in |c| <= H:  d^n/dt^n [t^p e^{(c_k+c)t}]
        # = sum_m C(n,m) p!/(p-m)! t^{p-m} (c_k+c)^{n-m} e^{(c_k+c)t},  |c_k+c| <= |c_k| + H
        from math import comb, factorial
        T = []
        for k in range(len(self.c)):
            kap, ck = abs(self.coef[k]), self.c[k]
            for m in range(0, min(p, n) + 1):
                T.append((kap*comb(n, m)*(factorial(p)//factorial(p - m))*(abs(ck) + H)**(n - m), ck, p - m))
        return T
    def _unifd(self, p, n, H): return self._unif(lambda H: self._dterms(p, n, H), H)
    def _supc(self, fn, lipu, H, ngrid=41):
        cs = np.linspace(-H, H, ngrid); dc = cs[1] - cs[0]
        return max(fn(c) for c in cs) + (dc/2)*lipu
    def N1s(self, H): return max(self.N1(H), self.N1(-H))          # convex in c
    def T1s(self, H): return max(self.T1(H), self.T1(-H))          # convex in c
    def D2s(self, H): return self._supc(self.D2, self._unifd(1, 2, H), H)
    def D2ts(self, H): return self._supc(self.D2t, self._unifd(2, 2, H), H)
    def D3s(self, H): return self._supc(self.D3, self._unifd(1, 3, H) + (self.L/2)*self._edge2(H), H)
    def D3ts(self, H): return self._supc(self.D3t, self._unifd(2, 3, H) + (self.L/2)**2*self._edge2(H), H)
    def T2(self, hp):
        return self._rignorm(self._terms(hp, 2))
    def Cv(self, hmax=0.5, ngrid=41):
        """C_v >= sup_{|c| <= hmax} D2(c): grid maximum + Lipschitz correction |D2(c)-D2(c')| <= |c-c'| sup_c D2t(c),
        with sup_c D2t(c) <= D2t(hmax) + D2t(-hmax)  (each term of (t v e^{ct})'' is bounded by its values at c = +-hmax
        after taking absolute values and e^{ct} <= e^{hmax t} + e^{-hmax t})."""
        cs = np.linspace(-hmax, hmax, ngrid); dc = cs[1] - cs[0]
        m = max(self.D2(c) for c in cs)
        lip = self._rignorm_abs_terms(hmax)
        return m + (dc/2)*lip
    def _rignorm_abs_terms(self, hmax):
        """int ( |(tv)''| + 2 hmax |(tv)'| + hmax^2 |tv| ) e^{hmax |t|} dt  <=  sum over s=+-hmax of the three norms at shift s"""
        tot = 0.0
        for sgn in (+1.0, -1.0):
            s_ = sgn*hmax
            tot += self._rignorm([(self.coef[k]*self.c[k]**2, self.c[k]+s_, 1) for k in range(len(self.c))] + [(2*self.coef[k]*self.c[k], self.c[k]+s_, 0) for k in range(len(self.c))])
            tot += 2*hmax*self._rignorm([(self.coef[k]*self.c[k], self.c[k]+s_, 1) for k in range(len(self.c))] + [(self.coef[k], self.c[k]+s_, 0) for k in range(len(self.c))])
            tot += hmax**2*self._rignorm(self._terms(s_, 1))
        return tot
def pair_null_family(h, L, hfacs=(0.5,1.0,1.5,2.0,3.0,4.0), Lfacs=(1.0,0.8,0.6,0.4)):
    """test functions v = (cosh(h_j t) + b sinh(h_j t)) cos^2 with vhat(-ih) vhat(+ih) = 0 (pair-null at depth h)."""
    fam = []
    for hf in hfacs:
        for Lf in Lfacs:
            hj, Lj = hf*h, Lf*L
            C = TestFn(1.0, 0.0, hj, Lj); S = TestFn(0.0, 1.0, hj, Lj)
            Cm, Cp = C.vhat(np.array([1j*h]))[0], C.vhat(np.array([-1j*h]))[0]     # int cosh.. e^{-ht}, e^{+ht}
            Sm, Sp = S.vhat(np.array([1j*h]))[0], S.vhat(np.array([-1j*h]))[0]
            # (Cm + b Sm)(Cp + b Sp) = 0
            for r in np.roots([Sm*Sp, Cm*Sp + Cp*Sm, Cm*Cp]):
                if abs(r.imag) < 1e-9*max(1, abs(r.real)):
                    v = TestFn(1.0, r.real, hj, Lj); nrm = np.sqrt(v.norm2())
                    v = TestFn(1.0/nrm, r.real/nrm, hj, Lj)
                    fam.append(v)
    return fam

# ----------------------------------------------------------------------------------------------
# prime side
# ----------------------------------------------------------------------------------------------
def sieve_prime_powers(N):
    """returns (n, Lambda(n)) for all prime powers n <= N (N <= ~2e9 in memory)."""
    N = int(N)
    s = np.ones(N+1, dtype=bool); s[:2] = False
    for p in range(2, int(N**0.5)+1):
        if s[p]: s[p*p::p] = False
    primes = np.flatnonzero(s).astype(np.int64); del s
    pp = [primes]; lam = [np.log(primes.astype(float))]; k = 2
    while True:
        q = primes[primes <= int(N**(1.0/k))+1]; q = q[q.astype(float)**k <= N]
        if len(q) == 0: break
        pp.append(q**k); lam.append(np.log(q.astype(float))); k += 1
    n = np.concatenate(pp); Lam = np.concatenate(lam)
    o = np.argsort(n); return n[o].astype(float), Lam[o]

class PrimeSide:
    """holds Lambda(n)/sqrt(n) and log n for n <= e^L (or a pre-binned measure); evaluates W_prime(v, g0).
    For a centre g0 the prime side is first binned:  M_b = sum_n w_n cos(g0 log n) * (linear hat weights of log n
    on the grid x_b = b dx);  then  W_prime(v) = -2 sum_b M_b a_v(x_b)  is exactly  -2 sum_n w_n cos(g0 log n) a_v^{lin}(log n)
    with a_v^{lin} the piecewise-linear interpolant, whose error is <= (dx^2/8) ||v'||_2^2 per term."""
    def __init__(self, L, n=None, Lam=None, dx=2e-5):
        self.L = L; self.dx = dx; self.nb = int(np.ceil(L/dx)) + 2
        self.wsum = None; self._meas = {}
        if n is not None:
            self.n = np.asarray(n, dtype=float); self.logn = np.log(self.n); self.w = Lam/np.sqrt(self.n); self.wsum = float(np.sum(np.abs(self.w)))
    def bin_measure(self, g0, chunk=4_000_000):
        M = np.zeros(self.nb)
        for i in range(0, len(self.logn), chunk):
            x = self.logn[i:i+chunk]; m = x < self.L; x = x[m]
            ww = self.w[i:i+chunk][m]*cos_phase(self.n[i:i+chunk][m], g0)
            self.accumulate(M, x, ww)
        return M
    def accumulate(self, M, x, ww):
        q = x/self.dx; b = np.floor(q).astype(np.int64); f = q - b
        M += np.bincount(b, weights=ww*(1-f), minlength=len(M)) + np.bincount(b+1, weights=ww*f, minlength=len(M))
    def measure(self, g0):
        if g0 not in self._meas:
            if len(self._meas) > 4: self._meas.clear()
            self._meas[g0] = self.bin_measure(g0)
        return self._meas[g0]
    def set_measure(self, g0, M, wsum):
        self._meas[g0] = M; self.wsum = wsum
    def W_prime(self, v, g0):
        M = self.measure(g0)
        xg = np.arange(self.nb)*self.dx; m = xg < v.L
        val = -2.0*float(np.sum(M[m]*v.autocorr(xg[m])))
        eps_phase = 5e-13 if g0 > 1e15 else 2e-15
        err = 2*self.wsum*((self.dx**2/8)*v.dnorm2() + (eps_phase + 2e4*2.0**-53)*v.norm2())
        return val, err

def W_arch(v, g0, kind='zeta'):
    """(1/2pi) int |vhat(u)|^2 Psi(g0+u) du with Psi(r) = Re psi(1/4+ir/2) - log pi (zeta) or
       Re psi(3/4+ir/2) + log(5/pi) (DH).  Exact value Psi(g0)||v||_2^2 plus an error bounded through
       |Psi'| <= 1/|s| <= 2/g0 on |u| <= g0/2 and |Psi'| <= 10 elsewhere (mean value theorem, Plancherel,
       Cauchy-Schwarz:  (1/2pi) int |u||vhat|^2 <= ||v||_2 ||v'||_2)."""
    import mpmath as _mp; _mp.mp.dps = 30
    if kind == 'zeta': Psi = float(_mp.re(_mp.digamma(_mp.mpc(0.25, 0.5*g0))) - _mp.log(_mp.pi))
    else:              Psi = float(_mp.re(_mp.digamma(_mp.mpc(0.75, 0.5*g0))) + _mp.log(5/_mp.pi))
    n2 = v.norm2(); d2 = v.dnorm2()
    err = (6.0/g0)*np.sqrt(n2*d2) + 20*v.D2(0.0)**2/(np.pi*g0**2) + 1e-14*n2
    return Psi*n2, err

def W_poles(v, g0):
    """Ghat(i/2) + Ghat(-i/2) = 2 Re[ vhat(i/2 - g0) vhat(g0 - i/2) ]; returned as (0, rigorous bound)
       since |vhat(i/2 - g0)| <= D2(1/2)/g0^2 and |vhat(g0 - i/2)| <= D2(-1/2)/g0^2."""
    return 0.0, 2*v.D2(0.5)*v.D2(-0.5)/g0**4

def W_total(v, g0, ps, kind='zeta'):
    wp, wpe = ps.W_prime(v, g0); wa, wae = W_arch(v, g0, kind=kind)
    wpol, wpole = W_poles(v, g0) if kind == 'zeta' else (0.0, 0.0)
    return wp + wa + wpol, wpe + wae + wpole, dict(prime=wp, arch=wa, poles=wpol, err_prime=wpe, err_arch=wae, err_poles=wpole)

# ----------------------------------------------------------------------------------------------
# zero side (validation only)
# ----------------------------------------------------------------------------------------------
def zero_sum(v, zeros, g0, offline=(), U=None):
    """sum over listed zeros of K_v; zeros = ordinates of on-line zeros; offline = list of (gamma, h')."""
    u = zeros - g0
    if U is not None: u = u[np.abs(u) <= U]
    tot = 0.0
    for i in range(0, len(u), 200000): tot += float(np.sum(v.kline(u[i:i+200000])))
    for (gam, hp) in offline:
        tot += 2*float(v.K(np.array([gam-g0]), np.array([hp]))[0])
    return tot

# ----------------------------------------------------------------------------------------------
# tail bound for all zeros with |gamma - g0| > U  (unconditional: RvM + explicit S bound)
# ----------------------------------------------------------------------------------------------
def tail_bound(v, g0, U, hmax=0.5, kind='zeta', S_H=3.0):
    """Rigorous bound for  sum over all zeros rho (on or off the line, 0 <= |Re rho - 1/2| <= hmax) with
    |gamma - g0| > U  of  |contribution of rho to the explicit formula|.
    Per zero: |K_v(u,h')| <= B(u) := C^2/u^4,  C = max_{|h'| <= hmax} ||(v e^{h' t})''||_1  (two integrations by parts).
    Zeros with |u| <= g0/2 are counted with N(t) = (t/2pi)log(t/2pi e) + 7/8 + S(t) + rho(t), |S| <= S_max(t)
    (Ismail, Thm 1.1 row 2, all t >= e), |rho(t)| <= rho_max(t); zeros with |u| > g0/2 (including the mirror
    ordinates gamma < 0) crudely by N(t) <= t log(t+10).  For DH the density is log(5t/2pi)/(2pi) and
    |S_H| <= S_H is an explicit HYPOTHESIS of the control section."""
    C = v.Cv(hmax)
    B = lambda u: C**2/u**4
    if kind == 'zeta':
        dens = np.log((g0+U)/(2*np.pi))/(2*np.pi); Sm = E_max(g0+U); rh = 0.0; dS = 0.3
    else:
        dens = np.log(5*(g0+U)/(2*np.pi))/(2*np.pi); Sm = S_H; rh = 0.0; dS = 0.0
    # smooth part, both sides:  int_U^{g0/2} B(u) [dens + u/(2 pi g0)] du  (log((g0+u)/2pi) <= 2pi dens + u/g0)
    main = 2*(dens*C**2/(3*U**3) + C**2/(2*np.pi*g0*2*U**2))
    # S + rho part (Stieltjes, integration by parts, B decreasing): sup|E| (B(U) + int |B'|) = 2 sup|E| B(U)
    # plus growth of S_max on the right: int_U^inf dS (u/g0) |B'(u)| du = dS*4C^2/(3 g0 U^3)
    Sterm = 2*(Sm + rh)*2*B(U) + dS*4*C**2/(3*g0*U**3)
    # boundary at |u| = g0/2 (left side) and all zeros with |u| >= g0/2: count <= N(3 g0/2) + mirror
    far = 16*C**2*np.log(g0/2)/g0**3                                   # (iii) |gamma| < g0/2
    far += (32*C**2/(27*g0**3))*(np.log(1.5*g0)/3 + 1/9)                  # (iv) gamma <= -g0/2:  4C^2 int_{g0/2}^inf t log t (t+g0)^-5 dt
    return main + Sterm + far, C

# ----------------------------------------------------------------------------------------------
# certified domination on the line, |u| <= U
# ----------------------------------------------------------------------------------------------
def certified_LP(vs, fam, cost, U, delta_c=5e-4, safety=1.02, bands=((6,1e-4),(12,5e-5),(20,2e-5),(30,1e-5),(60,5e-6),(1e9,1e-3))):
    """Step 1: LP on the coarse grid (exact node values, multiplicative safety on k_s):
           minimise cost.c  s.t.  safety*k_s(u_i) <= sum_j c_j k_j(u_i),  c >= 0.
       Step 2: rigorous verification on an adaptive fine grid of [-U,U] (cells of width delta(u)) with the
       Lipschitz cell bounds  k_s <= (|vhat_s(u_i)| + lam_s(u_i) delta/2)^2,
                              k_j >= (max(|vhat_j(u_i)| - lam_j(u_i) delta/2, 0))^2,
       lam(u) = min(||t v||_1, ||(t v)''||_1 / (|u| - delta/2)^2).  c is scaled by the largest cell ratio
       so that the domination holds on every cell.  Returns (c, scale, cost.c)."""
    ug = np.arange(-U, U + delta_c/2, delta_c)
    ks = vs.kline(ug); K = np.array([v.kline(ug) for v in fam])
    res = linprog(cost, A_ub=-K.T, b_ub=-safety*ks, bounds=[(0, None)]*len(fam), method='highs')
    if not res.success: return None, None, None
    c = res.x.copy(); c[c < 0] = 0
    Ts, Dts = vs.T1(0.0), vs.D2t(); Tj = np.array([v.T1(0.0) for v in fam]); Dtj = np.array([v.D2t() for v in fam])
    scale = 1.0; lo = 0.0; worst = None
    for (hi, d) in bands:
        if lo >= U: break
        hi = min(hi, U)
        for sgn in (1, -1):
            u = sgn*np.arange(lo + d/2, hi, d)               # cell centres
            au = np.maximum(np.abs(u) - d/2, 1e-9)
            ls = np.minimum(Ts, Dts/au**2); As = np.abs(vs.vhat(u + 0j)); up = (As + ls*d/2)**2
            low = np.zeros_like(u)
            for j, v in enumerate(fam):
                if c[j] <= 0: continue
                lj = np.minimum(Tj[j], Dtj[j]/au**2)
                low += c[j]*np.maximum(np.abs(v.vhat(u + 0j)) - lj*d/2, 0)**2
            r = np.where(low > 0, up/np.where(low > 0, low, 1), np.inf)
            i = int(np.argmax(r))
            if r[i] > scale: scale, worst = float(r[i]), (float(u[i]), float(up[i]), float(low[i]))
        lo = hi
    if not np.isfinite(scale): return None, None, worst
    c = c*scale*(1 + 1e-12)
    return c, scale, float(c @ cost)

# ----------------------------------------------------------------------------------------------
# defect map and excluded region
# ----------------------------------------------------------------------------------------------
def defect_map(vs, fam, c, ugrid, hgrid):
    """2D(u,h') = 2K_s - 2 sum c_j K_j on the grid (the factor 2 = the two zeros rho, 1-conj(rho))."""
    U, H = np.meshgrid(ugrid, hgrid, indexing='ij')
    D = 2*vs.K(U, H)
    for cj, v in zip(c, fam):
        if cj > 0: D -= 2*cj*v.K(U, H)
    return D

def lipschitz_D(vs, fam, c, hmax):
    """Lipschitz constant of 2D in (u,h') (sup norm on partials) for h' <= hmax:
       |dK/du|, |dK/dh'| <= 2 ||t v e^{h' t}||_1 ||v e^{h' t}||_1 ."""
    lip = 2*vs.T1(hmax)*vs.N1(hmax)
    for cj, v in zip(c, fam):
        if cj > 0: lip += cj*2*v.T1(hmax)*v.N1(hmax)
    return 2*lip

# ----------------------------------------------------------------------------------------------
# Davenport-Heilbronn coefficients
# ----------------------------------------------------------------------------------------------
def dh_lambda(N):
    kap = (np.sqrt(10-2*np.sqrt(5))-2)/(np.sqrt(5)-1)
    cper = np.array([0.0, 1.0, kap, -kap, -1.0]); nn = np.arange(N+1); c = cper[nn % 5]; c[0] = 0
    LamH = c*np.log(np.maximum(nn, 1))
    for d in range(1, N+1):
        if LamH[d] == 0: continue
        ks = np.arange(2, N//d+1); LamH[d*ks] -= LamH[d]*c[ks]
    return nn[2:].astype(float), LamH[2:], kap
