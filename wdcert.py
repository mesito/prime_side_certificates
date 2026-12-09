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
# ----------------------------------------------------------------------------------------------
# floating-point model (Section 8.5 of the paper).  IEEE-754 binary64, round to nearest: + - * / sqrt carry a relative
# error <= U_RND.  Hypothesis (F), checked by test_libm.py: the numpy/libm real functions exp, log, sin, cos, sinh, cosh,
# hypot carry a relative error <= ETA (relative to the exact value at the floating input); complex exp and sinh
# (computed componentwise as products of two such values) carry a componentwise relative error <= ETA_C, hence a
# normwise relative error <= ETA_C; complex division a normwise relative error <= DIV_C.
# ----------------------------------------------------------------------------------------------
U_RND = 2.0**-53
ETA = 4*U_RND
ETA_C = 2*ETA + 2*U_RND
DIV_C = 8*U_RND
PSI_REL = 1e-25     # (F)(iii): relative error of the 30-digit value of Psi(g0) = Re psi(1/4 + i g0/2) - log pi (DH: Re psi(3/4 + i g0/2) + log(5/pi)),
                    # checked against 60 digits at every use
def gam(n): return n*U_RND/(1 - n*U_RND)
def up(x, n=8): return x*(1 + gam(n))
def nsum(m, ops=2):
    """n for up(S~, n) with S~ a computed sum of m non-negative terms, each term computed with relative error at most
    ops*u (a library function counts 4, i.e. eta = 4u; an exponential also 2.02|x| for the rounding of its argument, see
    exp_ops), the additions in ANY order.  Every term passes through at most k = m - 1 + ops relative perturbations
    1 + d_i with sum of |d_i| <= k u, and prod(1 - |d_i|) >= 1 - sum |d_i| (Weierstrass), so S~ >= (1 - k u) S, i.e.
    S <= (1 + gam(k)) S~ for every k with k u < 1.  up(S~, k + 3) >= (1 + gam(k)) S~ including its own two roundings
    (gam(k+3) - gam(k) >= 3u >= 2u + 4u gam(k+3)), hence n = m + ops + 2."""
    return int(m) + int(ops) + 2

def exp_ops(x):
    """relative error, in units of u, of a computed e^x~ (or sinh, cosh) whose argument carries <= 2 roundings:
    the library error 4 (eta = 4u) and |e^x~ / e^x - 1| <= 2.02 u |x|"""
    return 4 + int(np.ceil(2.02*float(np.max(np.abs(x)))))

def small_q_err(qmax, L):
    """|E(q) - E(0)| for |q| <= qmax, E(q) = int_{-L/2}^{L/2} e^{qt} dt (even): |e^z - 1 - z| <= |z|^2/2 e^{|z|} gives
    <= qmax^2 L^3/24 e^{qmax L/2} (rounded up)"""
    return up(qmax*qmax*L**3/24*np.exp(qmax*L/2), 16)          # rounding-safe upper bound of a positive computed expression of <= n operations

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
        self._rep()
    def _rep(self):
        # The kernel is DEFINED by its stored doubles (a, b, hv, L), taken as exact reals: v(t) = (a cosh hv t + b sinh hv t) cos^2(pi t/L).
        # Its computed exponential-sum representation has coefficients kappa~ = kappa (1 + d), |d| <= u (one addition), and exponents
        # c~ = c except for the imaginary parts +-theta~, |theta~ - theta| <= gam(2) theta (np.pi and one division).
        self.dth = gam(2)*2*np.pi/self.L*1.0000001
        self.dc = np.where(np.abs(self.c.imag) > 0, self.dth, 0.0)
        self.rho_rep = U_RND + (3 + np.pi)*gam(2)*1.01     # relative error of a term kappa c^m t^p e^{ct}, m <= 3, |t| <= L/2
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
        return float(self._deriv().autocorr(np.array([0.0]))[0])
    def _deriv(self):
        d = TestFn.__new__(TestFn); d.a, d.b, d.hv, d.L = self.a, self.b, self.hv, self.L
        d.coef = self.coef*self.c; d.c = self.c.copy()
        d.dth, d.dc = self.dth, self.dc; d.rho_rep = self.rho_rep + gam(3)   # kappa c: one product, c carries the theta error
        return d
    def norm2_up(self):
        return up(self.norm2() + float(self.autocorr_err(np.array([0.0]))[0]), 2)
    def dnorm2_up(self):
        d = self._deriv(); return up(d.norm2() + float(d.autocorr_err(np.array([0.0]))[0]), 2)
    # ---- certified floating-point error bounds of the closed forms (Section 8.5) ----------------------------------
    def vhat_err(self, w):
        """absolute bound for |fl(vhat(w)) - vhat(w)|, vhat of the kernel defined by (a, b, hv, L), w = u - i h' exact.
        E(q) = int_{-L/2}^{L/2} e^{qt} dt is entire with |E'(zeta)| <= (L^2/4) e^{|Re zeta| L/2}.  The code evaluates
        2 sinh(z~)/q~, z~ = fl(q~ L/2), q~ = fl(c~ + i w);  with q^ := 2 z~/L (exact) one has fl(2 sinh z~/q~) = E(q^)(1+r),
        |r| <= ETA_C + DIV_C + 2u (sinh componentwise => normwise relative; q^/q~ = 1 + O(u)), and |q^ - q| <= gam(3)|q| + dc
        (dc = error of the exponent c~, nonzero only for the +-i theta terms).  Hence
           |fl(E) - E(q)| <= dq (L^2/4) e^{(|Re q| + dq) L/2} + r |fl(E)|/(1 - r)   (no 1/|q| amplification),
        and for |q~| < 1e-12, where the code returns L = E(0), an extra |E(q) - L| <= |q|^2 L^3/24 e^{|q| L/2}, |q| <= |q~| + dq
        (E is even: E(q) - L = int (e^{qt} - 1 - qt) dt).  The coefficients carry a
        relative u, the products kappa E one rounding per component and the 5 complex additions gam(5) componentwise."""
        w = np.asarray(w, dtype=complex); L = self.L
        r = 1.01*(ETA_C + DIV_C + 2*U_RND)
        tot = np.zeros(w.shape); S = np.zeros(w.shape); X = 0.0
        for k in range(len(self.c)):
            q = self.c[k] + 1j*w; aq = np.abs(q)
            dq = gam(3)*aq*1.001 + self.dc[k]
            xB = (np.abs(q.real) + dq)*L/2; X = max(X, float(np.max(xB)))
            B = (L*L/4)*np.exp(xB)
            Ek = np.abs(self._E(q, L))
            errE = dq*B + r*Ek/(1 - r)
            errE = errE + np.where(aq < 1e-12, small_q_err(aq + dq, L), 0.0)   # code returns L = E(0) for |q~| < 1e-12
            kap = abs(self.coef[k])
            tot = tot + kap*(1 + U_RND)*errE + U_RND*kap*Ek
            S = S + kap*Ek
        tot = tot + (np.sqrt(2)*gam(7) + U_RND)*S
        return up(tot, nsum(len(self.c) + 1, 14 + exp_ops(X)))
    def K_err(self, u, hp):
        """absolute bound for |fl(2 K_v(u,hp)) - 2 K_v(u,hp)|, 2K = 2 Re[vhat(w) vhat(-w)], w = u - i hp.
        |V1 V2 - fl V1 fl V2| <= |fl V1| d2 + |fl V2| d1 + d1 d2; the complex product adds gam(2)|V1||V2| to its real part."""
        w = np.asarray(u, dtype=float) - 1j*np.asarray(hp, dtype=float)
        V1, V2 = np.abs(self.vhat(w)), np.abs(self.vhat(-w)); d1, d2 = self.vhat_err(w), self.vhat_err(-w)
        return up(2*(V1*d2 + V2*d1 + d1*d2 + gam(2)*V1*V2), nsum(4, 4))
    def autocorr_err(self, x):
        """absolute bound for |fl(g(x)) - g(x)| at exact x >= 0 (g of the kernel defined by (a, b, hv, L)).
        g(x) = Re sum_{k,l} kappa_k kappa_l e^{-c_l x} F(s_kl; x),  F(s; x) = int_{x-L/2}^{L/2} e^{st} dt  (s = c_k + c_l),
        |dF/ds| <= (L - x)(L/2) e^{|Re s| L/2}.  The code evaluates (e^{sL/2} - e^{s(x - L/2)})/s: the two exponentials carry
        ETA_C plus argument roundings, the difference one rounding, the quotient DIV_C; s~ = 0 exactly iff s = 0 (then F = L - x).
        The exponent errors dc enter through ds <= dc_k + dc_l + u|s| and d(c_l x) <= (dc_l + u|c_l|) x."""
        x = np.abs(np.asarray(x, dtype=float)); L = self.L
        out = np.zeros(x.shape); m = x < L; xm = x[m]; S = np.zeros(xm.shape)
        r = 1.01*(ETA_C + 3*U_RND)
        for k in range(len(self.c)):
            for l in range(len(self.c)):
                ck, cl = self.c[k], self.c[l]; s_ = ck + cl; kk = abs(self.coef[k]*self.coef[l])
                e1 = np.abs(np.exp(-cl*xm)); de1 = (self.dc[l] + 2*U_RND*abs(cl))*xm
                b1 = np.exp((abs(cl.real))*xm + de1)          # bound of |e^{-c_l x}| on the perturbation segment
                if abs(s_) < 1e-12:
                    F = L - xm; dF = U_RND*np.abs(F)
                    errT = kk*(np.abs(F)*(de1*b1 + r*e1) + b1*dF)
                    Tm = kk*e1*np.abs(F)
                else:
                    ea = abs(np.exp(s_*L/2)); eb = np.abs(np.exp(s_*(xm - L/2)))
                    F = np.abs((np.exp(s_*L/2) - np.exp(s_*(xm - L/2)))/s_)
                    ds = self.dc[k] + self.dc[l] + 2*U_RND*abs(s_)
                    sens = ds*(L - xm)*(L/2)*np.exp((abs(s_.real) + ds)*L/2)
                    ev = (r*(ea + eb) + 3*U_RND*abs(s_)*L*(ea + eb))/abs(s_) + DIV_C*F*1.01
                    errF = sens + ev
                    Fb = F + errF
                    errT = kk*(Fb*(de1*b1 + r*e1) + b1*errF)
                    Tm = kk*e1*F
                out_m = errT + 3*U_RND*Tm*1.01
                S = S + out_m*0 + Tm
                out[m] = out[m] + out_m
        out[m] = out[m] + np.sqrt(2)*gam(36)*S
        # representation: |g_rep - g| <= 2 ||v_rep - v||_2 ||v||_2 + ||v_rep - v||^2, ||v_rep - v||_2 <= rho_rep ||A||_2, A = sum |kappa| e^{Re c t}
        A2 = 0.0
        for k in range(len(self.c)):
            for l in range(len(self.c)):
                a_ = (self.c[k] + self.c[l]).real; A2 += abs(self.coef[k]*self.coef[l])*(2*np.sinh(a_*L/2)/a_ if abs(a_) > 1e-14 else L)
        X = float(np.max(np.abs(self.c.real)))*L + 1.0                     # bounds every exponent of this routine
        A2u = up(A2, nsum(len(self.c)**2, 8 + exp_ops(X)))
        dv = self.rho_rep*np.sqrt(A2u)
        out = out + 2*dv*np.sqrt(A2u) + dv*dv
        return up(out, nsum(len(self.c)**2 + 3, 20 + exp_ops(X)))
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
        """certified upper bound for int_{-L/2}^{L/2} |f|, f = Re sum kappa t^p e^{ct} a REAL function given by its terms:
        trapezoid on NGRID points + L h M1/4 (Lipschitz) + relative gam(NGRID + 4) (summation of positive terms, any order)
        + L * sum_k |kappa_k| (L/2)^p e^{|Re c_k| L/2} * (representation + evaluation error per point)."""
        L = self.L; t = np.linspace(-L/2, L/2, self.NGRID); h = t[1] - t[0]
        f = np.zeros_like(t, dtype=complex); M1 = 0.0; A = 0.0
        for (kap, c, p) in terms:
            f += kap*t**p*np.exp(c*t)
            ab = abs(kap)*(L/2)**p*np.exp(abs(c.real)*L/2)
            M1 += abs(kap)*(abs(c)*(L/2)**p + (p*(L/2)**(p-1) if p > 0 else 0.0))*np.exp(abs(c.real)*L/2)
            A += ab*(1 + 1.5*abs(c)*L*U_RND)
        val = float(np.trapezoid(np.abs(f.real), t))
        per_point = self.rho_rep + ETA_C + 4*U_RND + 1.5*U_RND*max(abs(c) for (_, c, _) in terms)*L + gam(2*len(terms) + 2)
        # the trapezoid is a sum of NGRID - 1 non-negative terms of <= 3 roundings each (any order of the additions);
        # A and M1 are sums of len(terms) non-negative terms
        XA = max(abs(c.real) for (_, c, _) in terms)*L/2
        return up(val*(1 + gam(nsum(self.NGRID - 1, 3))) + L*h*M1*(1 + 1e-9)/4 + L*A*(1 + gam(nsum(len(terms), 8 + exp_ops(XA))))*per_point, 12)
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
        val += self._edge_val(cs)
        return up(val, 4)
    def _edge_val(self, cs):
        # |f2(L/2)| + |f2(-L/2)| (second derivative) for f = sum kappa e^{cs t}, with representation / evaluation error
        L = self.L; tot = 0.0
        for e in (L/2, -L/2):
            tot += abs(sum(self.coef[k]*cs[k]**2*np.exp(cs[k]*e) for k in range(len(cs))))
        A = sum(abs(self.coef[k])*abs(cs[k])**2*np.exp(abs(cs[k].real)*L/2) for k in range(len(cs)))
        XA = float(np.max(np.abs(cs.real)))*L/2; XC = float(np.max(np.abs(cs)))*L/2     # exponents; |argument| (complex products)
        return up(tot + 2*A*(1 + gam(nsum(len(cs), 6 + exp_ops(XA))))*(self.rho_rep + ETA_C + (6 + 3.03*XC)*U_RND + gam(14)), 8)
    def D3t(self, hp):
        # |d/du vhat(u - i hp)| <= D3t(hp)/|u|^3,  D3t = L1 norm of (t f)-triple-prime + jumps of (t f)'' = (L/2)|f''(+-L/2)|
        cs = self.c + hp; L = self.L
        val = self._rignorm([(self.coef[k]*cs[k]**3, cs[k], 1) for k in range(len(cs))] + [(3*self.coef[k]*cs[k]**2, cs[k], 0) for k in range(len(cs))])
        val += (L/2)*self._edge_val(cs)
        return up(val, 4)
    # ---- Lipschitz constants in c of the Fourier constants (Lemma 5.2) ------------------------------------------------
    # For |c| <= H:  d^n/dt^n (t^p v e^{ct}) = sum_m C(n,m) c^m e^{ct} d^{n-m}/dt^{n-m}(t^p v)  (Leibniz), and e^{ct} <= e^{Ht} + e^{-Ht},
    # so  sup_{|c|<=H} ||d^n(t^p v e^{ct})||_1 <= sum_{s=+-H} sum_m C(n,m) H^m || d^{n-m}(t^p v) e^{st} ||_1 ,
    # each norm being that of a REAL function; nothing is assumed about cancellation between the exponentials of v.
    def _dpoly_terms(self, p, j, s_):
        """terms of  d^j/dt^j (t^p v) * e^{s t}:  d^j (t^p e^{ck t}) = sum_i C(j,i) p!/(p-i)! t^{p-i} ck^{j-i} e^{ck t}"""
        from math import comb, factorial
        T = []
        for k in range(len(self.c)):
            for i in range(0, min(p, j) + 1):
                T.append((self.coef[k]*comb(j, i)*(factorial(p)//factorial(p - i))*self.c[k]**(j - i), self.c[k] + s_, p - i))
        return T
    def _lipc(self, p, n, H):
        """sup_{|c|<=H} || d^n/dt^n (t^p v e^{ct}) ||_1  (rigorous upper bound)"""
        from math import comb
        tot = 0.0
        for s_ in (H, -H):
            for m in range(0, n + 1):
                tot += comb(n, m)*H**m*self._rignorm(self._dpoly_terms(p, n - m, s_))
        return up(tot, nsum(2*(n + 1), 10))
    def _edge2(self, H):
        # sup_{|c|<=H} (|f2(L/2)| + |f2(-L/2)|), f = v e^{ct}: v = v1 = 0 at the ends, so f2(+-L/2) = v2(+-L/2) e^{+-cL/2}
        return up(self._edge_val(self.c)*np.exp(H*self.L/2), 4)
    def _supc(self, fn, lipu, H, ngrid=41):
        cs = np.linspace(-H, H, ngrid); dc = (cs[1] - cs[0])*(1 + 1e-12)
        return up(max(fn(c) for c in cs) + (dc/2)*lipu, 4)
    def N1s(self, H): return max(self.N1(H), self.N1(-H))          # convex in c
    def T1s(self, H): return max(self.T1(H), self.T1(-H))          # convex in c
    # c-derivatives: D2 -> ||(t v e^{ct})2||, D2t -> ||(t^2 v e^{ct})2||, D3 -> ||(t v e^{ct})3|| + (L/2) edge, D3t -> ||(t^2 v e^{ct})3|| + (L/2)^2 edge
    def D2s(self, H): return self._supc(self.D2, self._lipc(1, 2, H), H)
    def D2ts(self, H): return self._supc(self.D2t, self._lipc(2, 2, H), H)
    def D3s(self, H): return self._supc(self.D3, self._lipc(1, 3, H) + (self.L/2)*self._edge2(H), H)
    def D3ts(self, H): return self._supc(self.D3t, self._lipc(2, 3, H) + (self.L/2)**2*self._edge2(H), H)
    def T2(self, hp):
        return self._rignorm(self._terms(hp, 2))
    def Cv(self, hmax=0.5, ngrid=41):
        """C_v >= sup_{|c| <= hmax} D2(c): grid maximum + (dc/2) * sup_c ||(t v e^{ct})2||_1 (Lipschitz constant in c, Lemma 5.2)."""
        cs = np.linspace(-hmax, hmax, ngrid); dc = (cs[1] - cs[0])*(1 + 1e-12)
        return up(max(self.D2(c) for c in cs) + (dc/2)*self._lipc(1, 2, hmax), 4)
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

def eps_phase(g0, r=5e-4):
    """bound for the circular distance d_2pi(theta~, theta) of ddphase.cos_phase (Section 8.1): anchor (interval enclosure)
    1.01*2pi u^2 + 1e-26; g0 log(1+x) in double words with relative error <= 16.3 u^2 (division 3.5u^2, Horner 4.11u^2,
    last product 7u^2, product by g0 1.51u^2); addition of the anchor 3.01u^2 (g0 r + 2pi); first reduction step: six
    double-word additions with results <= 2^27 2pi, <= 6*3.01u^2*2^27*2pi < 2e-22, and k |T - 2pi| < 1e-29; second step:
    three additions with results <= 2^8 2pi, < 2e-27; the high part is then in [-2^-30, 2pi + 2^-30] (asserted in the
    code), so the final rounding and the shift by TP_hi add <= u(2pi + 2^-30) + u 2pi + |2pi - TP_hi| < 6 pi u.
    Hence 1.01 (6 pi u + 24 u^2 g0 r) + 1e-20."""
    return 1.01*(6*np.pi*U_RND + 24*U_RND**2*g0*r) + 1e-20

EPS_W = 1.01*(ETA + 2*U_RND)          # relative error of w~_n = fl(fl(log p)/fl(sqrt n)) under (F)
def sum_upper(S_computed, m):
    """upper bound for sum_n w_n (exact weights) from a computed sum of m positive computed terms w~_n in ANY order of
    additions: |S~ - sum w~| <= gam(m-1) sum w~ and w~ = w(1 + d), |d| <= EPS_W, so
    max(sum w, sum w~) <= S~/((1 - gam(m-1))(1 - EPS_W)^2)  (rounded up)"""
    return up(S_computed/((1 - gam(max(int(m) - 1, 1)))*(1 - EPS_W)**2), 8)

class PrimeSide:
    """holds Lambda(n)/sqrt(n) and log n for n <= e^L (or a pre-binned measure); evaluates W_prime(v, g0).
    For a centre g0 the prime side is first binned:  M_b = sum_n w_n cos(g0 log n) * (linear hat weights of log n
    on the grid x_b = b dx);  then  W_prime(v) = -2 sum_b M_b g_v(x_b)  is exactly  -2 sum_n w_n cos(g0 log n) g_v^{lin}(log n)
    with g_v^{lin} the piecewise-linear interpolant, whose error is <= (dx^2/8) ||v'||_2^2 per term.  W_prime returns a
    certified error bound under the floating-point model (F) (Section 8.5)."""
    def __init__(self, L, n=None, Lam=None, dx=2e-5, chunk=4_000_000):
        self.L = L; self.dx = dx; self.nb = int(np.ceil(L/dx)) + 2
        self.wsum = None; self._meas = {}; self.chunk = chunk; self.A = None; self.nchunks = 1; self.xmax = L
        if n is not None:
            self.n = np.asarray(n, dtype=float); self.logn = np.log(self.n); self.w = Lam/np.sqrt(self.n); self.wsum = sum_upper(float(np.sum(np.abs(self.w))), len(self.n))
            self.nchunks = int(np.ceil(len(self.n)/chunk)) + 1
            self.A = np.zeros(self.nb)                       # binned |w| (no phase): gives the effective weight sums per support
            for i0 in range(0, len(self.logn), chunk):
                x = self.logn[i0:i0+chunk]; m = x < self.L; self.accumulate(self.A, x[m], np.abs(self.w[i0:i0+chunk][m]))
            self.Acum = np.cumsum(self.A)
            # every computed term w~ fl(1-f), w~ f passes through <= len(n) + nb + nchunks + 2 roundings (products, bincount,
            # chunk additions, cumsum), so Acum[b] >= (1 - gam(m_path)) (1 - u)^2 sum of the w~ concerned
            self.mpath = len(self.n) + self.nb + self.nchunks + 4
    def bin_measure(self, g0):
        M = np.zeros(self.nb); chunk = self.chunk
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
    def set_measure(self, g0, M, wsum, nchunks=1, xmax=None, mpath=None):
        """pre-binned measure; wsum is the COMPUTED sum of the weights, mpath the largest number of additions on the path of
        one term in that sum (stream_1e21: segment length + number of segments + 2); the stored bound is an upper bound"""
        self._meas[g0] = M; self.wsum = sum_upper(wsum, mpath) if mpath else wsum; self.nchunks = nchunks; self.xmax = xmax if xmax is not None else self.L
    def wsum_eff(self, Lv):
        """sum of |w_n| over the n whose hat weights touch a node x_b < Lv (only these see a nonzero g_v^{lin})"""
        if self.A is None: return self.wsum
        b = min(int(np.ceil(Lv/self.dx)) + 2, self.nb - 1)
        return min(self.wsum, up(float(self.Acum[b])/((1 - gam(self.mpath))*(1 - U_RND)**2*(1 - EPS_W)**2), 8))
    def W_prime(self, v, g0):
        M = self.measure(g0); dx = self.dx
        xg = np.arange(self.nb)*dx; m = xg < v.L
        gx = v.autocorr(xg[m]); Mm = M[m]
        val = -2.0*float(np.sum(Mm*gx))
        n2 = v.norm2_up(); d2 = v.dnorm2_up(); ws = self.wsum_eff(v.L)
        Nmax = 2*dx*np.exp(self.xmax + dx)*(1 + dx) + 2                 # integers n with log n in a bin's support
        e_int = 2*ws*(dx**2/8)*d2                                      # interpolation
        e_w = 2*ws*n2*((ETA + 2*U_RND) + (ETA + eps_phase(g0)) + 3*U_RND)   # Lambda(n)/sqrt n, cos(theta~), products
        e_pos = 2*ws*np.sqrt(n2*d2)*((ETA + 2*U_RND)*self.xmax*1.01 + U_RND*v.L)   # log n and node roundings (|g'| <= ||v|| ||v'||)
        e_acc = 2*ws*n2*gam(int(Nmax) + 2*self.nchunks + 4)               # bin accumulation (sequential sums)
        e_g = 2*up(float(np.sum(np.abs(Mm)*v.autocorr_err(xg[m]))), nsum(len(Mm), 2))          # evaluation of g_v at the nodes
        e_dot = 2*gam(len(Mm) + 2)*up(float(np.sum(np.abs(Mm*gx))), nsum(len(Mm), 2))          # final dot product
        err = up(e_int + e_w + e_pos + e_acc + e_g + e_dot, nsum(6, 12))
        self.last_err = dict(interp=e_int, weights=e_w, position=e_pos, accum=e_acc, g_eval=e_g, dot=e_dot)
        return val, err

def W_arch(v, g0, kind='zeta'):
    """(1/2pi) int |vhat(u)|^2 Psi(g0+u) du with Psi(r) = Re psi(1/4+ir/2) - log pi (zeta) or
       Re psi(3/4+ir/2) + log(5/pi) (DH).  Exact value Psi(g0)||v||_2^2 plus an error bounded through
       |Psi'| <= 3/|r| on |u| <= g0/2 and |Psi'| <= 10 elsewhere (Lemma 8.1), plus the floating-point errors."""
    import mpmath as _mp
    def _Psi(dps):
        with _mp.workdps(dps):                              # local precision context (no global side effect)
            if kind == 'zeta': return _mp.re(_mp.digamma(_mp.mpc(0.25, 0.5*g0))) - _mp.log(_mp.pi)
            return _mp.re(_mp.digamma(_mp.mpc(0.75, 0.5*g0))) + _mp.log(5/_mp.pi)
    P30, P60 = _Psi(30), _Psi(60); Psi = float(P30)
    with _mp.workdps(60): assert abs(P30 - P60) <= PSI_REL*abs(P60), 'Psi(g0): 30-digit and 60-digit values disagree'   # (F)(iii) consistency check
    n2c = v.norm2(); n2 = v.norm2_up(); d2 = v.dnorm2_up()
    err = (6.0/g0)*np.sqrt(n2*d2) + 20*v.D2(0.0)**2/(np.pi*g0**2) + abs(Psi)*float(v.autocorr_err(np.array([0.0]))[0]) + (3*U_RND + PSI_REL)*abs(Psi)*n2
    return Psi*n2c, up(err, 12)

def W_poles(v, g0):
    """Ghat(i/2) + Ghat(-i/2) = 2 Re[ vhat(i/2 - g0) vhat(g0 - i/2) ]; returned as (0, rigorous bound)
       since |vhat(i/2 - g0)| <= D2(1/2)/g0^2 and |vhat(g0 - i/2)| <= D2(-1/2)/g0^2."""
    return 0.0, up(2*v.D2(0.5)*v.D2(-0.5)/g0**4, 6)

def W_total(v, g0, ps, kind='zeta'):
    wp, wpe = ps.W_prime(v, g0); wa, wae = W_arch(v, g0, kind=kind)
    wpol, wpole = W_poles(v, g0) if kind == 'zeta' else (0.0, 0.0)
    e_sum = gam(2)*(abs(wp) + abs(wa) + abs(wpol))                       # the two final additions
    return wp + wa + wpol, up(wpe + wae + wpole + e_sum, 4), dict(prime=wp, arch=wa, poles=wpol, err_prime=wpe, err_arch=wae, err_poles=wpole, err_sum=e_sum)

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
def tail_bound(v, g0, U, hmax=0.5, kind='zeta', S_H=(0.5, 10.0)):
    """Rigorous bound for  sum over all zeros rho (on or off the line, 0 <= |Re rho - 1/2| <= hmax) with
    |gamma - g0| > U  of  |contribution of rho to the explicit formula|.
    Per zero: |K_v(u,h')| <= B(u) := C^2/u^4,  C = max_{|h'| <= hmax} ||(v e^{h' t})''||_1  (two integrations by parts).
    Zeros with |u| <= g0/2 are counted with N(t) = (t/2pi)log(t/2pi e) + 7/8 + S(t) + rho(t), |S| <= S_max(t)
    (Ismail, Thm 1.1 row 2, all t >= e), |rho(t)| <= rho_max(t); zeros with |u| > g0/2 (including the mirror
    ordinates gamma < 0) crudely by N(t) <= t log(t+10).  For DH the density is log(5t/2pi)/(2pi) and the error of the
    zero count is bounded by the explicit HYPOTHESIS 11.1 of the control section, |E_f(t)| <= A log t + B (t >= 10),
    S_H = (A, B): sup over the window edge A log(g0+U) + B, and growth A log((g0+u)/(g0+U)) <= A u/g0 on the right."""
    C = v.Cv(hmax)
    B = lambda u: C**2/u**4
    if kind == 'zeta':
        dens = np.log((g0+U)/(2*np.pi))/(2*np.pi); Sm = E_max(g0+U); rh = 0.0; dS = 0.3
    else:
        A_H, B_H = S_H
        dens = np.log(5*(g0+U)/(2*np.pi))/(2*np.pi); Sm = A_H*np.log(g0 + U) + B_H; rh = 0.0; dS = A_H
    # smooth part, both sides:  int_U^{g0/2} B(u) [dens + u/(2 pi g0)] du  (log((g0+u)/2pi) <= 2pi dens + u/g0)
    main = 2*(dens*C**2/(3*U**3) + C**2/(2*np.pi*g0*2*U**2))
    # S + rho part (Stieltjes, integration by parts, B decreasing): sup|E| (B(U) + int |B'|) = 2 sup|E| B(U)
    # plus growth of S_max on the right: int_U^inf dS (u/g0) |B'(u)| du = dS*4C^2/(3 g0 U^3)
    Sterm = 2*(Sm + rh)*2*B(U) + dS*4*C**2/(3*g0*U**3)
    # boundary at |u| = g0/2 (left side) and all zeros with |u| >= g0/2: count <= N(3 g0/2) + mirror
    far = 16*C**2*np.log(g0/2)/g0**3                                   # (iii) |gamma| < g0/2
    far += (32*C**2/(27*g0**3))*(np.log(1.5*g0)/3 + 1/9)                  # (iv) gamma <= -g0/2:  4C^2 int_{g0/2}^inf t log t (t+g0)^-5 dt
    return up(main + Sterm + far, 40), C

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
