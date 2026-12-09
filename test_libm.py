"""test_libm.py -- empirical check of hypothesis (F) of Section 8.5 on this machine (numpy + libm):
maximal relative error, in units of u = 2^-53, of the double-precision functions used by the certificate, against
40-digit mpmath values, on random arguments in the ranges that occur in the computations.  Hypothesis (F) assumes
<= 4u (real functions, hypot), <= 10u componentwise (complex exp, sinh), <= 8u normwise (complex division)."""
import numpy as np, mpmath as mp, platform, sys
mp.mp.dps = 40
U = 2.0**-53
rng = np.random.default_rng(2026)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
def rel(c, e):
    """relative error of the computed double c w.r.t. the 40-digit value e, evaluated in 40-digit arithmetic"""
    c = mp.mpf(float(c)) if not isinstance(e, mp.mpc) else mp.mpc(complex(c))
    return float(abs(c - e)/abs(e)) if e != 0 else float(abs(c))
res = {}
def run(name, xs, fnp, fmp, comp=False):
    worst = 0.0
    vals = fnp(xs)
    for x, c in zip(xs, vals):
        e = fmp(x)
        if comp:
            e = mp.mpc(e); er, ei = mp.re(e), mp.im(e)
            w = max(float(abs(mp.mpf(c.real) - er)/abs(er)) if er != 0 else 0.0, float(abs(mp.mpf(c.imag) - ei)/abs(ei)) if ei != 0 else 0.0)
        else:
            w = rel(c, e)
        worst = max(worst, w)
    res[name] = worst/U
    print(f'{name:28s} max error {worst/U:6.3f} u   ({len(xs)} arguments)', flush=True)
x = rng.uniform(-30, 30, N);                run('exp  [-30,30]', x, np.exp, lambda t: mp.exp(mp.mpf(t)))
run('sinh [-30,30]', x, np.sinh, lambda t: mp.sinh(mp.mpf(t))); run('cosh [-30,30]', x, np.cosh, lambda t: mp.cosh(mp.mpf(t)))
y = rng.uniform(-800, 800, N);              run('sin  [-800,800]', y, np.sin, lambda t: mp.sin(mp.mpf(t))); run('cos  [-800,800]', y, np.cos, lambda t: mp.cos(mp.mpf(t)))
p = np.unique(rng.integers(2, 13_000_000_000, N)).astype(float); run('log  [2,1.3e10]', p, np.log, lambda t: mp.log(mp.mpf(t)))
th = rng.uniform(0, 2*np.pi, N);            run('cos  [0,2pi) (phases)', th, np.cos, lambda t: mp.cos(mp.mpf(t)))
z = rng.uniform(-20, 20, N) + 1j*rng.uniform(-400, 400, N)
run('complex sinh (componentwise)', z, np.sinh, lambda t: mp.sinh(mp.mpc(t)), comp=True)
run('complex exp  (componentwise)', z, np.exp, lambda t: mp.exp(mp.mpc(t)), comp=True)
run('hypot = |z|', z, np.abs, lambda t: abs(mp.mpc(t)))
w = rng.uniform(-50, 50, N) + 1j*rng.uniform(-50, 50, N); q = rng.uniform(-30, 30, N) + 1j*rng.uniform(-30, 30, N)
worst = 0.0
for a_, b_, c in zip(w, q, w/q):
    e = mp.mpc(a_)/mp.mpc(b_); worst = max(worst, float(abs(mp.mpc(c) - e)/abs(e)))
res['complex division (normwise)'] = worst/U; print(f'{"complex division (normwise)":28s} max error {worst/U:6.3f} u', flush=True)
print('platform', platform.platform(), 'numpy', np.__version__, 'mpmath', mp.__version__)
lim = {'complex sinh (componentwise)': 10, 'complex exp  (componentwise)': 10, 'complex division (normwise)': 8}
bad = [k for k, v in res.items() if v > lim.get(k, 4)]
assert not bad, f'hypothesis (F) violated: {bad}'
print('all observed errors are within the bounds of hypothesis (F) (an empirical check, not a proof of (F))')
