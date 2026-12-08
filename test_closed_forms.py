"""test_closed_forms.py -- closed forms of wdcert against quadrature, decay and Lipschitz bounds, pair-null property,
dictionary structure.  Every check is an assertion."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from wdcert import *
from certify2 import dictionary
L = 21.02; h = 2.0/L
v = TestFn(0.3, 0.7, h, L)
t = np.linspace(-L/2, L/2, 400001); vt = v.val(t)
for w in [0.0, 1.3, 7.7, 0.5j - 100.0, 2.0 - 0.3j]:
    num = np.trapezoid(vt*np.exp(1j*w*t), t); cf = v.vhat(np.array([w]))[0]
    assert abs(num - cf) < 1e-9*max(1, abs(cf)), ('vhat', w, abs(num - cf))
for x in [0.0, 1.0, 5.5, 20.0]:
    num = np.trapezoid(vt*np.interp(t - x, t, vt, left=0, right=0), t); cf = v.autocorr(np.array([x]))[0]
    assert abs(num - cf) < 1e-8*max(1, abs(cf)), ('autocorr', x, num, cf)
u = np.linspace(-200, 200, 2000001)
pl = np.trapezoid(v.kline(u), u)/(2*np.pi); assert abs(pl - v.norm2()) < 1e-6*v.norm2(), ('plancherel', pl, v.norm2())
uu = np.array([30., 60., 120.]); assert np.all(np.abs(v.vhat(uu + 0j))*uu**2 <= v.D2(0.0)), 'D2 decay'
assert np.all(np.abs(v.vhat(uu + 0j))*uu**3 <= v.D3(0.0)), 'D3 decay'
d = 1e-4; uu = np.linspace(-20, 20, 4001)
assert np.max(np.abs(v.vhat(uu + d + 0j) - v.vhat(uu + 0j)))/d <= v.T1(0.0), 'Lipschitz T1'
for H in (0.1, 0.3):
    cs = np.linspace(-H, H, 201)
    assert max(v.D2(c) for c in cs) <= v.D2s(H) and max(v.D3(c) for c in cs) <= v.D3s(H), 'uniform suprema'
fam, lab = dictionary(21.018, 0.9*21.018)
assert len(fam) == 116 and sum(1 for l in lab if l[0] == 'pn') == 84 and sum(1 for l in lab if l[0] == 'quad') == 14 and sum(1 for l in lab if l[0] == 'cosh') == 18
for vj, lj in zip(fam, lab):
    assert abs(vj.norm2() - 1) < 1e-12
    if lj[0] == 'pn':
        hh = lj[1]/21.018; assert abs(vj.K(np.array([0.0]), np.array([hh]))[0]) < 1e-10, ('pair-null', lj)
assert abs(v.val(np.array([L/2 - 1e-9]))[0]) < 1e-12
print('all closed-form tests passed')
