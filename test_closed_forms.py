import sys; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np
from wdcert import *
L = 21.02; h = 2.0/L
v = TestFn(0.3, 0.7, h, L)
t = np.linspace(-L/2, L/2, 400001)
vt = v.val(t)
# vhat vs numeric
for w in [0.0, 1.3, 7.7, 0.5j-100.0, 2.0-0.3j]:
    num = np.trapezoid(vt*np.exp(1j*w*t), t); cf = v.vhat(np.array([w]))[0]
    print('vhat', w, abs(num-cf), abs(cf))
# autocorr vs numeric
for x in [0.0, 1.0, 5.5, 20.0]:
    num = np.trapezoid(vt*np.interp(t-x, t, vt, left=0, right=0), t)
    print('acorr', x, num, v.autocorr(np.array([x]))[0])
# Plancherel: int |vhat|^2 du /2pi = ||v||^2
u = np.linspace(-200, 200, 2000001)
print('plancherel', np.trapezoid(v.kline(u), u)/(2*np.pi), v.norm2())
# D2 decay: |vhat(u)| u^2 <= D2(0)
uu = np.array([30., 60., 120.]); print('decay', np.abs(v.vhat(uu+0j))*uu**2, v.D2(0.0))
# Lipschitz: |vhat(u+d)-vhat(u)|/d <= T1
d = 1e-4; uu = np.linspace(-20, 20, 4001)
print('lip', np.max(np.abs(v.vhat(uu+d+0j)-v.vhat(uu+0j)))/d, v.T1(0.0))
# pair-null family check
fam = pair_null_family(h, L)
print('fam size', len(fam))
for vj in fam[:4]:
    a = vj.vhat(np.array([1j*h]))[0]*vj.vhat(np.array([-1j*h]))[0]
    print('pairnull', abs(a), vj.norm2())
# C1 at endpoints
print('endpoint', v.val(np.array([L/2-1e-9]))[0], (v.val(np.array([L/2-1e-6]))-v.val(np.array([L/2-2e-6])))[0]/1e-6)
