"""post-hoc replacement of the rounding allowance eps_D (old: 1e-12 sum|a_j||2K_j|; new: rigorous K_err) in results4_*.jsonl"""
import sys, json, glob; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np
from certify2 import dictionary
for fn in sorted(glob.glob('results/results4_*_a*.jsonl')):
    recs=[json.loads(l) for l in open(fn)]; changed=False
    for r in recs:
        fam, lab = dictionary(r['Lc'], r['L'])
        for y, c in r['certs'].items():
            a=np.array(c['a']); h0=c['h0']; act=np.flatnonzero(a!=0)
            Kp=np.array([2*float(fam[j].K(np.array([0.0]),np.array([h0]))[0]) if j in act else 0.0 for j in range(len(fam))])
            old=c['eps_D'] if 'eps_D_old' in c else 1e-12*float(np.abs(a)@np.abs(Kp)); new=float(sum(abs(a[j])*fam[j].K_err(np.array([0.0]),np.array([h0]))[0] for j in act))
            c.setdefault('eps_D_old',old); c['eps_D_v5']=old; c['eps_D']=new; c['D']=c['D']-old+new; c['slack']=c['slack']+old-new; c['errs']=c['errs']-old+new; c['excluded']=bool(c['D']<c['Marg']); changed=True
        for s in r['scan']:
            if s.get('excluded') and 'slack' in s and s['slack'] is not None: pass
    if changed:
        open(fn,'w').write(''.join(json.dumps(r)+'\n' for r in recs)); print(fn, 'updated', sum(len(r['certs']) for r in recs), 'certs; min slack', min(c['slack'] for r in recs for c in r['certs'].values()), 'max eps_D', max(c['eps_D'] for r in recs for c in r['certs'].values()))
