"""export_certs.py -- generator side: writes the self-contained certificate files certificates/*.json from the
programme's result files (results/).  Each certificate lists, for every kernel with a nonzero weight, the kernel's four
defining doubles (a, b, h_v, L) and its weight, all as exact hexadecimal floats, together with the centre, the cutoff and
the target.  The verifier (verify_cert.py) reads only these files: it does not use the dictionary or the LP.
python3 -P export_certs.py"""
import sys, os, json, glob
from fractions import Fraction
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from certify2 import dictionary
H = float.hex
def up_double(dec):
    """the smallest double >= the decimal number dec (given as a float whose repr is the decimal): the level h1 of a
    sub-strip certificate is stored and verified as this double, so that 'depth > h1' holds for the decimal value"""
    q = Fraction(repr(dec)); x = float(q)
    return x if Fraction(x) >= q else float(np.nextafter(x, np.inf))
os.makedirs(os.path.join(HERE, 'certificates'), exist_ok=True)

def kernels(fam, lab, a):
    return [dict(label=list(lab[j]), params=[H(fam[j].a), H(fam[j].b), H(fam[j].hv), H(fam[j].L)], weight=H(float(a[j])))
            for j in np.flatnonzero(np.asarray(a) != 0)]

n4 = 0
for fn in sorted(glob.glob(os.path.join(HERE, 'results/results4_*_a*.jsonl'))):
    for line in open(fn):
        r = json.loads(line); fam, lab = dictionary(r['Lc'], r['L'])
        assert [list(x) for x in lab] == [list(x) for x in r['lab']]
        certs = [dict(y0=float(y), u0=H(float(c['u0'])), h0=H(float(c['h0'])), kernels=kernels(fam, lab, c['a'])) for y, c in sorted(r['certs'].items(), key=lambda t: float(t[0]))]
        out = dict(format='prime-side certificate v11', kind='isolated', dataset=r['dataset'], alpha=r['alpha'], idx=r['idx'],
                   g0=H(float(r['g0'])), Lc=H(float(r['Lc'])), L=H(float(r['L'])), U=30.0, region=bool(r.get('region')),
                   scan=[dict(y0=s['y0'], lp_feasible=bool(s.get('feasible', True))) for s in r['scan']], certificates=certs)
        name = f"cert4_{r['dataset']}_a{r['alpha']}_{r['idx']}.json"; json.dump(out, open(os.path.join(HERE, 'certificates', name), 'w'), indent=1); n4 += len(certs)
ns = 0
for fn in sorted(glob.glob(os.path.join(HERE, 'results/results_strip_*.json'))):
    d = json.load(open(fn)); fam, lab = dictionary(d['Lc'], d['L'])
    certs = [dict(y0=r['y0'], u0=H(0.0), h0=H(float(r['h0'])), kernels=kernels(fam, lab, r['a'])) for r in d['results'] if r.get('excluded')]
    out = dict(format='prime-side certificate v11', kind='strip', dataset=d['dataset'], alpha=d['alpha'], idx=d['idx'],
               g0=H(float(d['g0'])), Lc=H(float(d['Lc'])), L=H(float(d['L'])), U=float(d.get('U', 30.0)), U1=float(d.get('U1', 12.0)), h1=d['h1'], h1_exact=H(up_double(d['h1'])),
               lp_infeasible=[r['y0'] for r in d['results'] if not r.get('feasible', True) or not r.get('excluded')], certificates=certs)
    name = f"cert_strip_{d['dataset']}_a{d['alpha']}_{d['idx']}_h{d['h1']}.json"; json.dump(out, open(os.path.join(HERE, 'certificates', name), 'w'), indent=1); ns += len(certs)
print('exported', n4, 'isolated-form and', ns, 'sub-strip certificates')
