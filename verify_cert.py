"""verify_cert.py -- independent verifier of the published certificates.

Takes the weight vectors a of a result file and re-derives every premise of Theorem 1.1 from primary data, without the
linear programme:  the kernels from their parameters (a_j, b_j, h_j, L_j), the prime side from the primes (sieve, or the
stored binned measure at 10^21) with the certified error bounds of Section 8, the tails (Lemma 4.1), the on-line
domination (cells.verify_online), the target inequality with the rounding bound of Section 8.5, the excluded regions
(Table 5), and for sub-strip certificates the boundary cells (Lemma 5.3), the ring capacity and the depth coverage.
If the re-verified on-line domination needs a factor s > 1, the negative part of a is multiplied by s and every
quantity is recomputed for the new a (this is a certified step, not an optimisation).
Writes verified/<name> (single source of truth for the tables).

python3 -P verify_cert.py results/results4_E2_a0.9.jsonl [...]      (tables 2-5)
python3 -P verify_cert.py results/results_strip_E2_a0.9_386359_h0.2.json [...]   (table 6)"""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from wdcert import TestFn, PrimeSide, sieve_prime_powers, W_total, tail_bound, E_max, gam, up
from cells import OnlineConsts, verify_online, StripConsts, verify_strip_boundary, depth_coverage, D_eval, kerr_uniform
from certify2 import dictionary          # used only to rebuild the kernels of older result files from their labels
DATA = {'E2': 'data/lmfdb_zeros_parsed.npy', 'E3': 'data/zeros_E3.npy', 'B': 'data/zeros_B.npy'}
U = 30.0
os.makedirs(os.path.join(HERE, 'verified'), exist_ok=True)

_ps_cache = {}
def prime_side(ds, Lc, L):
    key = (ds, round(L, 12))
    if key in _ps_cache: return _ps_cache[key]
    if ds == '1e21':
        meta = json.load(open(os.path.join(HERE, 'results/measure_1e21_a0.5.json')))
        assert abs(meta['L'] - L) < 1e-9, 'stored 10^21 measure is for alpha = 0.5'
        ps = PrimeSide(L, dx=2e-5); ps.set_measure(1e21, np.load(os.path.join(HERE, 'results/measure_1e21_a0.5.npy')), meta['wsum'], nchunks=meta['nchunks'], xmax=meta['L'])
    else:
        n, Lam = sieve_prime_powers(np.exp(L)); ps = PrimeSide(L, n, Lam)
    _ps_cache.clear(); _ps_cache[key] = ps
    return ps

class KernelData:
    """prime-side data of the kernels of one centre, computed on demand (only for the kernels actually used)"""
    def __init__(self, fam, ps, g0):
        self.fam, self.ps, self.g0 = fam, ps, g0; self.W = {}; self.E = {}; self.T = {}
    def get(self, j):
        if j not in self.W:
            v = self.fam[j]; W, E, _ = W_total(v, self.g0, self.ps); self.W[j], self.E[j] = W, E
            self.T[j] = tail_bound(v, self.g0, U)[0]
        return self.W[j], self.E[j], self.T[j]

def marg(kd, a):
    act = np.flatnonzero(a != 0); W = np.array([kd.get(j)[0] for j in act]); E = np.array([kd.get(j)[1] for j in act]); T = np.array([kd.get(j)[2] for j in act])
    aa = a[act]; return float(aa @ W - np.abs(aa) @ (T + E)) - gam(2*len(act) + 4)*float(np.abs(aa) @ (np.abs(W) + T + E)), float(np.abs(aa) @ T), float(np.abs(aa) @ E)

def check_cert(fam, kd, oc, a, u0, h0):
    s, info = verify_online(fam, a, U, oc)
    if not np.isfinite(s): return None
    if s > 1: a = np.where(a < 0, a*s*(1 + 1e-12), a)
    Dc, Ec = D_eval(fam, a, np.array([u0]), np.array([h0])); D = float(Dc[0] + Ec[0])
    Mg, tails, errs = marg(kd, a)
    return dict(a=a, s=s, online=info, D=D, eps_D=float(Ec[0]), Marg=Mg, tails=tails, errs=errs, slack=Mg - D, excluded=bool(D < Mg))

def kernel_record(fam, kd, lab, a, j):
    W, E, T = kd.get(j); v = fam[j]
    return dict(j=int(j), lab=lab[j], a=float(a[j]), params=[v.a, v.b, v.hv, v.L], W=W, Err=E, Tail=T)

def region(fam, recs, Lc):
    """union over the certified a of {D_a + Lip*rad + K_err + rounding < Marg} on 0 <= u <= 1, 0 < h' < 1/2 (symmetric in u)"""
    du = dh = 1e-3; ug = np.arange(0.0, 1.0 + du/2, du); hg = np.arange(dh/2, 0.5, dh); rad = np.hypot(du/2, dh/2)
    union = np.zeros((len(ug), len(hg)), dtype=bool)
    lipc = {}; kun = {}
    def Lam(j, hm):
        H = np.ceil(hm/0.01)*0.01
        if (j, H) not in lipc: v = fam[j]; lipc[(j, H)] = up(2*v.T1s(H)*v.N1s(H), 4)
        return lipc[(j, H)]
    for c in recs:
        a = np.array(c['a']); act = np.flatnonzero(a != 0); Mg = c['Marg']
        for j in act:
            if j not in kun: kun[j] = kerr_uniform(fam[j], 1.0, 0.5)
        Eu = up(sum(abs(a[j])*kun[j] for j in act), 4)
        for jh, hh in enumerate(hg):
            Lip = up(2*sum(abs(a[j])*Lam(j, hh + dh/2) for j in act), 4)
            D = np.zeros_like(ug); S = np.zeros_like(ug)
            for j in act: K2 = 2*fam[j].K(ug, np.full_like(ug, hh)); D += a[j]*K2; S += np.abs(a[j]*K2)
            union[:, jh] |= (D + Lip*rad + Eu + gam(len(act) + 4)*S < Mg - gam(4)*abs(Mg))
    col0 = union[0]; full = union.all(axis=1)
    ufull = float(ug[np.flatnonzero(~full)[0] - 1]) if (~full).any() and full[0] else (1.0 if full.all() else None)
    idx = np.flatnonzero(col0); blocks = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(idx) else []
    return union, dict(u0_blocks_y=[[float((hg[b[0]] - dh/2)*Lc), float((hg[b[-1]] + dh/2)*Lc)] for b in blocks], u0_all=bool(col0.all()),
                       u_full_cover=[-ufull, ufull] if ufull is not None else None, h_range=[float(hg[0] - dh/2), float(hg[-1] + dh/2)])

def verify_results4(fn):
    name = os.path.basename(fn); out = []
    for line in open(fn):
        r = json.loads(line); t0 = time.time()
        fam, lab = dictionary(r['Lc'], r['L']); assert [list(x) for x in lab] == [list(x) for x in r['lab']], 'dictionary mismatch'
        ps = prime_side(r['dataset'], r['Lc'], r['L']); kd = KernelData(fam, ps, r['g0']); oc = OnlineConsts(fam)
        certs = {}
        for y, c in r['certs'].items():
            chk = check_cert(fam, kd, oc, np.array(c['a']), c['u0'], c['h0'])
            if chk is None: certs[y] = dict(y0=float(y), h0=c['h0'], excluded=False, reason='online not certifiable'); continue
            a = chk.pop('a'); act = np.flatnonzero(a != 0)
            certs[y] = dict(y0=float(y), u0=c['u0'], h0=c['h0'], **chk, stored_slack=c['slack'], n_active=int(len(act)), n_pos=int((a > 0).sum()),
                            sum_abs_a=float(np.abs(a).sum()), a=[float(x) for x in a], active=[kernel_record(fam, kd, lab, a, j) for j in act])
            print(f"  {r['dataset']} a{r['alpha']} {r['idx']} y={y}: excluded={certs[y]['excluded']} slack={certs[y]['slack']:.6g} (stored {c['slack']:.6g}) s={chk['s']:.12g} cells={chk['online']['cells']}", flush=True)
        scan = []
        for s_ in r['scan']:
            y = s_['y0']; key = next((k for k in certs if abs(float(k) - y) < 1e-12), None)
            scan.append(dict(y0=y, h0=s_['h0'], excluded=bool(key is not None and certs[key]['excluded']), slack=certs[key]['slack'] if key else None, lp_feasible=s_.get('feasible', True)))
        ys = [s_['y0'] for s_ in scan if s_['excluded']]
        rec = dict(dataset=r['dataset'], alpha=r['alpha'], T=r['T'], Lc=r['Lc'], L=r['L'], g0=r['g0'], idx=r['idx'], ystar=min(ys) if ys else None,
                   scan=scan, certs=certs, verifier='verify_cert.py v7', time=None)
        if r.get('region'):
            good = [c for c in certs.values() if c.get('excluded')]
            union, reg = region(fam, good, r['Lc']); rec['region'] = reg
            np.save(os.path.join(HERE, f"verified/union_{r['dataset']}_a{r['alpha']}_{r['idx']}.npy"), union)
            print('  region:', reg, flush=True)
        rec['time'] = time.time() - t0; out.append(rec)
        print(f"VERIFIED {r['dataset']} a{r['alpha']} idx {r['idx']}: {sum(c['excluded'] for c in certs.values())}/{len(certs)} certificates, {rec['time']:.0f}s", flush=True)
        with open(os.path.join(HERE, 'verified', name.replace('results4_', 'verified4_')), 'w') as fh:
            for x in out: fh.write(json.dumps(x) + '\n')

def verify_strip(fn):
    d = json.load(open(fn)); t0 = time.time(); U1 = d.get('U1', 12.0); h1 = d['h1']; g0 = d['g0']
    fam, lab = dictionary(d['Lc'], d['L']); ps = prime_side(d['dataset'], d['Lc'], d['L']); kd = KernelData(fam, ps, g0); oc = OnlineConsts(fam)
    Nbar = up((U - U1)*(np.log((g0 + U)/(2*np.pi)) + np.log((g0 - U1)/(2*np.pi)))/(2*np.pi) + 2*(E_max(g0 + U) + E_max(g0 - U1)), 20); q = np.floor(Nbar/2)
    out = []
    for r in d['results']:
        if not r.get('excluded'): continue
        a = np.array(r['a']); act0 = np.flatnonzero(a != 0)
        s, info = verify_online(fam, a, U, oc)
        if not np.isfinite(s): out.append(dict(y0=r['y0'], excluded=False, reason='online')); continue
        if s > 1: a = np.where(a < 0, a*s*(1 + 1e-12), a)
        act = np.flatnonzero(a != 0); sc = StripConsts(fam, act, h1)
        w2, nc = verify_strip_boundary(fam, a, sc, U1, h1)
        cap = up(q*sum(abs(a[j])*sc.ringK(j, U1) for j in act), 4)
        Dc, Ec = D_eval(fam, a, np.array([0.0]), np.array([r['h0']])); D = float(Dc[0] + Ec[0])
        Mg, tails, errs = marg(kd, a)
        excl = bool(D + cap < Mg and w2 <= 0)
        cov = depth_coverage(fam, a, Mg, cap, r['h0']) if excl else None
        rec = dict(y0=r['y0'], h0=r['h0'], h1=h1, q_far=float(q), Nbar=float(Nbar), s=s, online_cells=info['cells'], worst2d=w2, boundary_cells=nc, cap_far=cap,
                   D=D, eps_D=float(Ec[0]), Marg=Mg, tails=tails, errs=errs, slack=Mg - D - cap, excluded=excl, h_cover=cov, stored_slack=r['slack'],
                   n_active=int(len(act)), sum_abs_a=float(np.abs(a).sum()), a=[float(x) for x in a], active=[kernel_record(fam, kd, lab, a, j) for j in act])
        out.append(rec)
        print(f"  strip {d['dataset']} h1={h1} y0={r['y0']}: excluded={excl} slack={rec['slack']:.6g} (stored {r['slack']:.6g}) worst cell {w2:.3g} cap {cap:.3g} cover {cov}", flush=True)
    name = os.path.basename(fn).replace('results_strip_', 'verified_strip_').replace('_mf1.0', '')
    json.dump(dict(dataset=d['dataset'], alpha=d['alpha'], idx=d['idx'], g0=g0, Lc=d['Lc'], L=d['L'], h1=h1, U=U, U1=U1, results=out, verifier='verify_cert.py v7', time=time.time() - t0),
              open(os.path.join(HERE, 'verified', name), 'w'), indent=1)
    print(f"VERIFIED strip {name}: {sum(x.get('excluded', False) for x in out)}/{len(out)}, {time.time() - t0:.0f}s", flush=True)

if __name__ == '__main__':
    for fn in sys.argv[1:]:
        if 'results_strip_' in fn: verify_strip(fn)
        else: verify_results4(fn)
