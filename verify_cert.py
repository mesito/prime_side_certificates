"""verify_cert.py -- LP-independent verifier of the published certificates.

Input: the self-contained certificate files certificates/*.json (kernel parameters and weights as exact hexadecimal
floats, centre, cutoff, target).  The verifier does not import the dictionary or the linear programme: it builds each
kernel from its four defining doubles (a, b, h_v, L) and re-derives every premise of Theorem 1.1 -- the prime side from
the primes (sieve; at 10^21 the binned measure, optionally rebuilt from the primes with --rebuild-measure) with the
certified error bounds of Section 8, the tails (Lemma 4.1), the on-line domination (cells.verify_online), the target
inequality with the rounding bound of Section 8.5, the excluded regions (Table 5), and for sub-strip certificates the
boundary cells (Lemma 5.3), the ring capacity and the depth coverage.  If the on-line domination needs a factor s > 1,
the negative weights are multiplied by s, the on-line domination is verified AGAIN for the new weights (it must then
give s = 1), and every quantity is recomputed for the new weights.
It shares the closed-form library (wdcert.py, ddphase.py, cells.py) with the generator; it is not an independent
implementation of the formulas.  Output: verified/verified_<name>.json (the only source of the tables).

python3 -P verify_cert.py [--rebuild-measure] certificates/<file> ..."""
import sys, os, json, time, hashlib
from fractions import Fraction
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from wdcert import TestFn, PrimeSide, sieve_prime_powers, W_total, tail_bound, E_max, gam, up, nsum
from cells import OnlineConsts, verify_online, StripConsts, verify_strip_boundary, depth_coverage, D_eval, kerr_uniform, dyadic_cells, _mid_rad
F = float.fromhex
def gkey(y):
    """canonical key of a grid target: the same grid value can be stored as 0.5 and as 0.49999999999999994 (different
    computations of the same decimal grid); keys are used only to match records, never in a certified inequality"""
    return round(float(y), 9)

def validate_file(d):
    """admissibility of the input before anything is computed, with the hypotheses of Theorem 1.1: finite parameters, kernel
    supports inside the prime cutoff (L_v <= L), g0 >= 20, 1 <= U <= g0/2, targets with 0 < h0 <= 1/2, |u0| <= U and, for
    sub-strip files, 1 <= U1 < U, 0 < h1 < 1/2 with h1 >= the stated decimal level and u0 = 0"""
    g0, L, U = F(d['g0']), F(d['L']), float(d['U'])
    assert all(np.isfinite([g0, L, U])) and g0 >= 20 and L > 0 and 1 <= U <= g0/2, 'centre / cutoff / window not admissible (Theorem 1.1: g0 >= 20, 1 <= U <= g0/2)'
    for c in d['certificates']:
        h0, u0 = F(c['h0']), F(c['u0'])
        assert np.isfinite(h0) and np.isfinite(u0) and 0 < h0 <= 0.5 and abs(u0) <= U, f"target not admissible: {c['y0']}"
        assert len(c['kernels']) > 0, 'empty certificate'
        for k in c['kernels']:
            a, b, hv, Lv = [F(x) for x in k['params']]; w = F(k['weight'])
            assert all(np.isfinite([a, b, hv, Lv, w])) and w != 0, 'non-finite kernel parameter or weight'
            assert 0 < Lv <= L, 'kernel support exceeds the prime cutoff'
    if d['kind'] == 'strip':
        U1, h1 = float(d['U1']), F(d['h1_exact'])
        assert 1 <= U1 < U and 0 < h1 < 0.5, 'strip parameters not admissible (Theorem 1.1(d): 1 <= U1 <= U, 0 < h1 < 1/2)'
        assert all(F(c['u0']) == 0.0 for c in d['certificates']), 'sub-strip targets must have u0 = 0 (the verifier evaluates D_a(0, h))'
        assert Fraction(h1) >= Fraction(repr(d['h1'])), 'h1 below the stated decimal level'
os.makedirs(os.path.join(HERE, 'verified'), exist_ok=True)
REBUILD = '--rebuild-measure' in sys.argv

_ps = {}
def prime_side(ds, L, g0=None, Lc=None, alpha=None):
    key = (ds, L)
    if key in _ps: return _ps[key]
    info = {}
    if ds == '1e21':
        fnm = os.path.join(HERE, 'results/measure_1e21_a0.5.npy'); fjs = os.path.join(HERE, 'results/measure_1e21_a0.5.json')
        meta = json.load(open(fjs))
        # exact metadata: the measure of stream_1e21.py is built for the centre 10^21, Lc = log(10^21/2pi), L = alpha Lc
        assert g0 == 1e21 and alpha == meta['alpha'] == 0.5, 'stored measure: centre 10^21 and alpha = 0.5 only'
        assert meta['Lc'] == Lc and meta['L'] == L and meta['N'] == int(np.exp(L)), 'stored measure: Lc, L or N differ from the certificate'
        M = np.load(fnm); sha = hashlib.sha256(M.tobytes()).hexdigest()
        if 'sha256' in meta: assert sha == meta['sha256'], 'measure file does not match its recorded SHA-256'
        info = dict(measure_sha256=sha, measure_source='stored')
        if REBUILD:
            from stream_1e21 import build_measure
            M2, meta2 = build_measure(0.5, log=lambda *a: print('   ', *a, flush=True))
            info.update(measure_source='rebuilt from the primes', rebuilt_sha256=meta2['sha256'], max_abs_diff_vs_stored=float(np.max(np.abs(M2 - M))),
                        max_abs_stored=float(np.max(np.abs(M))), nprimes=meta2['nprimes'], wsum_rebuilt=meta2['wsum'])
            print('   rebuilt measure: max |M_new - M_stored| =', info['max_abs_diff_vs_stored'], flush=True)
            M, meta = M2, meta2
            if '--save-measure' in sys.argv:                     # replace the stored measure by the rebuilt one
                np.save(fnm, M); json.dump(meta, open(fjs, 'w'), indent=1); info['saved'] = True
        mpath = meta.get('sum_path_max', meta.get('seg', 1 << 26) + meta['nchunks'] + 2)
        ps = PrimeSide(L, dx=2e-5); assert len(M) == ps.nb == meta['nbins'], 'stored measure: number of bins differs'
        ps.set_measure(1e21, M, meta['wsum'], nchunks=meta['nchunks'], xmax=meta['L'], mpath=mpath)
        info.update(wsum_computed=meta['wsum'], wsum_upper=ps.wsum, sum_path_max=mpath)
    else:
        n, Lam = sieve_prime_powers(np.exp(L)); ps = PrimeSide(L, n, Lam); info = dict(n_prime_powers=int(len(n)))
    _ps.clear(); _ps[key] = (ps, info)
    return ps, info

class Kernels:
    """kernels of one centre built from their parameters, with their prime-side data computed on demand"""
    def __init__(self, ps, g0, U):
        self.ps, self.g0, self.U = ps, g0, U; self.v = {}; self.wet = {}
    def get(self, params):
        key = tuple(params)
        if key not in self.v: self.v[key] = TestFn(*[F(x) for x in params])
        return self.v[key]
    def data(self, params):
        key = tuple(params)
        if key not in self.wet:
            v = self.get(params); W, E, _ = W_total(v, self.g0, self.ps); T = tail_bound(v, self.g0, self.U)[0]; self.wet[key] = (W, E, T)
        return self.wet[key]

def load(kern, cert):
    fam = [kern.get(k['params']) for k in cert['kernels']]; a = np.array([F(k['weight']) for k in cert['kernels']])
    return fam, a

def marg(kern, cert, a):
    WET = np.array([kern.data(k['params']) for k in cert['kernels']]); W, E, T = WET[:, 0], WET[:, 1], WET[:, 2]
    corr = up(gam(2*len(a) + 6)*float(np.abs(a) @ (np.abs(W) + T + E)), nsum(len(a), 4))   # two dot products, one subtraction (Section 8.5)
    Mg = float(np.nextafter(float(a @ W - np.abs(a) @ (T + E)) - corr, -np.inf))   # the last subtraction rounded downward
    return Mg, float(np.abs(a) @ T), float(np.abs(a) @ E)

def kernel_out(kern, cert, a):
    out = []
    for k, w in zip(cert['kernels'], a):
        W, E, T = kern.data(k['params']); out.append(dict(label=k['label'], params=k['params'], weight=float.hex(float(w)), W=W, Err=E, Tail=T))
    return out

def check_isolated(kern, cert, U):
    fam, a = load(kern, cert); u0, h0 = F(cert['u0']), F(cert['h0'])
    s, info = verify_online(fam, a, U, OnlineConsts(fam))
    if not np.isfinite(s): return dict(y0=cert['y0'], h0=h0, excluded=False, reason='on-line domination not certifiable')
    if s > 1:
        a = np.where(a < 0, a*s*(1 + 1e-12), a); s2, _ = verify_online(fam, a, U, OnlineConsts(fam))
        if s2 != 1.0: return dict(y0=cert['y0'], h0=h0, excluded=False, reason='rescaled weights not certified on the line')
    Dc, Ec = D_eval(fam, a, np.array([u0]), np.array([h0])); D = float(np.nextafter(Dc[0] + Ec[0], np.inf)); Mg, tails, errs = marg(kern, cert, a)
    return dict(y0=cert['y0'], u0=u0, h0=h0, excluded=bool(np.isfinite(D) and np.isfinite(Mg) and D < Mg), s=s, online_cells=info['cells'], D=D, eps_D=float(Ec[0]), Marg=Mg, tails=tails, errs=errs,
                slack=Mg - D, n_active=len(a), n_pos=int((a > 0).sum()), sum_abs_a=float(np.abs(a).sum()), kernels=kernel_out(kern, cert, a)), (fam, a, Mg)

def region(used, Lc, k=10):
    """union over the certified a of the cells of [0,1] x [0,1/2] (exact dyadic endpoints, step 2^-k) on which
    D_a(centre) + Lip * rad + uniform rounding bound < Marg_a  (D_a even in u, so this covers |u| <= 1)"""
    ul, uh = dyadic_cells(0.0, 1.0, k); hl, hh = dyadic_cells(0.0, 0.5, k)
    um = 0.5*(ul + uh); hm = 0.5*(hl + hh)
    du, dh = 0.5*(uh[0] - ul[0]), 0.5*(hh[0] - hl[0])                    # dyadic half-widths: du^2 + dh^2 is exact
    assert du*du + dh*dh - du*du == dh*dh and np.all(uh - ul == uh[0] - ul[0]) and np.all(hh - hl == hh[0] - hl[0])
    rad = np.nextafter(np.sqrt(du*du + dh*dh), np.inf)                      # sqrt is correctly rounded (IEEE): rad >= exact radius
    union = np.zeros((len(um), len(hm)), dtype=bool); lipc = {}; kun = {}
    for fam, a, Mg in used:
        for v in fam:
            if id(v) not in kun: kun[id(v)] = kerr_uniform(v, 1.0, 0.5)
        Eu = up(sum(abs(w)*kun[id(v)] for v, w in zip(fam, a)), nsum(len(a), 2))
        for jh in range(len(hm)):
            H = np.ceil(hh[jh]*64)/64
            for v in fam:
                if (id(v), H) not in lipc: lipc[(id(v), H)] = up(2*v.T1s(H)*v.N1s(H), 4)
            Lip = up(2*sum(abs(w)*lipc[(id(v), H)] for v, w in zip(fam, a)), nsum(len(a), 3))
            D = np.zeros_like(um); S = np.zeros_like(um)
            for v, w in zip(fam, a): K2 = 2*v.K(um, np.full_like(um, hm[jh])); D += w*K2; S += np.abs(w*K2)
            lr = up(Lip*rad, 3); val = D + lr + Eu + gam(len(a) + 4)*up(S, nsum(len(a), 2)) + gam(4)*(lr + Eu)
            union[:, jh] |= np.isfinite(val) & (val < Mg - gam(4)*abs(Mg))
    col0 = union[0]
    full = union.all(axis=1); nfull = int(np.argmin(full)) if not full.all() else len(full)
    blocks = []; j = 0
    while j < len(hm):
        if col0[j]:
            j0 = j
            while j < len(hm) and col0[j]: j += 1
            blocks.append([float(hl[j0]), float(hh[j - 1])])
        else: j += 1
    return union, dict(u0_blocks_h=blocks, u0_blocks_y=[[b[0]*Lc, b[1]*Lc] for b in blocks], u0_all=bool(col0.all()),
                       u_full_cover=[0.0, float(uh[nfull - 1])] if nfull > 0 else None, cell=float(uh[0] - ul[0]), u_edges=[float(ul[0]), float(uh[-1])], h_edges=[float(hl[0]), float(hh[-1])])

def verify_file(fn):
    d = json.load(open(fn)); t0 = time.time(); validate_file(d); U = d['U']; g0 = F(d['g0']); Lc = F(d['Lc']); L = F(d['L'])
    ps, info = prime_side(d['dataset'], L, g0=g0, Lc=Lc, alpha=d['alpha']); kern = Kernels(ps, g0, U)
    base = dict(dataset=d['dataset'], alpha=d['alpha'], idx=d['idx'], kind=d['kind'], g0=g0, Lc=Lc, L=L, U=U, prime_side=info, verifier='verify_cert.py v11')
    name = os.path.basename(fn).replace('cert4_', 'verified4_').replace('cert_strip_', 'verified_strip_')
    if d['kind'] == 'isolated':
        certs = []; used = []
        for c in d['certificates']:
            r = check_isolated(kern, c, U)
            if isinstance(r, tuple): rec, u = r; used.append(u) if rec['excluded'] else None
            else: rec = r
            certs.append(rec)
            print(f"  {d['dataset']} a{d['alpha']} {d['idx']} y={c['y0']:g}: excluded={rec['excluded']} slack={rec.get('slack', float('nan')):.6g} s={rec.get('s', float('nan')):.12g} cells={rec.get('online_cells')}", flush=True)
        ok = {gkey(c['y0']): c['y0'] for c in certs if c['excluded']}
        scan = [dict(y0=gkey(s['y0']), excluded=gkey(s['y0']) in ok, lp_feasible=s['lp_feasible']) for s in d['scan']]
        assert set(ok) <= {x['y0'] for x in scan}, 'a certified target is not on the scanned grid'
        ys = sorted(ok); out = dict(base, scan=scan, ystar=ok[ys[0]] if ys else None, certs=certs)
        if d.get('region') and used:
            union, reg = region(used, Lc); out['region'] = reg
            np.save(os.path.join(HERE, 'verified', name.replace('.json', '_union.npy')), union); print('  region:', reg, flush=True)
    else:
        U1, h1 = d['U1'], F(d['h1_exact'])                     # the smallest double >= the stated decimal level d['h1']
        Nbar = up((U - U1)*(np.log((g0 + U)/(2*np.pi)) + np.log((g0 - U1)/(2*np.pi)))/(2*np.pi) + 2*(E_max(g0 + U) + E_max(g0 - U1)), 20); q = np.floor(Nbar/2)
        certs = []
        for c in d['certificates']:
            fam, a = load(kern, c); h0 = F(c['h0'])
            s, info2 = verify_online(fam, a, U, OnlineConsts(fam))
            if not np.isfinite(s): certs.append(dict(y0=c['y0'], h0=h0, excluded=False, reason='on-line domination not certifiable')); continue
            if s > 1:
                a = np.where(a < 0, a*s*(1 + 1e-12), a); s2, _ = verify_online(fam, a, U, OnlineConsts(fam))
                if s2 != 1.0: certs.append(dict(y0=c['y0'], h0=h0, excluded=False, reason='rescaled weights not certified on the line')); continue
            sc = StripConsts(fam, range(len(fam)), h1)
            w2, nc = verify_strip_boundary(fam, a, sc, U1, h1)
            cap = up(q*sum(abs(a[j])*sc.ringK(j, U1) for j in range(len(fam))), nsum(len(fam), 3))
            Dc, Ec = D_eval(fam, a, np.array([0.0]), np.array([h0])); D = float(np.nextafter(Dc[0] + Ec[0], np.inf)); Mg, tails, errs = marg(kern, c, a)
            lhs = float(np.nextafter(D + cap, np.inf))
            excl = bool(np.isfinite(lhs) and np.isfinite(Mg) and lhs < Mg and w2 <= 0)
            cov = depth_coverage(fam, a, Mg, cap, h0) if excl else None
            rec = dict(y0=c['y0'], h0=h0, h1=d['h1'], h1_exact=float.hex(h1), excluded=excl, s=s, online_cells=info2['cells'], worst2d=w2, boundary_cells=nc, cap_far=cap, D=D, eps_D=float(Ec[0]),
                       Marg=Mg, tails=tails, errs=errs, slack=Mg - D - cap, h_cover=cov, n_active=len(a), sum_abs_a=float(np.abs(a).sum()), kernels=kernel_out(kern, c, a))
            certs.append(rec)
            print(f"  strip {d['dataset']} h1={d['h1']} ({float.hex(h1)}) y0={c['y0']:g}: excluded={excl} slack={rec['slack']:.6g} worst cell {w2:.3g} cap {cap:.3g} cover {cov}", flush=True)
        out = dict(base, U1=U1, h1=d['h1'], h1_exact=float.hex(h1), Nbar=float(Nbar), q_far=float(q), lp_infeasible=d.get('lp_infeasible', []), certs=certs)
    out['time'] = time.time() - t0
    json.dump(out, open(os.path.join(HERE, 'verified', name), 'w'), indent=1)
    print(f"VERIFIED {name}: {sum(c['excluded'] for c in out['certs'])}/{len(out['certs'])}, {out['time']:.0f}s", flush=True)

if __name__ == '__main__':
    for fn in [x for x in sys.argv[1:] if not x.startswith('--')]: verify_file(fn)
