"""Post-hoc re-verification of the sub-strip certificates (results_strip_*.json) with the rigorous absolute rounding
bound K_err (v6), and certified h-coverage: for each certified a, the set of depths h at the centre with
D_a(0,h) + eps_D(h) + Cap_a < Marg_a is certified on cells of width dh with the Lipschitz constant in h
(|d/dh D_a| <= 4 sum|a_j| T1_j(H) N1_j(H), suprema over |c| <= H, H the upper end of the 0.01-block containing the cell).
The LP solution a, Marg_a (prime side) and the ring capacity are unchanged; only worst2d, eps_D and the coverage are recomputed.
python3 -P recert_strip.py results_strip_*.json"""
import sys, json, glob; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np
from certify2 import dictionary
from wdcert import E_max
U1 = 12.0; du_f, dh_f = 1e-3, 1e-3
for fn in sys.argv[1:]:
    d = json.load(open(fn)); Lc, L, h1, U = d['Lc'], d['L'], d['h1'], d['U']; fam, lab = dictionary(Lc, L)
    N1 = np.array([v.N1s(h1) for v in fam]); T1 = np.array([v.T1s(h1) for v in fam])
    D2 = np.array([v.D2s(h1) for v in fam]); D2t = np.array([v.D2ts(h1) for v in fam])
    D3 = np.array([v.D3s(h1) for v in fam]); D3t = np.array([v.D3ts(h1) for v in fam])
    def Lam_j(u, r):
        au = np.maximum(np.abs(u) - r, 1e-9)[:, None]
        return 2*np.minimum(np.minimum(T1[None, :], D2t[None, :]/au**2), D3t[None, :]/au**3)*np.minimum(np.minimum(N1[None, :], D2[None, :]/au**2), D3[None, :]/au**3)
    def verify2d(a):
        act = np.flatnonzero(a != 0); worst = -np.inf
        def cells_val(uc, hc, r):
            Lam_u = Lam_j(uc, r)[:, act]; Lip = 2*(np.abs(a[act])[None, :]*Lam_u).sum(1)
            D = np.zeros_like(uc); E = np.zeros_like(uc)
            for j in act: D += 2*a[j]*fam[j].K(uc, hc); E += abs(a[j])*fam[j].K_err(uc, hc)
            return float(np.max(D + Lip*r + E))
        uf = np.arange(-U1 + du_f/2, U1, du_f); worst = max(worst, cells_val(uf, np.full_like(uf, h1), du_f/2))
        hf = np.arange(dh_f/2, h1, dh_f)
        for su in (U1, -U1): worst = max(worst, cells_val(np.full_like(hf, su), hf, dh_f/2))
        return worst
    # h-coverage at the centre: cells of width dh on (0, 0.5], Lipschitz constant per 0.01-block
    dh = 1e-3; hc = np.arange(dh/2, 0.5, dh); blocks = np.ceil(hc/0.01)*0.01
    def coverage(a, Marg, cap):
        act = np.flatnonzero(a != 0); D = np.zeros_like(hc); E = np.zeros_like(hc); Lip = np.zeros_like(hc)
        for j in act:
            D += 2*a[j]*fam[j].K(np.zeros_like(hc), hc); E += abs(a[j])*fam[j].K_err(np.zeros_like(hc), hc)
        for H in np.unique(blocks):
            m = blocks == H; Lip[m] = sum(4*abs(a[j])*fam[j].T1s(H)*fam[j].N1s(H) for j in act)
        ok = D + Lip*dh/2 + E + cap < Marg          # certified on the whole cell
        # maximal run of certified cells containing h0 -> interval [lo, hi]
        return ok
    for r in d['results']:
        if not r.get('feasible', True): continue
        a = np.array(r['a']); w2 = verify2d(a)
        fpD = float(sum(abs(a[j])*fam[j].K_err(np.array([0.0]), np.array([r['h0']]))[0] for j in np.flatnonzero(a != 0)))
        r['worst2d_v5'] = r['worst2d']; r['eps_D_v5'] = r['eps_D']
        r['D'] = r['D'] - r['eps_D'] + fpD; r['slack'] = r['Marg'] - r['D']; r['eps_D'] = fpD; r['worst2d'] = w2
        r['excluded'] = bool(r['D'] < r['Marg'] and w2 <= 0)
        ok = coverage(a, r['Marg'], r['cap_far']); i0 = int(np.argmin(np.abs(hc - r['h0'])))
        if ok[i0]:
            lo = i0
            while lo > 0 and ok[lo-1]: lo -= 1
            hi = i0
            while hi < len(ok)-1 and ok[hi+1]: hi += 1
            r['h_cover'] = [float(hc[lo] - dh/2), float(hc[hi] + dh/2)]
        else: r['h_cover'] = None
        print(fn.split('results_strip_')[1], {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items() if k in ('y0', 'h0', 'h1', 'eps_D', 'worst2d', 'slack', 'excluded', 'h_cover')}, flush=True)
    d['recert'] = 'K_err v6 (absolute sinh bound), h-coverage cells 1e-3'
    json.dump(d, open(fn, 'w'), indent=1)
