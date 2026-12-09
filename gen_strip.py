"""gen_strip.py -- Table 6 and the derived statements of Section 10.6 from verified/verified_strip_*.json only.
All intervals and implications in the text are computed here from the certified depth ranges (exact float endpoints,
merged only on exact contact) and printed rounded INWARD (lower ends up, upper ends down); slacks are rounded down."""
import json, glob, os, numpy as np
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'tex/'); os.makedirs(OUT, exist_ok=True)
VDIR = os.environ.get('VERIFIED_DIR', 'verified_arb')     # the tables of the paper come from the ball-arithmetic verifier
def rnd(x, d, mode): return str(Decimal.from_float(float(x)).quantize(Decimal(1).scaleb(-d), rounding=mode))
def up_(x, d=4): return rnd(x, d, ROUND_CEILING)
def dn(x, d=4): return rnd(x, d, ROUND_FLOOR)
def sci_up(v):
    if v == 0: return '0'
    e = int(np.floor(np.log10(abs(v)))); m = Decimal.from_float(abs(v)/10**e).quantize(Decimal('0.1'), rounding=ROUND_CEILING)
    if m >= 10: m, e = Decimal('1.0'), e + 1
    return f"${'-' if v < 0 else ''}{m}\\times10^{{{e}}}$"
def sci_dn_neg(v):                       # worst cells are negative: print an upper bound (closer to 0)
    e = int(np.floor(np.log10(abs(v)))); m = Decimal.from_float(abs(v)/10**e).quantize(Decimal('0.1'), rounding=ROUND_FLOOR)
    return f"$-{m}\\times10^{{{e}}}$"
NAME = {'E2': r'$8.44\times10^{9}$', 'E3': r'$3.06\times10^{10}$', 'B': r'$3.00\times10^{12}$', '1e21': r'$10^{21}$'}
files = [json.load(open(fn)) for fn in sorted(glob.glob(os.path.join(HERE, VDIR, 'verified_strip_*.json')))]
rows = []; groups = {}; infeas = {}; h1x = {d['h1']: float.fromhex(d['h1_exact']) for d in files}
assert all(h1x[d['h1']] == float.fromhex(d['h1_exact']) for d in files)
for d in files:
    key = (d['dataset'], d['g0'], d['alpha'])                                   # the centre g0 is part of the key
    if d.get('lp_infeasible') and not d['certs']: infeas.setdefault(key, []).append((d['h1'], d['lp_infeasible']))
    for r in d['certs']:
        rows.append((d, r)); groups.setdefault(key, {}).setdefault(d['h1'], []).append(r)
rows.sort(key=lambda t: (t[0]['dataset'] != 'E2', t[0]['dataset'], t[0]['g0'], -t[0]['alpha'], t[0]['h1'], t[1]['y0']))

def merged(iv):
    iv = sorted([list(x) for x in iv]); out = []
    for lo, hi in iv:
        if out and lo <= out[-1][1]: out[-1][1] = max(out[-1][1], hi)             # exact contact or overlap only
        else: out.append([lo, hi])
    return out
facts = []; chains = {}
for key, lev in sorted(groups.items(), key=lambda t: (t[0][0] != 'E2', t[0])):
    cov = {h1: merged([r['h_cover'] for r in rs if r.get('excluded') and r.get('h_cover')]) for h1, rs in lev.items()}
    cov = {h1: c for h1, c in cov.items() if c}
    if not cov: continue
    # strict deepening: h with some level h1 > h whose certified range contains h; pieces [lo, min(hi, h1)) per level
    pieces = sorted([(lo, min(hi, h1x[h1])) for h1, c in cov.items() for lo, hi in c if min(hi, h1x[h1]) > lo])   # exact levels (>= decimals)
    S = []
    for lo, end in pieces:
        if S and lo <= S[-1][1]: S[-1][1] = max(S[-1][1], end)
        else: S.append([lo, end])
    H = S[0][1] if S and S[0][0] == 0.0 else 0.0
    chains[f'{key[0]}_{key[1]}_{key[2]}'] = dict(levels={str(h1): c for h1, c in sorted(cov.items())}, strict_from0=H, strict_set=S)
    facts.append((key, sorted(cov.items()), H, S))

with open(OUT + 'tab_strip.tex', 'w') as fh:
    g0s = sorted({d['g0'] for d in files}); Nb = {d['g0']: (d['Nbar'], d['q_far']) for d in files}
    caps = [r['cap_far'] for _, r in rows if r['excluded']]
    fh.write(r"\paragraph{Algorithm.} Theorem~\ref{thm:main}\ref{it:d} is implemented with $U_1=12$, $U=30$. By Lemma~\ref{lem:maxp} and the symmetry $D_a(-u,h')=D_a(u,h')$ the condition \eqref{eq:strip} is imposed and verified on the half top edge $\{h'=h_1,\ 0\le u\le U_1\}$ and the side $\{u=U_1,\ 0\le h'\le h_1\}$ only: the linear programme of Section~\ref{sec:lp} receives the additional constraints $D_a(u_i,h_i)+r\Lip\le0$ at the nodes of the top edge (step $0.002$) and of the side (step $0.001$), with the local Lipschitz constants of Lemma~\ref{lem:lipD} and $r=1.5\times10^{-3}$. The ring $12\le|u|\le30$ is handled by counting: by \eqref{eq:Z}, $N(b)-N(a)\le(b-a)\log(b/2\pi)/2\pi+\bar E(a)+\bar E(b)$ gives at most "
             + ', '.join(f"$\\bar N={Nb[g][0]:.1f}$ zeros in the ring at {('$10^{21}$' if g > 1e20 else f'$\\gamma_0\\approx{g:.6f}$')} ($q={int(Nb[g][1])}$ pairs)" for g in g0s)
             + r", each pair contributing at most $2\sum_j|a_j|\min(\bar D_2^2/U_1^4,\bar D_3^2/U_1^6)$; this is $\mathrm{Cap}_a$, at most " + sci_up(max(caps)) + r" in every row. (A sharper capacity, $q\max\{0,\sup_{\rm ring}D_a\}$, keeps the cancellation between kernels and is again a boundary maximum by Lemma~\ref{lem:maxp}; with $\mathrm{Cap}_a$ four orders below the slacks it would not change a verdict and is not used.) The pair-null and quadrupole kernels are essential here: a pure negative certificate has $D_a=-2\sum m_jK_{v_j}$, and the even kernels alone cannot keep this $\le0$ off the line." "\n\n")
    fh.write(r"\paragraph{Certified output.} Each certificate is re-derived by both verifiers: the boundary condition on cells with exact dyadic endpoints (initial width $2^{-10}$, bisected down to $2^{-17}$ where needed), each cell inequality including the rounding bound of Section~\ref{sec:fp} (floating point) or evaluated in ball arithmetic (Section~\ref{sec:arb}), the table reporting the largest certified cell value, which must be $\le0$; the capacity; and the target inequality. For a fixed certified $a$ the hypotheses \eqref{eq:dom}, \eqref{eq:strip} and the capacity do not involve $h_0$, so the conclusion holds for every depth $h$ at the centre with $D_a(0,h)+\ve_D(h)+\mathrm{Cap}_a<\widetilde\Marg_a$; this set is certified on cells $[i2^{-10},(i+1)2^{-10}]$ of $[0,\tfrac12]$ (bisected down to $2^{-17}$) with the Lipschitz bound $|\partial_hD_a|\le4\sum_j|a_j|\bar T_{1,j}\bar N_{1,j}$ (suprema over $|c|\le H$, $H$ the upper end of the dyadic block of width $2^{-6}$ containing the cell), adjacent certified cells being joined only where they share an endpoint; the maximal certified interval containing $h_0$, rounded inward, is the last column of Table~\ref{tab:strip}." "\n\n")
    fh.write(r"\paragraph{Scope.} ")
    for key, cov, H, S in facts:
        ds, g0, al = key; where = '$10^{21}$' if g0 > 1e20 else f'$\\gamma_0\\approx{g0:.6f}$'
        parts = []
        for h1, c in cov:
            hs = lambda hi: ('<\\tfrac12' if hi >= 0.5 else '\\le' + dn(hi))
            txt = ' and '.join((f'$0<h{hs(hi)}$' if lo == 0.0 else f'${up_(lo)}\\le h{hs(hi)}$') for lo, hi in c)
            parts.append(f"of depth $>{h1:g}$ if {txt}")
        fh.write(f"At {where}, $\\alpha={al}$, with no hypothesis on the other zeros, a pair at the centre forces a second off-line pair within $|\\gamma-\\gamma_0|\\le30$ " + '; '.join(parts) + '. ')
        if H > 0:
            fh.write(f"Taking for each $h$ a certified level $h_1>h$ whose range contains $h$, \\emph{{for every depth $0<h<{dn(H, 3)}$ the forced companion is strictly deeper than the pair}}. ")
        else:
            fh.write("At this centre the certified levels do not give strict deepening from $h=0$ on. ")
        inf_ = infeas.get(key)
        if inf_: fh.write("For " + ', '.join(f"$h_1={h:g}$" for h, _ in sorted(inf_)) + f" the linear programme found no admissible combination for the targets tried ($y_0\\in\\{{{','.join(sorted({f'{y:g}' for _, ys in inf_ for y in ys}, key=float))}\\}}$, with the present dictionary and parameters); this limit is an empirical property of that dictionary, not a proved obstruction (Section~\\ref{{sec:disc}}). ")
        fh.write("These are statements at one centre; they do not provide the uniformity in the centre discussed in Section~\\ref{sec:disc}.\n\n")
    gtxt = '; '.join(('$10^{21}$' if g > 1e20 else f'$\\gamma_0\\approx{g:.6f}$') for g in g0s)
    fh.write(r"\begin{table}[ht]\centering\footnotesize\setlength\tabcolsep{3.5pt}\caption{Sub-strip certificates (Theorem~\ref{thm:main}\ref{it:d}), centres " + gtxt + r": a pair at $(\gamma_0,h_0)$ forces another off-line pair of depth $>h_1$ within $|\gamma-\gamma_0|\le30$; no hypothesis on the other zeros. Slack $=\widetilde\Marg_a-D_a(0,h_0)-\mathrm{Cap}_a$ ($D_a$ including $\ve_D$, rounded down); $q$ is the pair bound of the ring; worst cell: upper bound for the largest certified boundary cell value; the last column is the certified range of depths $h$ at the centre for which the same $a$ gives $D_a(0,h)+\ve_D(h)+\mathrm{Cap}_a<\widetilde\Marg_a$, rounded inward. All rows from the verifier in ball arithmetic (Section~\ref{sec:arb}), with the same verdicts as the floating-point verifier.}\label{tab:strip}" "\n")
    fh.write(r"\begin{tabular}{@{}llrrrrrrrrrl@{}}\toprule height & $\alpha$ & $h_1$ & $y_0$ & $h_0$ & slack & $q$ & $\mathrm{Cap}_a$ & worst cell & $\#a_j\ne0$ & verdict & $h$-range \\ \midrule" "\n")
    for d, r in rows:
        c = r.get('h_cover'); cv = '--' if not c else ((f"$(0," if c[0] == 0.0 else f"$[{up_(c[0])},") + (r"\tfrac12)$" if c[1] >= 0.5 else f"{dn(c[1])}]$"))
        fh.write(f"{NAME[d['dataset']]} & {d['alpha']} & {d['h1']:g} & {r['y0']:g} & {r['h0']:.4f} & {dn(r['slack'],3)} & {int(d['q_far'])} & {sci_up(r['cap_far'])} & {sci_dn_neg(r['worst2d']) if r['worst2d'] < 0 else sci_up(r['worst2d'])} & {r['n_active']} & {'certified' if r['excluded'] else 'not certified'} & {cv} \\\\\n")
    fh.write(r"\bottomrule\end{tabular}\end{table}" "\n")
json.dump(chains, open(OUT + 'strip_chain.json', 'w'), indent=1)
print('ok', len(rows), {k: (v['strict_from0'], {h: c[0][0] for h, c in v['levels'].items()}) for k, v in chains.items()})
