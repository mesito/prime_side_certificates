"""gen_tables.py -- LaTeX tables of the paper from the VERIFIED result files only (verified/verified4_*.json and their
region arrays, results/results_dh.json, results/measure_1e21_a0.5.json).  Output in tex/.
Every printed endpoint of a certified set is rounded INWARD (lower ends up, upper ends down), every printed slack and
margin DOWN and every printed defect D UP, so that no printed number claims more than was certified."""
import json, glob, os, numpy as np
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'tex/'); os.makedirs(OUT, exist_ok=True)
VDIR = os.environ.get('VERIFIED_DIR', 'verified_arb')     # the tables of the paper come from the ball-arithmetic verifier
def rnd(x, d, mode):
    q = Decimal(1).scaleb(-d); return str(Decimal.from_float(float(x)).quantize(q, rounding=mode))
def up_(x, d=3): return rnd(x, d, ROUND_CEILING)        # for lower ends of certified sets and for D
def dn(x, d=3): return rnd(x, d, ROUND_FLOOR)           # for upper ends, slacks, margins
def sci_up(x):
    if x == 0: return '0'
    e = int(np.floor(np.log10(abs(x)))); m = Decimal.from_float(x/10**e).quantize(Decimal('0.1'), rounding=ROUND_CEILING)
    if m >= 10: m, e = Decimal('1.0'), e + 1
    return f'{m}\\times10^{{{e}}}'

def measure_sentence(r21):
    """what the verifier did with the 10^21 measure, from the verified files (never asserted beyond them)"""
    ps = r21[0]['prime_side'] if r21 else {}
    if str(ps.get('measure', '')).startswith('ieee_measure'):
        t = (f"The verifier in ball arithmetic uses the measure built from the primes by \\texttt{{ieee\\_measure.py}} with the IEEE basic operations "
             f"({thin(ps['n_prime_powers'])} prime powers, nodes $b\\,2^{{-16}}$), whose SHA-256 it checks (Section~\\ref{{sec:arb}}).")
        fp = os.path.join(HERE, 'verified', 'verified4_1e21_a0.5_None.json')
        if os.path.exists(fp):
            t += ' ' + measure_sentence([json.load(open(fp))]).replace('The verifier', 'The floating-point verifier', 1)
        return t
    if ps.get('measure_source') == 'rebuilt from the primes':
        t = (f"The verifier rebuilt the measure from the {thin(ps['nprimes'])} primes and used the rebuilt one; ")
        if ps.get('max_abs_diff_vs_stored') == 0.0 and ps.get('rebuilt_sha256') == ps.get('measure_sha256'):
            return t + "it is bitwise identical to the stored measure (equal SHA-256)."
        return t + f"it differs from the stored measure by at most ${sci_up(ps['max_abs_diff_vs_stored'])}$ per bin."
    return "The verifier used the stored measure after checking its SHA-256."

def g0s(g): return '$10^{21}$' if g >= 1e20 else f'{g:.6f}'
def mech(c): return 'P' if c['n_pos'] == 0 else 'Q'
NAME = {'E2': r'$8.44\times10^{9}$', 'E3': r'$3.06\times10^{10}$', 'B': r'$3.00\times10^{12}$', '1e21': r'$10^{21}$'}
HEAD = (r"\begin{tabular}{@{}lrrrrrrrrrr@{}}\toprule" "\n"
        r"$y_0$ & $D_a(0,h_0)$ & $\widetilde\Marg_a$ & slack & cells & $\#a_j\ne0$ & $n_+$ & $\sum|a_j|$ & tails & $\Err$ & mech. \\ \midrule" "\n")
def crow(c):
    return (f"{c['y0']:g} & {up_(c['D'],2)} & {dn(c['Marg'],2)} & {dn(c['slack'],3)} & {c['online_cells']} & {c['n_active']} & {c['n_pos']} & {up_(c['sum_abs_a'],2)} & {up_(c['tails'],4)} & ${sci_up(c['errs'])}$ & {mech(c)} \\\\")
def certified(r): return [c for c in r['certs'] if c.get('excluded')]
def scan_ok(r):
    ys = [s for s in r['scan'] if s['y0'] >= (r['ystar'] if r['ystar'] is not None else 1e9) - 1e-12]
    return [s['y0'] for s in ys if s['lp_feasible'] and not s['excluded']], [s['y0'] for s in ys if not s['lp_feasible']]

rows = [json.load(open(fn)) for fn in sorted(glob.glob(os.path.join(HERE, VDIR, 'verified4_*.json')))]
by = {}
for r in rows: by.setdefault(r['dataset'], []).append(r)
allc = [c for r in rows for c in r['certs']]; good = [c for c in allc if c.get('excluded')]
json.dump(dict(n_certified=len(good), n_stored=len(allc), min_slack=min(c['slack'] for c in good), max_eps=max(c['eps_D'] for c in good),
               max_s=max(c['s'] for c in good), max_err_ratio=max(c['errs']/c['slack'] for c in good)), open(OUT + 'summary_numbers.json', 'w'), indent=1)

g0short = lambda g: '$10^{21}$' if g >= 1e20 else f'{g:.3f}'
with open(OUT + 'tab_summary.tex', 'w') as fh:
    fh.write(r"\begin{table}[ht]\centering\footnotesize\caption{Smallest certified depth $y^\ast$ ($h_0=y^\ast/\cL$) at $u_0=0$, by height and prime cutoff $\alpha$ (isolated form, Theorem~\ref{thm:main}\ref{it:a}; all values from the verifier in ball arithmetic, Section~\ref{sec:arb}); mech.\ P: pure negative certificate (Corollary~\ref{cor:pos}, $n_+=0$), Q: mixed certificate with positive weights (of the kind of Corollary~\ref{cor:quad}, not necessarily a single quadrupole kernel); ``all above'': every grid value $y_0\ge y^\ast$ certified. The grid rows certify the grid depths only; continuous statements are in Table~\ref{tab:region}.}\label{tab:summary}" "\n"
             r"\begin{tabular}{@{}llrrrrrl@{}}\toprule height & $\gamma_0$ & $\alpha$ & $e^{L}$ & $y^\ast$ & $h_0$ & slack at $y^\ast$ & mech. / all above \\ \midrule" "\n")
    for ds in ('E2', 'E3', 'B', '1e21'):
        for r in sorted(by.get(ds, []), key=lambda r: (-r['alpha'], r['g0'])):
            ys = r['ystar']
            if ys is None: fh.write(f"{NAME[ds]} & {g0short(r['g0'])} & {r['alpha']} & ${sci_up(np.exp(r['L']))}$ & \\multicolumn{{4}}{{l}}{{none on the grid}} \\\\\n"); continue
            c = next(c for c in r['certs'] if c['y0'] == ys); fails, lpf = scan_ok(r)
            fh.write(f"{NAME[ds]} & {g0short(r['g0'])} & {r['alpha']} & ${sci_up(np.exp(r['L']))}$ & {ys:g} & {up_(ys/r['Lc'],4)} & {dn(c['slack'],3)} & {mech(c)} / {'yes' if not fails else 'no: '+','.join(f'{x:g}' for x in fails)}{' ['+','.join(f'{x:g}' for x in lpf)+']' if lpf else ''} \\\\\n")
    fh.write(r"\bottomrule\end{tabular}\end{table}" "\n")

CAP = (r"$D_a(0,h_0)$ (including the rounding bound $\ve_D$) and $\widetilde\Marg_a$ as in Theorem~\ref{thm:main} and Remark~\ref{rem:certified}; ``cells'': number of cells of the adaptive verification of \eqref{eq:dom} on $[0,U]$; $n_+$ the number of positive weights; tails $=\sum|a_j|\Tail_{v_j}$, $\Err=\sum|a_j|\Err_{v_j}$ (both already subtracted in $\widetilde\Marg_a$). The slack is $\widetilde\Marg_a-D_a(0,h_0)>0$; $D_a$ is rounded up, $\widetilde\Marg_a$ and the slack down.")
def block(fh, r, full=True):
    fh.write(r"\par\medskip\noindent " + f"{NAME[r['dataset']]}, $\\gamma_0{'=' if r['g0'] >= 1e20 else '\\approx'}{g0s(r['g0'])}$, $\\alpha={r['alpha']}$, $\\cL={r['Lc']:.3f}$, $L={r['L']:.3f}$, prime powers $n<e^L$" + "\n\n" + HEAD)
    for c in certified(r):
        if full or c['y0'] == r['ystar']: fh.write(crow(c) + "\n")
    fh.write(r"\bottomrule\end{tabular}" "\n")
def tables(fname, groups, caption, label):
    """one table float per group (a list of centre records); the first carries the caption and the label"""
    with open(OUT + fname, 'w') as fh:
        for i, (grp, full) in enumerate(groups):
            fh.write(r"\begin{table}[ht]\centering\scriptsize" + (r"\caption{" + caption + r"}\label{" + label + "}\n" if i == 0 else r"\noindent\textsc{Table~\ref{" + label + r"}} (continued)\par" "\n"))
            for r in grp:
                block(fh, r, full)
                if not full:
                    fails, lpf = scan_ok(r)
                    fmt = lambda xs: '$' + ',\\ '.join(f'{x:g}' for x in xs) + '$'
                    fh.write(f"\\par\\noindent{{\\scriptsize (only the row $y_0=y^\\ast$ is shown; " + (f"grid values above it not certified: {fmt(fails)}" if fails else "all grid values above it certified") + (f"; no LP solution at {fmt(lpf)}" if lpf else '') + ")}\\par\n")
            fh.write(r"\end{table}" "\n")
E2 = sorted(by.get('E2', []), key=lambda r: (-r['alpha'], r['g0'])); main = [r for r in E2 if r['idx'] == 386359]; other = [r for r in E2 if r['idx'] != 386359]
tables('tab_E2.tex', [([r], True) for r in main] + ([(other, False)] if other else []), r"Certificates at height $8.44\times10^{9}$, $U=30$. " + CAP, 'tab:E2')
tables('tab_E3B.tex', [([r], True) for r in sorted(by.get('E3', []), key=lambda r: -r['alpha'])] + [([r], True) for r in sorted(by.get('B', []), key=lambda r: -r['alpha'])],
       r"Certificates at heights $3.0609\times10^{10}$ and $3.000175\times10^{12}$, $U=30$ (columns as in Table~\ref{tab:E2}).", 'tab:E3B')

meta = json.load(open(os.path.join(HERE, 'results/measure_1e21_a0.5.json')))
thin = lambda n: f"{n:,}".replace(',', '\\,')
with open(OUT + 'tab_1e21.tex', 'w') as fh:
    r21 = by.get('1e21', [])
    fh.write(f"At $\\gamma_0=10^{{21}}$ ($\\cL={meta['Lc']:.3f}$) no zero of $\\zeta$ is used: the centre is the integer $10^{{21}}$ itself. The prime side for $\\alpha=0.5$ runs over the primes up to $N=\\lfloor e^{{L}}\\rfloor={thin(meta['N'])}$ ($\\pi(N)={thin(meta['nprimes'])}$ primes and the higher prime powers), streamed through a segmented sieve with double-word phases; the binned measure ({thin(meta['nbins'])} bins, SHA-256 \\texttt{{{meta.get('sha256','')[:16]}\\dots}}) is computed once, and the dictionary and the certificates are then independent of the primes. " + measure_sentence(r21) + "\n\n")
    if r21:
        r = r21[0]
        fh.write(r"\begin{table}[ht]\centering\scriptsize\caption{Certificates at $\gamma_0=10^{21}$, $U=30$, $\alpha=0.5$ (columns as in Table~\ref{tab:E2}); " + f"$\\pi({thin(meta['N'])})={thin(meta['nprimes'])}$, $\\Sigma_w={meta['wsum']:.1f}$." + r"}\label{tab:1e21}" "\n" + HEAD)
        for c in certified(r): fh.write(crow(c) + "\n")
        fh.write(r"\bottomrule\end{tabular}\end{table}" "\n")
        reg = r.get('region')
        if reg:
            top = [b for b in reg['u0_blocks_h'] if b[1] >= 0.5]
            if top:
                lo = top[0][0]
                fh.write(f"\nIn words: if the zeros of $\\zeta$ with $|\\gamma-10^{{21}}|\\le30$ are on the critical line except for one pair at $\\tfrac12\\pm h+i\\cdot10^{{21}}$, then, by the union of the excluded regions (Table~\\ref{{tab:region}}), $h<{up_(lo,4)}$ (the certified coverage at $u=0$ is $[{up_(lo*r['Lc'],3)},{dn(0.5*r['Lc'],3)}]$ in units of $h\\cL$). The statement uses the primes below ${thin(meta['N'])}$ and nothing else about $\\zeta$ beyond \\eqref{{eq:Z}}.\n")

regs = [r for r in rows if r.get('region')]
with open(OUT + 'fig_region.tex', 'w') as fh:
    fh.write(r"For the first centre of each data set and the values of $\alpha$ in Table~\ref{tab:region} (and only for these) the excluded regions $\cR_a$ of all certified $a$ (one per grid depth) were computed by the floating-point verifier on $0\le u\le1$ (by the symmetry $D_a(-u,h')=D_a(u,h')$ this covers $|u|\le1$), $0\le h'\le\tfrac12$, with cells of side $2^{-10}$ whose endpoints are exact dyadic numbers, the Lipschitz constants of Lemma~\ref{lem:lipD} (suprema over the dyadic block of width $2^{-6}$ in $h'$ containing the cell) and a uniform rounding bound of Section~\ref{sec:fp} (every cell was confirmed in ball arithmetic, Section~\ref{sec:arb}), and their union taken. Table~\ref{tab:region} reports the depth intervals covered on the vertical line $u=0$ and the largest interval $|u|\le u^\ast$ on which \emph{every} depth $0<h'<\tfrac12$ is excluded (endpoints rounded inward)." "\n")
    fh.write(r"\begin{table}[ht]\centering\small\caption{Union of the excluded regions of the certified $a$'s (Theorem~\ref{thm:main}\ref{it:c}), for the centres listed only.}\label{tab:region}" "\n"
             r"\begin{tabular}{@{}llrll@{}}\toprule height & $\gamma_0$ & $\alpha$ & depths excluded at $u=0$ & $u^\ast$ (all depths for $|u|\le u^\ast$) \\ \midrule" "\n")
    for r in sorted(regs, key=lambda r: (r['L'] / r['alpha'], -r['alpha'])):
        g = r['region']; Lc = r['Lc']
        if g['u0_all']: dep = r"all $0<h'<\tfrac12$"
        elif g['u0_blocks_h']: dep = ', '.join(f"$h'\\cL\\in[{up_(a*Lc,3)},{dn(b*Lc,3)}]$" for a, b in g['u0_blocks_h'][:3])
        else: dep = 'none'
        iv = dn(g['u_full_cover'][1], 3) if g['u_full_cover'] else '--'
        fh.write(f"{NAME[r['dataset']]} & {g0s(r['g0'])} & {r['alpha']} & {dep} & {iv} \\\\\n")
    fh.write(r"\bottomrule\end{tabular}\end{table}" "\n")
    if os.path.exists(OUT + 'fig_union_E2.pdf'):
        fh.write(r"\begin{figure}[ht]\centering\includegraphics[width=\textwidth]{fig_union_E2.pdf}\caption{Union of the excluded regions (grey) at $\gamma_0\approx8\,436\,261\,499.928301$ for $\alpha=0.9$ (left), $0.75$ (middle) and $0.5$ (right); the black curve is the lower edge, the dots the targets $(0,y_0/\cL)$ of the certificates; vertical axis $h'\cL$.}\label{fig:region}\end{figure}" "\n")
print('tables written:', len(good), 'certified of', len(allc))
