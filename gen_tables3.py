"""LaTeX tables from results3_* files"""
import json, glob, os, numpy as np
OUT = 'tex/'
def load(fn): return [json.loads(l) for l in open(fn)] if os.path.exists(fn) else []
def f(x, p=3): return f'{x:.{p}f}'
def sci(x):
    if x is None or x == 0: return '0'
    e = int(np.floor(np.log10(abs(x)))); m = x/10**e; return f'{m:.1f}\\times10^{{{e}}}'
def g0s(g): return '$10^{21}$' if g >= 1e20 else f'{g:.3f}'
def mech(c): return 'P' if c['n_pos'] == 0 else 'Q'
HEAD = (r"\begin{tabular}{@{}lrrrrrrrrrr@{}}\toprule" "\n"
        r"$y_0$ & $D_a(0,h_0)$ & $\widetilde\Marg_a$ & slack & $s$ & $\#a_j\ne0$ & $n_+$ & $\sum|a_j|$ & tails & $\Err$ & mech. \\ \midrule" "\n")
def crow(y, c):
    return f"{y} & {f(c['D'],2)} & {f(c['Marg'],2)} & {f(c['slack'],3)} & {f(c['scale'],2)} & {c['n_active']} & {c['n_pos']} & {f(c['sum_abs_a'],2)} & {f(c['tails'],4)} & ${sci(c['errs'])}$ & {mech(c)} \\\\"
def certs_sorted(r): return sorted(((float(y), c) for y, c in r['certs'].items()), key=lambda t: t[0])
def scan_ok(r):
    """all grid values >= ystar certified (ignoring LP failures)?"""
    ys = [s for s in r['scan'] if s.get('y0') is not None and s['y0'] >= (r['ystar'] or 1e9) - 1e-9]
    fails = [s['y0'] for s in ys if s.get('feasible') and not s.get('excluded')]
    lpfail = [s['y0'] for s in ys if not s.get('feasible')]
    return fails, lpfail

all_rows = []
for fn in sorted(glob.glob('results/results4_*_a*.jsonl')):
    all_rows += load(fn)
by = {}
for r in all_rows: by.setdefault(r['dataset'], []).append(r)
NAME = {'E2': r'$8.44\times10^{9}$', 'E3': r'$3.06\times10^{10}$', 'B': r'$3.00\times10^{12}$', '1e21': r'$10^{21}$'}

# ---------------- summary
with open(OUT + 'tab_summary.tex', 'w') as fh:
    fh.write(r"\begin{table}[ht]\centering\small\caption{Smallest certified depth $y^\ast$ ($h_0=y^\ast/\cL$) at $u_0=0$, by height and prime cutoff $\alpha$; mech.\ P: pure negative certificate (Corollary~\ref{cor:pos}, $n_+=0$), Q: mixed certificate with positive weights (Corollary~\ref{cor:quad}); ``all above'': every grid value $y_0\ge y^\ast$ certified (LP failures, if any, in brackets).}\label{tab:summary}" "\n"
             r"\begin{tabular}{@{}llrrrrrl@{}}\toprule height & $\gamma_0$ & $\alpha$ & $e^{L}$ & $y^\ast$ & $h_0$ & slack at $y^\ast$ & mech. / all above \\ \midrule" "\n")
    for ds in ('E2', 'E3', 'B', '1e21'):
        for r in sorted(by.get(ds, []), key=lambda r: (-r['alpha'], r['g0'])):
            ys = r['ystar']
            if ys is None:
                fh.write(f"{NAME[ds]} & {g0s(r['g0'])} & {r['alpha']} & ${sci(np.exp(r['L']))}$ & \\multicolumn{{4}}{{l}}{{none on the grid}} \\\\\n"); continue
            c = r['certs'][str(ys)]; fails, lpf = scan_ok(r)
            fh.write(f"{NAME[ds]} & {g0s(r['g0'])} & {r['alpha']} & ${sci(np.exp(r['L']))}$ & {ys} & {f(ys/r['Lc'],4)} & {f(c['slack'],3)} & {mech(c)} / {'yes' if not fails else 'no: '+','.join(str(x) for x in fails)}{' ['+','.join(str(x) for x in lpf)+']' if lpf else ''} \\\\\n")
    fh.write(r"\bottomrule\end{tabular}\end{table}" "\n")

def write_ds(fname, dss, caption, label):
    with open(OUT + fname, 'w') as fh:
        rows = []
        for ds in dss: rows += by.get(ds, [])
        if not rows: fh.write('% no results yet\n'); return
        fh.write(r"\begin{table}[ht]\centering\scriptsize\caption{" + caption + r"}\label{" + label + "}\n")
        first = True
        for r in sorted(rows, key=lambda r: (r['T'], -r['alpha'], r['g0'])):
            fh.write(r"\par\medskip\noindent " + f"{NAME[r['dataset']]}, $\\gamma_0={g0s(r['g0'])}$, $\\alpha={r['alpha']}$, $\\cL={r['Lc']:.3f}$, $L={r['L']:.3f}$, prime powers $n<e^L$: ${sci(np.exp(r['L']))}$" + "\n\n")
            fh.write(HEAD)
            cs = certs_sorted(r)
            full = (r.get('idx') == 386359) or r['dataset'] != 'E2'
            for y, c in cs:
                if full or y == r['ystar']: fh.write(crow(y, c) + "\n")
            fh.write(r"\bottomrule\end{tabular}" "\n")
            if not full and r['ystar'] is not None:
                fails, lpf = scan_ok(r)
                fh.write(f"\\par\\noindent{{\\scriptsize (only the row $y_0=y^\\ast$ is shown; all grid values above it certified{' except '+str(fails) if fails else ''}{'; LP failure at '+str(lpf) if lpf else ''})}}\\par\n")
            first = False
        fh.write(r"\end{table}" "\n")
write_ds('tab_E2.tex', ['E2'], r"Certificates at height $8.44\times10^{9}$, $U=30$. $D_a(0,h_0)$ and $\widetilde\Marg_a$ as in Theorem~\ref{thm:main} and Remark~\ref{rem:certified}; $s$ the verification scale of Section~\ref{sec:lp}; $n_+$ the number of positive weights; tails $=\sum|a_j|\Tail_{v_j}$, $\Err=\sum|a_j|\Err_{v_j}$ (both already subtracted in $\widetilde\Marg_a$). The slack is $\widetilde\Marg_a-D_a(0,h_0)>0$.", 'tab:E2')
write_ds('tab_E3B.tex', ['E3', 'B'], r"Certificates at heights $3.0609\times10^{10}$ and $3.000175\times10^{12}$, $U=30$ (columns as in Table~\ref{tab:E2}).", 'tab:E3B')
with open(OUT + 'tab_1e21.tex', 'w') as fh:
    rows = by.get('1e21', [])
    fh.write(r"At $\gamma_0=10^{21}$ ($\cL=46.516$) no zero of $\zeta$ is used: the centre is the integer $10^{21}$ itself. The prime side for $\alpha=0.5$ runs over the primes up to $e^{L}=1.26\times10^{10}$ ($5.68\times10^{8}$ primes and the higher prime powers), streamed through a segmented sieve with double-double phases; the binned measure is computed once and the dictionary and the certificates are then independent of the primes." "\n\n")
    if rows:
        meta = json.load(open('results/measure_1e21_a0.5.json')) if os.path.exists('results/measure_1e21_a0.5.json') else {}
        fh.write(r"\begin{table}[ht]\centering\scriptsize\caption{Certificates at $\gamma_0=10^{21}$, $U=30$, $\alpha=0.5$ (columns as in Table~\ref{tab:E2}); " + (f"$\\pi(1.26\\times10^{{10}})={meta.get('nprimes','')}$ primes, $\\Sigma_w={meta.get('wsum',0):.1f}$, sieve and phases in {meta.get('time',0)/60:.0f} minutes." if meta else '') + r"}\label{tab:1e21}" "\n")
        for r in rows:
            fh.write(HEAD)
            for y, c in certs_sorted(r): fh.write(crow(y, c) + "\n")
            fh.write(r"\bottomrule\end{tabular}\end{table}" "\n")
            if r['ystar'] is not None:
                c = r['certs'][str(r['ystar'])]
                fh.write(f"\nIn words: if the zeros of $\\zeta$ with $|\\gamma-10^{{21}}|\\le30$ are on the critical line except for one pair at $\\tfrac12\\pm h+i\\cdot10^{{21}}$, then $h\\ne{r['ystar']/r['Lc']:.4f}$ and, by the union of the excluded regions (Table~\\ref{{tab:region}}), $h\\notin[0.0575,0.5)$: every grid depth above $y^\\ast$ is excluded pointwise and the continuous coverage starts at $h'\\cL=2.675$; a pair of depth $\\ge0.0575$ (or at one of the certified grid depths) at $10^{{21}}$ forces a second off-line pair within $30$ of it. The statement uses the primes below $1.26\\times10^{{10}}$ and nothing else about $\\zeta$ beyond \\eqref{{eq:Z}}.\n")
    else:
        fh.write(r"\begin{table}[ht]\centering\caption{Certificates at $10^{21}$.}\label{tab:1e21}(not yet computed)\end{table}" "\n")

# ---------------- regions
with open(OUT + 'fig_region.tex', 'w') as fh:
    regs = [r for r in all_rows if r.get('region')]
    if not regs: fh.write('% no region yet\n')
    else:
        fh.write(r"For the first centre of each data set and each $\alpha$ the excluded regions $\cR_a$ of all certified $a$ (one per grid depth) were computed on $|u|\le1$, $0<h'<\tfrac12$ with cells of side $10^{-3}$ and the row-wise Lipschitz constants of Lemma~\ref{lem:lipD}, and their union taken. Table~\ref{tab:region} reports the depth intervals covered on the vertical line $u=0$ (the targets were $y_0\le10$, so at $10^{21}$, where $\cL=46.5$, depths above $10/\cL=0.215$ were not targeted) and the largest $|u|$-interval on which \emph{every} depth $0.0005\le h'<0.5$ is excluded." "\n")
        fh.write(r"\begin{table}[ht]\centering\small\caption{Union of the excluded regions of the certified $a$'s (Theorem~\ref{thm:main}\ref{it:c}).}\label{tab:region}" "\n"
                 r"\begin{tabular}{@{}llrll@{}}\toprule height & $\gamma_0$ & $\alpha$ & depths excluded at $u=0$ & $u$-interval, all depths \\ \midrule" "\n")
        for r in sorted(regs, key=lambda r: (r['T'], -r['alpha'])):
            g = r['region']; Lc = r['Lc']
            fn = f"results/union4_{r['dataset']}_a{r['alpha']}_{r['idx']}.npy"
            Uu = np.load(fn); du = dh = 1e-3; ug = np.arange(-1.0, 1.0 + du/2, du); hg = np.arange(dh/2, 0.5, dh)
            col = Uu[np.argmin(np.abs(ug))]; idx = np.flatnonzero(col)
            if len(idx) == 0: dep = 'none'
            else:
                # contiguous blocks
                blocks = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
                dep = ', '.join(f"$[{hg[b[0]]*Lc:.3f},{hg[b[-1]]*Lc:.3f}]$" for b in blocks[:3]) + " (in units of $y=h'\\cL$)"
                if g['u0_all']: dep = "all $0.0005\\le h'<0.5$"
            iv = f"$[{g['u_full_cover'][0]:.3f},{g['u_full_cover'][1]:.3f}]$" if g['u_full_cover'] else '--'
            fh.write(f"{NAME[r['dataset']]} & {g0s(r['g0'])} & {r['alpha']} & {dep} & {iv} \\\\\n")
        fh.write(r"\bottomrule\end{tabular}\end{table}" "\n")
        if os.path.exists('tex/fig_union_E2.pdf'):
            fh.write(r"\begin{figure}[ht]\centering\includegraphics[width=\textwidth]{fig_union_E2.pdf}\caption{Union of the excluded regions (grey) at $\gamma_0=8\,436\,261\,499.928$ for $\alpha=0.9$ (left), $0.75$ (middle) and $0.5$ (right); the black curve is the lower edge, the dots the targets $(0,y_0/\cL)$ of the certificates; vertical axis $h'\cL$.}\label{fig:region}\end{figure}" "\n")

# ---------------- DH
dh = json.load(open('results/results4_dh.json')) if os.path.exists('results/results4_dh.json') else None
with open(OUT + 'sec_dh.tex', 'w') as fh:
    fh.write(r"""The Davenport--Heilbronn function \cite{DH1936} $f(s)=\sum_{n\ge1}c_nn^{-s}$, $c_n$ periodic modulo $5$ with $(c_1,\dots,c_5)=(1,\kappa,-\kappa,-1,0)$, $\kappa=(\sqrt{10-2\sqrt5}-2)/(\sqrt5-1)$, satisfies the functional equation of a Dirichlet $L$-function of conductor $5$ and odd parity, $\Lambda_H(s)=(5/\pi)^{(s+1)/2}\Gamma(\tfrac{s+1}2)f(s)=\Lambda_H(1-s)$, is entire, has no Euler product, and has zeros off the critical line; the eight with $0<\gamma<400$ are known \cite{Spira1994}: $\rho_1=0.8085171825+85.69934849i$, $\rho_2=0.6508300806+114.1633427i$, $\rho_3=0.5743560505+166.4793059i$, $0.7242576946+176.7024612i$, $0.8695305796+240.4046724i$, $0.8195495921+320.8764897i$, $0.7682231236+331.0502594i$, $0.6285081083+366.6409076i$ (and their mirrors). Lemma~\ref{lem:ef} holds for $f$ with the archimedean density $\Re\psi(\tfrac34+\tfrac{ir}2)+\log(5/\pi)$, without pole terms and with $\Lambda(n)$ replaced by the coefficients $\Lambda_H(n)$ of $-f'/f$ ($\Lambda_H(n)=c_n\log n-\sum_{d\mid n,\,d<n}\Lambda_H(d)c_{n/d}$; check: $\Lambda_H(6)=(1+\kappa^2)\log6$). Every lemma of Sections~\ref{sec:kernels}--\ref{sec:dom} is formal and applies verbatim. The tail (Lemma~\ref{lem:tail}) needs two inputs: the depth range of the zeros and a zero count. The depth range is a lemma: $f$ has infinitely many zeros with $\Re s>1$ \cite{DH1936}, but none with $\Re s\ge\sigma_1:=1.39514$, the root of $\sum_{n\ge2}|c_n|n^{-\sigma}=1$ (for $\Re s\ge\sigma_1$, $|f(s)|\ge1-\sum_{n\ge2}|c_n|n^{-\Re s}>0$), and by the functional equation $f(1-s)=\gamma(s)f(s)/\gamma(1-s)$ with $\gamma(s)=(5/\pi)^{(s+1)/2}\Gamma(\tfrac{s+1}2)$ the only zeros with $\Re s\le1-\sigma_1$ are the trivial ones at $s=-1,-3,\dots$, which are not in the zero sum of \eqref{eq:ef}. Hence every nontrivial zero has $|\Re\rho-\tfrac12|<\sigma_1-\tfrac12=0.8952$, and Lemma~\ref{lem:tail} is applied with $h_{\max}=0.9052$ (the proof of the lemma is unchanged; $C_v$ is the supremum over $|c|\le h_{\max}$). The zero count is the one unproved input of the control:
\begin{hypothesis}\label{hyp:dh}
$N_f(t)=\frac t{2\pi}\log\frac{5t}{2\pi e}+E_f(t)$ with $|E_f(t)|\le3$ for $t\ge e$, where $N_f$ counts all nontrivial zeros of $f$ with $0<\gamma\le t$.
\end{hypothesis}
This is the Riemann--von Mangoldt formula for $f$, which holds with $E_f(t)=O(\log t)$ (the proof for Dirichlet series with a functional equation applies); an explicit constant is not available to us, and the value $3$ is consistent with the computed count below ($E_f(400)=0.0$). The hypothesis is used only for the zeros outside the window $|\gamma-\gamma_0|\le U=25$. Because the depth range is now $0.9$ instead of $\tfrac12$, the kernel support is shortened to $L=6$ (coefficients $\Lambda_H(n)$, $n<e^{6}$) to keep the tails small; the dictionary is that of Section~\ref{sec:lp} with $\cL$ replaced by $L$. With $U=25$ the windows around $\rho_1$ and $\rho_2$ contain no other off-line zero (Spira's list below $400$), so the true pairs there are isolated in the sense of Theorem~\ref{thm:main}\ref{it:a}. The on-line zeros of $\Lambda_H(\tfrac12+it)$, $0<t<800$, were recomputed as sign changes of the real function $\Lambda_H(\tfrac12+it)$ on a grid of step $0.05$ refined by bisection (""")
    if dh: fh.write(f"{dh['n_online']} zeros, of which {dh['online_lt_400']} below $400$; the count $N_H(400)={dh['online_lt_400']}+16={dh['online_lt_400']+16}$ agrees with $\\frac{{400}}{{2\\pi}}\\log\\frac{{2000}}{{2\\pi e}}=303.0$")
    fh.write(r"""); they are used only to check the identity, not by the certificate.

\subsection*{Identity}
""")
    if dh:
        fh.write(r"With all computed zeros on the zero side, the two sides of \eqref{eq:zerosum} for $f$ and the quadrupole kernel are:" "\n" r"\begin{center}\small\begin{tabular}{@{}llrrrrr@{}}\toprule $\gamma_0$ & $h$ & $\widetilde W_{v_s}$ & zero side & difference & tail bound & $\Err^{(A)}$ \\ \midrule" "\n")
        for d in dh['identity']: fh.write(f"{d['g0']:.6f} & {d['h']:.6f} & {d['W']:.6f} & {d['Z']:.6f} & ${sci(d['diff'])}$ & {d['tail']:.4f} & {d['errA']:.4f} \\\\\n")
        fh.write(r"\bottomrule\end{tabular}\end{center}" "\n" r"The differences are within the tail bound and the archimedean error bound (large at these low heights, Lemma~\ref{lem:arch} with $\gamma_0\approx10^2$)." "\n")
    fh.write(r"""
\subsection*{Certificates}
Each row is a target $(\gamma_0,h_0)$; ``true'' means the target is the actual position of a zero of $f$. $\Phi_{\min}$ is the optimum of the linear programme (Section~\ref{sec:lp}): a certificate exists only if $\Phi_{\min}<0$.
""")
    if dh:
        fh.write(r"\begin{center}\small\begin{tabular}{@{}llrrrrrrl@{}}\toprule $\gamma_0$ & $h_0$ & $\Phi_{\min}$ & $D_a$ & $\widetilde\Marg_a$ & slack & $s$ & $\#a_j\ne0$ & verdict \\ \midrule" "\n")
        for key, c in dh['res'].items():
            g0, lab = key.split('_', 1)
            h0 = c['h0']; truth = lab == 'true'
            if c.get('excluded'):
                fh.write(f"{float(g0):.4f} & {h0:.4f}{' (true zero)' if truth else ''} & {f(c['phi_lp'],3)} & {f(c['D'],2)} & {f(c['Marg'],2)} & {f(c['slack'],2)} & {f(c['scale'],2)} & {c['n_active']} & excluded \\\\\n")
            else:
                fh.write(f"{float(g0):.4f} & {h0:.4f}{' (true zero)' if truth else ''} & {f(c['phi_lp'],4) if c.get('phi_lp') is not None else '--'} & -- & -- & -- & -- & -- & \\textbf{{not excluded}} \\\\\n")
        fh.write(r"\bottomrule\end{tabular}\end{center}" "\n")
        fh.write(r"At the three true zeros the programme finds no certificate: $\Phi_{\min}>0$, the prime side has exactly the room that the true pair occupies (the optimum is small and positive because the best $a$ nearly balances the pair against the window). At $\rho_1$ and $\rho_2$ the window $|\gamma-\gamma_0|\le25$ contains no other off-line zero, so the true pair is isolated in the sense of Theorem~\ref{thm:main}\ref{it:a} and the theorem \emph{requires} $D_a\ge\Marg_a$ for every admissible $a$: the programme confirms it. At $\rho_3$ the window contains the pair at $176.702$ as well, so only the accomplice form \ref{it:b} applies; the programme finds no certificate there either. At the same ordinates the wrong depths are excluded---correctly, since a second pair at the wrong depth would not be isolated---with one exception, $(114.163,0.05)$, where the short support $L=6$ imposed by the depth range of $f$ leaves no certificate (a non-exclusion is never an error of the method, only a lack of power); excluded is also every target at the heights $60$ and $140$, where no off-line zero lies within $25$ of the centre; the windows around $200$ and $300$ contain the known pairs at $176.702$ and $320.876$, so there only the accomplice form \ref{it:b} applies and those rows are consistent but not informative. The control is a conditional experimental validation (Hypothesis~\ref{hyp:dh}), not a proof of the implementation. The three behaviours are those the theorem predicts; none uses any property of $\zeta$ not shared by $f$." "\n")
print('tables written')
