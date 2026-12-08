import json, glob, numpy as np
OUT='tex/tab_strip.tex'
rows=[]
for fn in sorted(glob.glob('results/results_strip_*.json')):
    d=json.load(open(fn))
    for r in d['results']:
        if r.get('feasible', True) is False: continue
        rows.append((d['dataset'], d['alpha'], d['g0'], d['Lc'], d['h1'], r))
NAME={'E2':r'$8.44\times10^{9}$','E3':r'$3.06\times10^{10}$','B':r'$3.00\times10^{12}$','1e21':r'$10^{21}$'}
best={}
for ds,al,g0,Lc,h1,r in rows:
    key=(ds,al,h1,r['y0'])
    if key not in best or (r['excluded'] and not best[key][5]['excluded']) or (r['excluded']==best[key][5]['excluded'] and r['slack']>best[key][5]['slack']): best[key]=(ds,al,g0,Lc,h1,r)
rows=sorted(best.values(), key=lambda t:(t[0]!='E2', t[0], -t[1], t[4], t[5]['y0']))
with open(OUT,'w') as fh:
    fh.write(r"""Theorem~\ref{thm:main}\ref{it:d} is implemented with $U_1=12$, $U=30$. By Lemma~\ref{lem:maxp} the condition \eqref{eq:strip} is imposed and verified on the boundary of $[-U_1,U_1]\times[0,h_1]$ only: the linear programme of Section~\ref{sec:lp} receives the additional constraints $D_a(u_i,h_i)+r\,\Lip\le0$ at the nodes of the top edge (step $0.002$) and of the two sides (step $0.001$), with the local Lipschitz constants of Lemma~\ref{lem:lipD} for $\sum_j(p_j+m_j)=1$ and $r=1.5\times10^{-3}$ the sum of the node half-spacing and the half-width of the verification cells (the rows of the programme are scaled to unit maximum, without which HiGHS declares the problem infeasible), and the solution is then verified on cells of width $10^{-3}$ covering the three edges, each cell inequality including the rounding bound of Remark~\ref{rem:certified}: the table reports the worst certified cell value, which must be $\le0$. The ring $12\le|u|\le30$ is handled by counting: by \eqref{eq:Z}, $N(b)-N(a)\le(b-a)\log(b/2\pi)/2\pi+\bar E(a)+\bar E(b)$ gives at most $\bar N=165.0$ zeros in the ring at $8.4\times10^9$ ($q=82$ pairs) and $\bar N=322.2$ at $10^{21}$ ($q=161$), each pair contributing at most $2\sum_j|a_j|\min(\bar D_2^2/U_1^4,\bar D_3^2/U_1^6)$; this is $\mathrm{Cap}_a$, below $10^{-3}$ in every row. (A sharper capacity, $q\max\{0,\sup_{\rm ring}D_a\}$, keeps the cancellation between kernels and is again a boundary maximum by Lemma~\ref{lem:maxp}; with $\mathrm{Cap}_a$ already four orders below the slacks it would not change a verdict and is not used.) \emph{Depth coverage.} For a fixed certified $a$ the hypotheses \eqref{eq:dom}, \eqref{eq:strip} and the capacity do not involve $h_0$, so the conclusion holds for every depth $h$ at the centre with $D_a(0,h)+\ve_D(h)+\mathrm{Cap}_a<\widetilde\Marg_a$; this set is certified on cells of width $10^{-3}$ in $h$ with the Lipschitz bound $|\partial_hD_a|\le4\sum_j|a_j|\bar T_{1,j}\bar N_{1,j}$ (suprema over $|c|\le H$, $H$ the upper end of the $0.01$-block of the cell) and is the last column of Table~\ref{tab:strip}. Taking the union over the rows at each $h_1$ gives, at $8.44\times10^9$, $\alpha=0.9$: a pair at the centre of \emph{any} depth $0<h\le\tfrac12$ forces a companion of depth $>0.1$; of depth $>0.15$ if $h\ge0.094$; $>0.2$ if $h\ge0.161$; $>0.25$ if $h\ge0.216$. In particular for every $0<h<0.25$ the forced companion is strictly deeper than the pair. At $10^{21}$, $\alpha=\tfrac12$: $h\ge0.085$ forces a companion of depth $>0.02$ and $h\ge0.106$ one of depth $>0.05$; at $8.44\times10^9$ with $\alpha=0.75$: $h\ge0.121$ forces depth $>0.1$. The pair-null and quadrupole kernels are essential here: a pure negative certificate has $D_a=-2\sum m_jK_{v_j}$, and the even kernels alone cannot keep this $\le0$ off the line.

\begin{table}[ht]\centering\footnotesize\setlength\tabcolsep{3.5pt}\caption{Sub-strip certificates (Theorem~\ref{thm:main}\ref{it:d}): a pair at $(\gamma_0,h_0)$ forces another off-line pair of depth $>h_1$ within $|\gamma-\gamma_0|\le30$; no hypothesis on the other zeros. Slack $=\widetilde\Marg_a-D_a(0,h_0)-\ve_D-\mathrm{Cap}_a$; $q$ is the pair bound of the ring; the last column is the certified range of depths $h$ at the centre for which the same $a$ gives $D_a(0,h)+\ve_D(h)+\mathrm{Cap}_a<\widetilde\Marg_a$ (cells of width $10^{-3}$ with the Lipschitz constant in $h$), so the conclusion holds for every $h$ in it.}\label{tab:strip}
\begin{tabular}{@{}llrrrrrrrrrl@{}}\toprule height & $\alpha$ & $h_1$ & $y_0$ & $h_0$ & slack & $q$ & $\mathrm{Cap}_a$ & worst cell & $\#a_j\ne0$ & verdict & $h$-range \\ \midrule
""")
    def cov(r):
        c=r.get('h_cover')
        if not c: return '--'
        lo='0' if c[0]<=0 else f"{c[0]:.3f}"; hi='0.5' if c[1]>=0.5 else f"{c[1]:.3f}"
        return f"$({lo},{hi}]$" if lo=='0' else f"$[{lo},{hi}]$"
    for ds,al,g0,Lc,h1,r in rows:
        def sci(v):
            if v == 0: return '0'
            e = int(np.floor(np.log10(abs(v)))); m = v/10**e; return f"${m:.1f}\\times10^{{{e}}}$"
        fh.write(f"{NAME[ds]} & {al} & {h1} & {r['y0']} & {r['h0']:.4f} & {r['slack']:.3f} & {int(r.get('q_far',0))} & {sci(r['cap_far'])} & {sci(r['worst2d'])} & {r['n_active']} & {'certified' if r['excluded'] else 'not certified'} & {cov(r)} \\\\\n")
    fh.write(r"\bottomrule\end{tabular}\end{table}" "\n")
print('ok', len(rows))
