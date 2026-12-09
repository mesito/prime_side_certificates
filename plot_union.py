"""plot_union.py -- Figure 1 (union of the excluded regions at the E2 centre) from the verifier's region arrays."""
import json, numpy as np, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
VDIR = os.environ.get('VERIFIED_DIR', 'verified_arb')     # the tables of the paper come from the ball-arithmetic verifier
recs = {}
for a in (0.9, 0.75, 0.5):
    fn = os.path.join(HERE, VDIR, f'verified4_E2_a{a}_386359.json')
    if os.path.exists(fn) and os.path.exists(fn.replace('.json', '_union.npy')): recs[a] = json.load(open(fn))
fig, axs = plt.subplots(1, len(recs), figsize=(4.2*len(recs), 3.4), sharey=True)
if len(recs) == 1: axs = [axs]
for ax, (a, r) in zip(axs, sorted(recs.items(), reverse=True)):
    Lc = r['Lc']; U0 = np.load(os.path.join(HERE, VDIR, f'verified4_E2_a{a}_386359_union.npy'))      # cells [i,i+1]2^-10 x [j,j+1]2^-10, u >= 0
    du = r['region']['cell']; nu, nh = U0.shape
    U = np.concatenate([U0[::-1], U0]); ue = np.concatenate([-np.arange(nu, 0, -1)*du, np.arange(0, nu + 1)*du])
    he = np.arange(nh + 1)*du
    ax.pcolormesh(ue, he*Lc, U.T, cmap='Greys', vmin=0, vmax=1.6, shading='flat', rasterized=True)
    hmin = np.array([he[np.flatnonzero(U[i])].min() if U[i].any() else np.nan for i in range(U.shape[0])])
    ax.step(np.r_[ue[:-1]], hmin*Lc, 'k-', lw=0.7, where='post')
    for c in r['certs']:
        if c.get('excluded'): ax.plot([0], [c['y0']], 'o', color='C3', ms=2.5)
    ax.set_title(f'$\\alpha={a}$', fontsize=10); ax.set_xlabel(r'$u=\gamma-\gamma_0$'); ax.set_xlim(-1, 1); ax.set_ylim(0, 0.5*Lc)
axs[0].set_ylabel(r"$h'\,\mathcal{L}$")
fig.tight_layout(); os.makedirs(os.path.join(HERE, 'tex'), exist_ok=True); fig.savefig(os.path.join(HERE, 'tex/fig_union_E2.pdf'), dpi=300); print('ok', list(recs))
