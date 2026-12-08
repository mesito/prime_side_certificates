import json, glob, numpy as np, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); Lc = 21.01792803076803
files = {a: os.path.join(HERE, f'verified/union_E2_a{a}_386359.npy') for a in (0.9, 0.75, 0.5)}
files = {a: fn for a, fn in files.items() if os.path.exists(fn)}
recs = {}
for fn in glob.glob(os.path.join(HERE, 'verified/verified4_E2_a*.jsonl')):
    for l in open(fn):
        r = json.loads(l)
        if r['idx'] == 386359 and r.get('region'): recs[r['alpha']] = r
fig, axs = plt.subplots(1, len(files), figsize=(4.2*len(files), 3.4), sharey=True)
if len(files) == 1: axs = [axs]
du = dh = 1e-3; ug0 = np.arange(0.0, 1.0 + du/2, du); ug = np.concatenate([-ug0[:0:-1], ug0]); hg = np.arange(dh/2, 0.5, dh)
for ax, (a, fn) in zip(axs, sorted(files.items(), reverse=True)):
    U0 = np.load(fn); U = np.concatenate([U0[:0:-1], U0])
    ax.imshow(U.T[::-1], extent=[-1, 1, 0, 0.5*Lc], aspect='auto', cmap='Greys', vmin=0, vmax=1.6, interpolation='nearest')
    hmin = np.array([hg[np.flatnonzero(U[i])].min() if U[i].any() else np.nan for i in range(len(ug))])
    ax.plot(ug, hmin*Lc, 'k-', lw=0.7)
    r = recs.get(a)
    if r:
        for y, c_ in r['certs'].items():
            if c_.get('excluded'): ax.plot([0], [float(y)], 'o', color='C3', ms=2.5)
    ax.set_title(f'$\\alpha={a}$', fontsize=10); ax.set_xlabel(r'$u=\gamma-\gamma_0$'); ax.set_xlim(-1, 1); ax.set_ylim(0, 0.5*Lc)
axs[0].set_ylabel(r"$h'\,\mathcal{L}$")
fig.tight_layout(); os.makedirs(os.path.join(HERE, 'tex'), exist_ok=True); fig.savefig(os.path.join(HERE, 'tex/fig_union_E2.pdf')); print('ok', list(files))
