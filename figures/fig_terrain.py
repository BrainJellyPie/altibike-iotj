"""Recovered terrain against the surveyed terrain.  usage: fig_terrain.py ROOT OUTDIR"""
import sys, json
from figstyle import *
from terrain import kern
from scipy.interpolate import RegularGridInterpolator
setup(); ROOT, O = sys.argv[1:3]; S = json.load(open(f'{ROOT}/out/summary.json')); DES, HELD = ['sf', 'eb', 'bos', 'dc', 'jc', 'nyc'], ['chi', 'msp', 'pdx', 'cmh', 'sj', 'lon', 'mtl', 'mex', 'bue']; ALL = DES + HELD; A = {k: np.load(f'{ROOT}/results_main/main_{k}.npz') for k in ALL}
FH = 2.74; fig = plt.figure(figsize=(W, FH))


def grid(k, h, n=74, l=1.6, pad=.35):
    a = A[k]; x, y = a['x'], a['y']; q = (np.abs(x - np.median(x)) < np.quantile(np.abs(x - np.median(x)), .985)) & (np.abs(y - np.median(y)) < np.quantile(np.abs(y - np.median(y)), .985)); x, y, h = x[q], y[q], h[q]; gx, gy = np.linspace(x.min() - pad, x.max() + pad, n), np.linspace(y.min() - pad, y.max() + pad, n)
    X, Y = np.meshgrid(gx, gy); K = kern(x, y, l) + .06 * np.eye(len(x)); D = np.sqrt((X.ravel()[:, None] - x) ** 2 + (Y.ravel()[:, None] - y) ** 2) * np.sqrt(3) / l; m = np.median(h); Z = m + ((1 + D) * np.exp(-D)) @ np.linalg.solve(K, h - m); return X, Y, Z.reshape(n, n), x, y, h


# ---- (a) block diagrams, surveyed above and recovered below
cities = ['pdx', 'mtl', 'sf', 'dc', 'eb', 'msp']; xs = np.linspace(.016, .832, 6); w = .170
for c, k in enumerate(cities):
    a = A[k]; t = a['htrue'] - a['htrue'].mean(); r = (a['h2'] - a['h2'].mean()) * S['terrain_scale'][k]; vmin, vmax = np.quantile(t, [.01, .985]); vmax = max(vmax, vmin + 20)
    for j, (h, y0) in enumerate(((t, 1.985 / FH), (r, 1.395 / FH))):
        ax = fig.add_axes([xs[c], y0, w, .615 / FH]); ax.axis('off'); X, Y, Z, x, y, hh = grid(k, h); s = 1 / max(np.ptp(X), np.ptp(Y)); zs = .27 / (vmax - vmin) / s; P = surface(ax, X * s, Y * s, Z, RELIEF, vmin, vmax, view=(-63, 33), zs=zs * s, base=vmin - .22 * (vmax - vmin), light=.34)
        i = np.random.default_rng(1).permutation(len(x))[:90]; u, v = P(x[i] * s, y[i] * s, RegularGridInterpolator((Y[:, 0], X[0]), Z)(np.c_[y[i], x[i]]) + .01 * (vmax - vmin)); ax.scatter(u, v, s=1.1, c=INK, linewidths=0, zorder=6, alpha=.8); ax.set_aspect('equal'); ax.autoscale_view(); ax.margins(0, .0)
        if j == 0: fig.text(xs[c] + w / 2, 2.675 / FH, NAMES[k], fontsize=8, ha='center', va='center', fontweight='bold')
        else: fig.text(xs[c] + w / 2, 1.345 / FH, f"r = {S['terrain_r']['ALTIBIKE'][k]:.2f},  {S['terrain_rmse']['ALTIBIKE'][k]:.2f} m", fontsize=7.4, ha='center', va='center', color=BRICK)
for y0, s, c in ((2.29 / FH, 'surveyed', MUTE), (1.70 / FH, 'from bikes', BRICK)): fig.text(.010, y0, s, fontsize=7.6, rotation=90, ha='center', va='center', color=c, fontweight='bold')
fig.text(.004, 2.675 / FH, '(a)', fontsize=8.5, fontweight='bold', va='center')

# ---- (b) all docks
ax = fig.add_axes([.061, .365 / FH, .236, .715 / FH]); X = np.concatenate([A[k]['htrue'] - A[k]['htrue'].mean() for k in HELD]); Y = np.concatenate([(A[k]['h2'] - A[k]['h2'].mean()) * S['terrain_scale'][k] for k in HELD])
hb = ax.hexbin(X, Y, gridsize=(46, 22), extent=(-45, 80, -55.5, 60), bins='log', cmap=ramp('hx', ['#E9E3D2', '#C9D3C0', '#7FB0B0', '#2F6F8F', '#1B355A']), mincnt=1, linewidths=.15, edgecolors='white', zorder=3); ax.plot([-53, 60], [-53, 60], c=BRICK, lw=1., ls=(0, (4, 2)), zorder=5)
ax.set_xlim(-45, 80); ax.set_ylim(-53, 60); ax.set_xticks([-40, 0, 40, 80]); ax.set_yticks([-40, 0, 40]); ax.set_xlabel('surveyed height (m)'); ax.set_ylabel('from bikes (m)', labelpad=1.5); title(ax, f'{len(X):,} docks, test regions', 'b', x=-.2)
ca = fig.add_axes([.072, .995 / FH, .066, .055 / FH]); cb = fig.colorbar(hb, cax=ca, orientation='horizontal'); cb.outline.set_linewidth(.4); ca.tick_params(labelsize=7, length=1.5, pad=1); ca.set_xticks([1, 10, 100], ['1', '10', '100']); ca.minorticks_off(); fig.text(.1425, 1.0225 / FH, 'docks', fontsize=7, va='center', color=MUTE)

# ---- (c) every method, region by region
ax = fig.add_axes([.462, .365 / FH, .325, .715 / FH]); T = S['terrain_rmse']; keep = [m for m in T if m != 'ALTIBIKE']; keep = sorted(keep, key=lambda m: T[m]['held'])[:6]; ms = ['ALTIBIKE'] + keep; r = np.random.default_rng(0)
for i, m in enumerate(ms):
    v = np.array([T[m][k] / S['flat'][k] for k in ALL]); c = BRICK if m == 'ALTIBIKE' else SLATE; y = len(ms) - 1 - i; ax.plot(np.quantile(v, [.25, .75]), [y, y], c=c, lw=4.6, alpha=.25, solid_capstyle='round', zorder=2); ax.scatter(v, y + np.linspace(-.26, .26, 15)[r.permutation(15)], s=5.5, c=c, alpha=.75, linewidths=0, zorder=3); ax.plot([np.median(v)] * 2, [y - .36, y + .36], c=c, lw=1.8, zorder=4)
ax.axvline(1, c=INK, lw=.7, ls=(0, (3, 2)), zorder=1); ax.set_yticks(range(len(ms))); lab = [m.replace(' (supervised)', '*').replace('HodgeRank (slope)', 'HodgeRank').replace('HodgeRank (log time)', 'HodgeRank, log') for m in ms][::-1]; ax.set_yticklabels(lab, fontsize=7.2); ax.get_yticklabels()[-1].set_color(BRICK); ax.get_yticklabels()[-1].set_fontweight('bold'); ax.set_xscale('log'); ax.set_xlim(.15, 7.4); ax.set_xticks([.2, .5, 1, 2, 5], ['0.2', '0.5', '1', '2', '5']); ax.minorticks_off(); ax.set_ylim(-.6, len(ms) - .4); ax.set_xlabel('height error / height s.d. of the region'); ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False); title(ax, 'height error in fifteen regions', 'c', x=-.36); ax.text(1.25, 0, 'flat map', fontsize=7, color=MUTE, va='center')

# ---- (d) interval coverage and size of the error in all regions
ax = fig.add_axes([.858, .365 / FH, .132, .715 / FH]); q = np.linspace(.05, .98, 30); from scipy.stats import norm
for g, c, l, ls in ((HELD, BRICK, 'test', '-'), (DES, NAVY, 'development', (0, (3.2, 1.3)))):
    cv = np.array([[np.mean(np.abs(S['terrain_z'][k]) < norm.ppf(.5 + p / 2)) for p in q] for k in g]); ax.plot(q * 100, cv.mean(0) * 100, c=c, lw=1.5, ls=ls, label=l, zorder=4 + (l == 'development')); ax.fill_between(q * 100, np.quantile(cv, .25, 0) * 100, np.quantile(cv, .75, 0) * 100, color=c, alpha=.15, lw=0)
ax.plot([0, 100], [0, 100], c='#8A939C', lw=.8, zorder=1); ax.set_xlim(0, 102); ax.set_ylim(0, 102); ax.set_xticks([0, 50, 100]); ax.set_yticks([0, 50, 100]); ax.set_xlabel('stated coverage (%)'); ax.set_ylabel('observed (%)', labelpad=1); ax.legend(loc='lower right', bbox_to_anchor=(1.05, -.03), handlelength=1.55, labelspacing=.1, borderpad=.1, fontsize=7.1); title(ax, 'interval coverage', 'd', x=-.36)
save(fig, O + '/fig4_terrain')
