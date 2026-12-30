"""The same docks on classic and on electric bikes.  usage: fig_ebike.py ROOT OUTDIR"""
import sys, json
from figstyle import *
from fig_grid import grid
setup(); ROOT, O = sys.argv[1:3]; KS = ['sf', 'dc', 'bos']; D = {k: json.load(open(f'{ROOT}/results_ebike/ebike_{k}.json')) for k in KS}; Z = {k: np.load(f'{ROOT}/results_ebike/ebike_{k}.npz') for k in KS}; H = 1.64; fig = plt.figure(figsize=(W, H)); CC, CE = NAVY, OCHRE; yr = dict(sf=2023, dc=2023, bos=2024)
# ---- (a) one city, three terrains
k = 'sf'; z = Z[k]; b0 = D[k]['classic']['b']; t = z['h'] - z['h'].mean(); hc = z['h_classic'] * 7. / b0; he = z['h_electric'] * 7. / b0; vmin, vmax = np.quantile(t, [.01, .985])
for c, (h, s, cl) in enumerate(((t, 'surveyed', INK), (hc, 'classic bikes', CC), (he, 'electric bikes', '#9A6A1E'))):
    ax = fig.add_axes([.002 + c * .1575, .07 / H, .150, 1.22 / H]); ax.axis('off'); X, Y, G = grid(z['x'], z['y'], h - np.median(h) + np.median(t), l=1.3); s_ = 1 / max(np.ptp(X), np.ptp(Y)); zs = .45 / (vmax - vmin) / s_; P = surface(ax, X * s_, Y * s_, G, RELIEF, vmin, vmax, view=(-63, 33), zs=zs * s_, base=vmin - .25 * (vmax - vmin), light=.34); ax.set_aspect('equal'); ax.autoscale_view(); ax.margins(0); fig.text(.002 + c * .1575 + .075, 1.292 / H, s, fontsize=8, ha='center', va='bottom', color=cl, fontweight='bold')
fig.text(.004, 1.4836 / H, '(a)', fontsize=8.5, fontweight='bold', va='bottom'); fig.text(.034, 1.4836 / H, 'San Francisco, relief of the dock area', fontsize=8.5, va='bottom')
# ---- (b) two-way time gap against slope
for j, k in enumerate(KS):
    ax = fig.add_axes([.524 + j * .0865, .36 / H, .080, .905 / H]); 
    for nm, c, m, ls, mf in (('classic', CC, 'o', '-', CC), ('electric', CE, 's', (0, (3.2, 1.3)), 'white')):
        q = np.array(D[k][nm]['curve']); s = np.linspace(-6, 6, 2); ax.plot(s, 2 * D[k][nm]['b'] * s / 100, c=c, lw=1.2, ls=ls, zorder=3); ax.errorbar(q[:, 0] * 100, q[:, 1], yerr=1.96 * q[:, 2], fmt=m, ms=3 if mf == CC else 2.7, c=c, mfc=mf, mec='white' if mf == CC else CE, mew=.35 if mf == CC else .8, elinewidth=.7, zorder=4)
    ax.axhline(0, c='#C3C8CD', lw=.5, zorder=1); ax.axvline(0, c='#C3C8CD', lw=.5, zorder=1); ax.set_xlim(-3.4, 3.4); ax.set_ylim(-.42, .42); ax.set_xticks([-2, 0, 2]); ax.set_yticks([-.4, -.2, 0, .2, .4], ['\u22120.4', '', '0', '', '0.4'] if j == 0 else ['', '', '', '', '']); ax.text(.5, 1.03, dict(sf='San Fran.', dc='Washington', bos='Boston')[k], transform=ax.transAxes, fontsize=7.2, ha='center', va='bottom', fontweight='bold')
    if j == 0: ax.set_ylabel('log-time difference', labelpad=-1.5, fontsize=7.4, y=.62); ax.annotate('(b)', (-.50, 1), (0, 15.74), xycoords='axes fraction', textcoords='offset points', fontsize=8.5, fontweight='bold', va='bottom', annotation_clip=False); ax.annotate('uphill against downhill', (-.50, 1), (15.5, 15.74), xycoords='axes fraction', textcoords='offset points', fontsize=8.5, va='bottom', annotation_clip=False)
    if j == 1: ax.set_xlabel('mean slope of the pair (%)'); ax.text(-3.25, .315, 'classic', fontsize=7.2, color=CC, fontweight='bold', zorder=6, path_effects=[pe.withStroke(linewidth=1.8, foreground='white')]); ax.text(-3.25, .195, 'electric', fontsize=7.2, color='#9A6A1E', fontweight='bold', zorder=6, path_effects=[pe.withStroke(linewidth=1.8, foreground='white')])
    ax.text(3.2, -.385, f"\u2212{100 * (1 - D[k]['electric']['b'] / D[k]['classic']['b']):.0f}%", fontsize=7.6, ha='right', va='bottom', color='#9A6A1E', zorder=6, path_effects=[pe.withStroke(linewidth=1.8, foreground='white')])
# ---- (c) trip time against the headwind measured by the weather stations
ax = fig.add_axes([.842, .36 / H, .152, 1.075 / H]); G_ = {k: json.load(open(f'{ROOT}/results_ebike/ebikegain_{k}.json')) for k in ('chi', 'bos', 'dc', 'sf')}
for k, m, dx in zip(G_, 'Dso^', (-.21, -.07, .07, .21)):                             # cities set apart sideways so that every interval can be read
    for nm, c, ls in (('classic', CC, '-'), ('electric', CE, (0, (3.2, 1.3)))): q = np.array(G_[k][nm]['curve']); cl = nm == 'classic'; eb = ax.errorbar(q[:, 0] + dx, q[:, 1], yerr=1.96 * q[:, 2], c=c, lw=1.1, ls=ls, marker=m, ms=3.2 if cl else 3., mfc=c if cl else 'white', mec='white' if cl else c, mew=.35 if cl else .8, elinewidth=.6, zorder=4 if cl else 3)
ax.axhline(0, c='#C3C8CD', lw=.5, zorder=1); ax.set_xlabel('wind speed (m/s)'); ax.set_ylabel('log-time difference', labelpad=1.5); ax.set_xlim(0, 8); ax.set_ylim(-.012, .094); ax.set_yticks([0, .04, .08], ['0', '0.04', '0.08']); ax.set_xticks([0, 2, 4, 6])
from matplotlib.lines import Line2D
ax.legend([Line2D([], [], marker=m, c=SLATE, ls='', ms=3.2) for m in 'Dso^'], ['Chicago', 'Boston', 'Washington', 'San Fran.'], loc='upper left', bbox_to_anchor=(-.01, 1.05), fontsize=7, handlelength=.6, labelspacing=.05, handletextpad=.35, borderpad=.1); title(ax, 'against and with wind', 'c', x=-.33)
save(fig, O + '/fig3_ebike')
