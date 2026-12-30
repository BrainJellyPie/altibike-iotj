"""A steady wind is a tilted city.  usage: fig_tilt.py ROOT OUTDIR MATCHDIR"""
import sys, json
from figstyle import *
from matplotlib.patches import FancyArrowPatch, Wedge, Circle
from matplotlib.lines import Line2D
from fig_grid import grid
setup(); ROOT, O, MD = sys.argv[1:4]; RG = json.load(open(f'{ROOT}/out/summary.json'))['regions']; HELD = ['chi', 'msp', 'pdx', 'cmh', 'sj', 'lon', 'mtl', 'mex', 'bue']; ALL = ['sf', 'eb', 'bos', 'dc', 'jc', 'nyc'] + HELD
Q = {k: json.load(open(f'{MD}/match_{k}.json')) for k in ALL}; CR = {k: json.load(open(f'{MD}/cross_{k}.json')) for k in ALL}; rel = {k: RG[k]['split_half'] for k in ALL}; DS = {k: json.load(open(f'{MD}/desh_{k}.json')) for k in ALL}; H = 2.62; fig = plt.figure(figsize=(W, H)); KS = ('chi', 'bos')


def arrow3(ax, P, c, d, z, L, col):
    u = np.array(d) / np.hypot(*d) * L; a, b = P(c[0] - u[0], c[1] - u[1], z), P(c[0] + u[0], c[1] + u[1], z); ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>,head_width=3.2,head_length=5', lw=2.6, color='white', zorder=9, shrinkA=0, shrinkB=0)); ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>,head_width=2.6,head_length=4.4', lw=1.7, color=col, zorder=9.1, shrinkA=0, shrinkB=0))


for row, k in enumerate(KS):
    q = Q[k]; e = np.load(f'{MD}/match_{k}.npz'); a = np.load(f'{ROOT}/results_main/main_{k}.npz'); x, y = a['x'], a['y']; A, B = e['a'] - e['a'].mean(), e['b'] - e['b'].mean(); D = A - B; v = np.quantile(np.abs(np.r_[A, B]), .97); y0 = .462 - row * .462; m = (np.array(q['Wa']) + np.array(q['Wb'])) / 2; Wa, Wb = np.array(q['dW']), -np.array(q['dW'])
    for c, (h, W_, cmp) in enumerate(((A, Wa, RELIEF), (B, Wb, RELIEF), (D, None, DIV))):
        ax = fig.add_axes([.020 + c * .172, y0, .176, .455]); ax.axis('off'); X, Y, Z = grid(x, y, h, l=2.2, nug=.25); s = 1 / max(np.ptp(X), np.ptp(Y)); vv = v if c < 2 else np.quantile(np.abs(D), .97); zs = .16 / v / s; az = np.degrees(np.arctan2(Wa[1], Wa[0])) - 90 + 40; P = surface(ax, X * s, Y * s, Z, cmp, -vv, vv, view=(az, 34), zs=zs * s, base=np.nanmin(Z) - .35 * v, light=.30, skirt='#EFE6D3' if c < 2 else '#EDEFF2'); ax.set_aspect('equal'); ax.autoscale_view()
        if W_ is not None: cx, cy = X.mean() * s, Y.mean() * s; arrow3(ax, P, (cx, cy), W_, np.nanmax(Z) + .55 * v, .22, TEAL if c == 0 else OCHRE)
        ax.margins(.02)
    fig.text(.012, y0 + .22, NAMES[k], fontsize=8, fontweight='bold', rotation=90, ha='center', va='center')
for c, s in enumerate(('rides in one wind', 'in the opposite wind', 'difference')): fig.text(.022 + c * .172 + .088, .955, s, fontsize=8, ha='center', va='center', color=(TEAL, '#9A6A1E', INK)[c], fontweight='bold')
fig.text(.004, .955, '(a)', fontsize=8.5, fontweight='bold', va='center')
# ---- (b) dial
ax = fig.add_axes([.546, .055, .212, .83]); ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.62, 1.33); ax.add_patch(Circle((0, 0), 1, fc='#F7F4EC', ec='#8A939C', lw=.8, zorder=1)); ax.add_patch(Wedge((0, 0), 1, 160, 200, fc=PALE[BRICK], ec='none', zorder=1.1)); ax.add_patch(Circle((0, 0), .5, fc='none', ec='#C3C8CD', lw=.5, zorder=1.2))
for t in range(0, 360, 30): c, s = np.cos(np.radians(t)), np.sin(np.radians(t)); ax.plot([.94 * c, c], [.94 * s, s], c='#8A939C', lw=.6, zorder=1.3)
ax.add_patch(FancyArrowPatch((-.28, 0), (.66, 0), arrowstyle='-|>,head_width=4,head_length=6', lw=2.4, color=TEAL, zorder=2, shrinkA=0, shrinkB=0)); ax.text(.22, .15, 'wind', fontsize=7.6, color=TEAL, ha='center')
for k in ALL: t = np.radians(Q[k]['angle']); r = np.sqrt(max(Q[k]['r2'], 0)); mk, ln = region(k in HELD); ax.plot([0, r * np.cos(t)], [0, r * np.sin(t)], lw=.7, alpha=.5, zorder=3, **ln); ax.scatter(r * np.cos(t), r * np.sin(t), s=17, linewidths=.5 if k in HELD else .9, zorder=4, **mk)
ax.text(0, 1.07, 'ground rises to', fontsize=7.4, ha='center', va='bottom', color=INK); ax.text(-1.06, 0, 'upwind', fontsize=7.4, ha='right', va='center', color=BRICK, rotation=90); ax.text(1.06, 0, 'downwind', fontsize=7.4, ha='left', va='center', rotation=90, color=MUTE)
ax.legend(*region_keys(), loc='upper center', bbox_to_anchor=(0, -1.06), bbox_transform=ax.transData, ncols=2, fontsize=7.4, handlelength=.7, borderpad=0, borderaxespad=0, columnspacing=.7); fig.text(.548, .955, '(b)', fontsize=8.5, fontweight='bold', va='center'); fig.text(.574, .955, 'direction of the tilt', fontsize=8.5, va='center')
# ---- (c) measured against predicted
ax = fig.add_axes([.838, .612, .157, .285])
for k in ALL:
    p = np.array(CR[k]['pred']) / rel[k]
    for j, m in ((0, 'o'), (1, 's')): hd = k in HELD; mk, ln = region(hd); ax.errorbar(p[j], CR[k]['kept']['tilt'][j], yerr=1.96 * CR[k]['se'][j], fmt='none', ecolor=ln['c'], elinewidth=.7, alpha=.65, zorder=2); ax.scatter(p[j], CR[k]['kept']['tilt'][j], s=13 if hd else 11, marker=m, linewidths=.4 if hd else .9, zorder=3, **mk)
P_, T_ = np.array([np.array(CR[k]['pred']) / rel[k] for k in ALL]).ravel(), np.array([CR[k]['kept']['tilt'] for k in ALL]).ravel(); lim = 1.16 * max(np.abs(P_).max(), np.abs(T_).max()); ax.plot([-lim, lim], [-lim, lim], c=INK, lw=.8, ls=(0, (4, 2)), zorder=1); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); t = [-5, 0, 5]; ax.set_xticks(t, ['\u22125', '0', '5']); ax.set_yticks(t, ['\u22125', '0', '5']); ax.set_xlabel('predicted (m/km)', labelpad=1); ax.set_ylabel('measured (m/km)', labelpad=.5, fontsize=7.2)
ax.legend([Line2D([], [], marker='o', c=SLATE, ls='', ms=3.6), Line2D([], [], marker='s', c=SLATE, ls='', ms=3.4)], ['east', 'north'], loc='upper left', bbox_to_anchor=(-.04, 1.06), handlelength=.6, fontsize=7.2, labelspacing=.1); ax.text(.98, .04, f'r = {np.corrcoef(P_, T_)[0, 1]:.2f}', transform=ax.transAxes, ha='right', fontsize=7.6); fig.text(.783, .955, '(c)', fontsize=8.5, fontweight='bold', va='center'); fig.text(.808, .955, 'tilt components', fontsize=8.5, va='center')
# ---- (d) slope toward the wind: wind left in the trips, taken out, and wind of other weeks
ax = fig.add_axes([.838, .135, .157, .262]); up = lambda t, d: float(np.array(t) @ (-np.array(d)) / np.hypot(*d)); V = np.array([[up(CR[k]['kept']['tilt'], CR[k]['dW']), up(DS[k]['removed']['tilt'], DS[k]['dW']), np.mean([up(o['tilt'], o['dW']) for o in CR[k]['other']])] for k in ALL])
for i, k in enumerate(ALL): mk, ln = region(k in HELD); ax.plot([0, 1], V[i, :2], lw=.7, alpha=.55, zorder=2, **ln)
for c in range(3): ax.plot([c - .24, c + .24], [V[:, c].mean()] * 2, c=INK, lw=2., zorder=5, solid_capstyle='butt')
for i, k in enumerate(ALL): mk, ln = region(k in HELD); [ax.scatter(c + (0 if c < 2 else .026 * (i - 7)), V[i, c], s=12 if k in HELD else 10, linewidths=.35 if k in HELD else .8, zorder=4, **mk) for c in range(3)]
ax.axhline(0, c=MUTE, lw=.6, zorder=1); ax.set_xlim(-.4, 2.45); ax.set_ylim(-4, 7.6); ax.set_yticks([0, 5]); ax.set_xticks([0, 1, 2], ['wind\nkept', 'wind\nremoved', 'other\nweeks'], fontsize=7.1); ax.tick_params(axis='x', length=0, pad=1.5); ax.set_ylabel('slope (m/km)', labelpad=.5); fig.text(.783, .452, '(d)', fontsize=8.5, fontweight='bold', va='center'); fig.text(.808, .452, 'slope toward the wind', fontsize=8.5, va='center')
save(fig, O + '/fig2_tilt')
