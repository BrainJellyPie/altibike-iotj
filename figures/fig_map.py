"""The recovered wind compared with every weather station around a city.  usage: fig_map.py ROOT OUTDIR"""
import sys, json
from figstyle import *
from matplotlib.patches import Circle, PathPatch, Polygon
from matplotlib.path import Path
setup(); ROOT, O = sys.argv[1:3]; D = json.load(open(f'{ROOT}/out/localize.json')); C = f'{ROOT}/cache'; FH = 1.79; fig = plt.figure(figsize=(W, FH)); RAD = 1300.
CM = ramp('corr', ['#5B7FA8', '#A9BFD3', '#F3EFE4', '#EBCF97', '#D59A4C', '#B2503F', '#7A1F2B']); norm = mc.TwoSlopeNorm(0.15, -.3, .9)


def aeqd(la, lo, la0, lo0):
    la, lo, a, b = [np.radians(np.asarray(v, float)) for v in (la, lo, la0, lo0)]; c = np.arccos(np.clip(np.sin(a) * np.sin(la) + np.cos(a) * np.cos(la) * np.cos(lo - b), -1, 1)); k = np.where(c < 1e-9, 1, c / np.maximum(np.sin(c), 1e-9)); return 6371 * k * np.cos(la) * np.sin(lo - b), 6371 * k * (np.cos(a) * np.sin(la) - np.sin(a) * np.cos(la) * np.cos(lo - b))


def rings(f):
    for g in json.load(open(f'{C}/{f}.geojson'))['features']:
        t, c = g['geometry']['type'], g['geometry']['coordinates']
        for q in ([c] if t in ('Polygon', 'LineString') else c): yield (q if t in ('Polygon', 'MultiPolygon') else [q])


land, lakes, st, bd = [list(rings(f)) for f in ('ne_50m_land', 'ne_50m_lakes', 'ne_50m_admin_1_states_provinces_lines', 'ne_50m_admin_0_boundary_lines_land')]
cities = ['chi', 'mtl', 'bos', 'lon']; w = .1875; h = w * W / FH
for c, k in enumerate(cities):
    d = D[k]; ax = fig.add_axes([.004 + c * .1965, .28 / FH, w, h]); ax.set_xlim(-RAD * 1.01, RAD * 1.01); ax.set_ylim(-RAD * 1.01, RAD * 1.01); ax.axis('off'); clip = Circle((0, 0), RAD, transform=ax.transData, fc='#DCE7EE', ec='none', zorder=0); ax.add_patch(clip)
    def poly(R_, fc, ec, lw, z, close=True):
        for p in R_:
            q = np.array(p[0], float); u, v = aeqd(q[:, 1], q[:, 0], d['lat'], d['lon'])
            far = np.hypot(u, v) > 6500
            if far.all() or np.hypot(u, v).min() > RAD * 1.6 and not close: continue
            if close:
                if np.hypot(u, v).min() > RAD * 1.6 and len(q) < 400: continue
                g = np.hypot(u, v); s = np.minimum(1, 5500 / np.maximum(g, 1)); pt = PathPatch(Path(np.c_[u * s, v * s]), fc=fc, ec=ec, lw=lw, zorder=z)
            else: pt = PathPatch(Path(np.c_[u, v]), fc='none', ec=ec, lw=lw, zorder=z)
            ax.add_patch(pt); pt.set_clip_path(clip)
    poly(land, '#F6F1E4', '#9C8F78', .45, 1); poly(lakes, '#DCE7EE', '#9C8F78', .3, 1.1); poly(st, None, '#CFC5AE', .3, 1.2, False); poly(bd, None, '#A99C82', .45, 1.25, False)
    s = [q for q in d['stations'] if q[2] < RAD * .985]; x, y = aeqd([q[0] for q in s], [q[1] for q in s], d['lat'], d['lon']); r = np.array([q[3] for q in s]); g = np.linspace(-RAD, RAD, 160); X, Y = np.meshgrid(g, g); d2 = (X[..., None] - x) ** 2 + (Y[..., None] - y) ** 2; wt = np.exp(-d2 / (2 * 75. ** 2)) + 1e-3 * np.exp(-d2 / (2 * 220. ** 2)); Z = (wt * r).sum(-1) / wt.sum(-1); near = np.sqrt(d2.min(-1)); Z = np.where((near < 190) & (np.hypot(X, Y) < RAD), Z, np.nan)
    lv = np.linspace(-.3, .9, 25); cf = ax.contourf(X, Y, Z, levels=lv, cmap=CM, norm=norm, alpha=.62, zorder=2, extend='both'); cf.set_clip_path(clip); cl = ax.contour(X, Y, Z, levels=[.3, .5, .7], colors=['#8C4A3A'], linewidths=[.4, .6, .8], zorder=2.4); cl.set_clip_path(clip)
    ax.scatter(x, y, s=6.5, c=r, cmap=CM, norm=norm, edgecolors='#4A3B33', linewidths=.25, zorder=3); i = int(np.argmax(r)); ax.add_patch(Circle((0, 0), RAD, fc='none', ec='#7D8790', lw=.9, zorder=6))
    for q in (400, 800): ax.add_patch(Circle((0, 0), q, fc='none', ec='#7D8790', lw=.45, ls=(0, (3, 2.5)), zorder=2.6))
    ax.scatter(0, 0, marker='o', s=30, fc='none', ec=INK, lw=1.1, zorder=7); ax.scatter(x[i], y[i], marker='*', s=34, c='white', edgecolors=INK, linewidths=.7, zorder=8)
    fig.text(.004 + c * .1965 + w / 2, 1.71 / FH, NAMES[k], fontsize=8.5, ha='right', va='center', fontweight='bold'); fig.text(.004 + c * .1965 + w / 2, 1.71 / FH, f'  {len(s)} stations', fontsize=7.4, ha='left', va='center', color=MUTE)
    if k == 'bos': [ax.text(q * .5, -q * .866, t, fontsize=7, color=INK, ha='center', va='center', zorder=9, path_effects=[pe.withStroke(linewidth=2, foreground='white')]) for q, t in ((400, '400 km'), (800, '800 km'))]
fig.text(.004, 1.71 / FH, '(a)', fontsize=8.5, fontweight='bold', va='center')
ca = fig.add_axes([.205, .18 / FH, .37, .07 / FH]); cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=CM), cax=ca, orientation='horizontal', ticks=[-.3, 0, .15, .3, .5, .7, .9]); cb.outline.set_linewidth(.5); ca.set_xticklabels(['\u22120.3', '0', '0.15', '0.3', '0.5', '0.7', '0.9']); ca.tick_params(length=2, pad=1.5); ca.text(-.03, .5, 'bikes\u2013station correlation', transform=ca.transAxes, ha='right', va='center', fontsize=7.6); fig.text(.62, .215 / FH, '\u2606 best station', fontsize=7.6, va='center')
ax = fig.add_axes([.846, .355 / FH, .143, 1.235 / FH]); cc = dict(chi=BRICK, mtl=MOSS, bos=OCHRE, lon=NAVY, dc=PLUM, nyc=TEAL); mk = dict(chi='o', mtl='s', bos='D', lon='^', dc='v', nyc='P'); b = np.array([0, 30, 70, 130, 200, 300, 450, 650, 900, 1300])
for k in cc:
    if k not in D: continue
    d = np.array([q[2] for q in D[k]['stations']]); r = np.array([q[3] for q in D[k]['stations']]); i = np.digitize(d, b) - 1; v = np.array([(d[i == q].mean(), np.median(r[i == q])) for q in range(len(b) - 1) if (i == q).sum() >= 3]); ax.scatter(d, r, s=1.6, c=cc[k], alpha=.16, linewidths=0, zorder=2); ax.plot(v[:, 0], v[:, 1], c=cc[k], marker=mk[k], ms=3.4, mec='white', mew=.4, lw=1.4, label=NAMES[k], zorder=4)
ax.set_xscale('symlog', linthresh=50, linscale=.5); ax.set_xticks([0, 50, 200, 1000], ['0', '50', '200', '1,000']); ax.minorticks_off(); ax.set_xlim(0, 1530); ax.set_ylim(-.52, .95); ax.set_yticks([0, .4, .8]); ax.set_xlabel('distance (km)'); ax.set_ylabel('correlation', labelpad=1.5); ax.legend(loc='lower left', bbox_to_anchor=(-.02, -.02), fontsize=7.1, labelspacing=.08, handlelength=1.2); fig.text(.795, 1.71 / FH, '(b)', fontsize=8.5, fontweight='bold', va='center'); fig.text(.824, 1.71 / FH, 'against distance', fontsize=8.5, va='center')
save(fig, O + '/fig6_map')
