"""Stand-alone method figure (no sub-figures, no results, no experimental settings).  usage: python fig_method.py OUTDIR"""
import sys, numpy as np
from figstyle import *
from matplotlib.patches import FancyArrowPatch, Circle, Polygon, Ellipse, Wedge, Rectangle, PathPatch
from matplotlib.path import Path
setup(); r = np.random.default_rng(4); FW, FH = 716, 270; u_ = W / FW                                                    # drawing units; one unit is the same length in both directions
fig = plt.figure(figsize=(W, FH * u_)); LAY = {}


def at(dy, z=1):
    """the same drawing sheet moved up or down by dy units; every part keeps its shape and its size"""
    global ax
    if (dy, z) not in LAY: a = LAY[dy, z] = fig.add_axes([0, 0, 1, 1], label=f'{dy}/{z}', zorder=z); a.set_xlim(0, FW); a.set_ylim(-dy, FH - dy); a.axis('off')
    ax = LAY[dy, z]


at(0, 0)
T8, T7 = 8.0, 7.2


def panel(x, y, w, h, c, n, t, dash=False):
    at(0, 0); rounded(ax, x, y, w, h, 'white', c, r=5, lw=.75, z=1); g = np.linspace(0, 1, 40)[:, None] ** 1.5; rgb = np.array(mc.to_rgb(PALE[c])); im = np.ones((40, 1, 4)); im[..., :3] = rgb; im[..., 3] = g[:, 0][:, None] * .95
    q = ax.imshow(im, extent=(x, x + w, y, y + h), origin='lower', aspect='auto', zorder=1.02, interpolation='bilinear'); from matplotlib.patches import FancyBboxPatch; q.set_clip_path(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=5', transform=ax.transData))
    ax.add_patch(Circle((x + 9.5, y + h - 9.5), 5.6 if n < 10 else 6.4, fc='white', ec=c, lw=1., zorder=3)); ax.text(x + 9.5, y + h - 9.9, str(n), fontsize=7.2 if n < 10 else 7, fontweight='bold', color=c, ha='center', va='center', zorder=4); ax.text(x + 18.5, y + h - 9.7, t, fontsize=T8, fontweight='bold', color=c, ha='left', va='center', zorder=4)


def txt(x, y, s, c=INK, size=T7, ha='center', va='center', w='normal', z=6, **k): return ax.text(x, y, s, fontsize=size, color=c, ha=ha, va=va, fontweight=w, zorder=z, **k)


def arrow(p, c, lw=1.3, dash=False, z=5, head=5.2, rad=4., end=True, halo=True):
    """orthogonal connector with rounded corners"""
    p = [np.array(q, float) for q in p]; v, cd = [p[0]], [Path.MOVETO]
    for a, b, d in zip(p[:-2], p[1:-1], p[2:]):
        u1 = (a - b) / np.linalg.norm(a - b); u2 = (d - b) / np.linalg.norm(d - b); k = min(rad, np.linalg.norm(a - b) / 2, np.linalg.norm(d - b) / 2); v += [b + u1 * k, b, b + u2 * k]; cd += [Path.LINETO, Path.CURVE3, Path.CURVE3]
    u = (p[-1] - p[-2]) / np.linalg.norm(p[-1] - p[-2]); tip = p[-1]; v.append(tip - u * head * .8 if end else tip); cd.append(Path.LINETO)
    if halo: ax.add_patch(PathPatch(Path(v, cd), fc='none', ec='white', lw=lw + 2.2, zorder=z - .1, capstyle='butt'))
    ax.add_patch(PathPatch(Path(v, cd), fc='none', ec=c, lw=lw, zorder=z, ls=(0, (3.2, 1.8)) if dash else '-', capstyle='butt'))
    if end: n = np.array([-u[1], u[0]]); ax.add_patch(Polygon([tip, tip - u * head + n * head * .48, tip - u * head * .72, tip - u * head - n * head * .48], fc=c, ec='none', zorder=z + .1))


def chip(x, y, w, s, c, h=11.5, size=T7, z=5, fc=None): rounded(ax, x, y, w, h, fc or PALE[c], 'none', r=3.2, lw=0, z=z); txt(x + w / 2, y + h / 2 - .3, s, c=c if fc is None else INK, size=size, z=z + 1)


TOP, HT, BOT, HB = 148, 118, 4, 114
# ============================================================ 1 dock log and the rider
panel(4, BOT, 114, TOP + HT - BOT, SLATE, 1, 'Dock log'); at(-14)
mx, my, mw, mh = 10, 207, 102, 53; gx, gy = np.meshgrid(np.linspace(0, 1, 120), np.linspace(0, 1, 70)); f = lambda x, y: .95 * np.exp(-((x - .74) ** 2 / .035 + (y - .66) ** 2 / .06)) + .6 * np.exp(-((x - .2) ** 2 / .03 + (y - .3) ** 2 / .09)) - .25 * np.exp(-((x - .47 - .12 * (y - .5)) ** 2 / .006)); z = f(gx, gy)
im = ax.imshow(RELIEF(np.clip((z + .3) / 1.5, 0, .82)), extent=(mx, mx + mw, my, my + mh), origin='lower', aspect='auto', zorder=2, alpha=.62, interpolation='bilinear'); ax.contour(mx + gx * mw, my + gy * mh, z, levels=np.arange(-.2, 1, .14), colors='#7A6B4F', linewidths=.35, zorder=2.1); ax.add_patch(Rectangle((mx, my), mw, mh, fc='none', ec='#9C8F78', lw=.6, zorder=2.2))
P = np.array([[.1, .74], [.17, .3], [.33, .55], [.36, .15], [.56, .32], [.6, .8], [.76, .6], [.9, .82], [.86, .22], [.45, .88]]); Q = P * [mw, mh] + [mx, my]
for i, j, c in ((0, 2, NAVY), (1, 2, NAVY), (2, 6, BRICK), (3, 4, NAVY), (4, 6, BRICK), (5, 6, NAVY), (6, 7, NAVY), (4, 8, NAVY), (2, 9, NAVY), (9, 5, NAVY), (1, 3, NAVY), (8, 6, BRICK), (7, 5, NAVY)): ax.add_patch(FancyArrowPatch(Q[i], Q[j], connectionstyle='arc3,rad=.22', arrowstyle='-|>,head_width=1.2,head_length=2.2', lw=.75, color=c, zorder=3, shrinkA=2.2, shrinkB=2.4, alpha=.9))
ax.scatter(*Q.T, s=13, c='white', edgecolors=INK, linewidths=.7, zorder=4)
for x, s in ((14, 'trip'), (49, 'start'), (84, 'end')): txt(x, 200.4, s, c=MUTE, ha='left')
for k, (a, b, c, d) in enumerate((('i', '08:03', 'j', '08:15'), ('j', '08:41', 'i', '08:49'), ('m', '09:10', 'i', '09:19'))):
    y = 184.6 - k * 11.; ax.plot([10, 112], [y + 10.6] * 2, c=HAIR, lw=.6, zorder=2); txt(12.5, y + 5.1, f'${a}$→${c}$', c=BRICK if k == 0 else TEAL if k == 1 else INK, ha='left'); txt(47, y + 5.1, b, ha='left'); txt(82, y + 5.1, d, ha='left')
# rider on a slope and rider in the wind
def bike(x, y, s, c, ang=0.):
    a = np.radians(ang); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); g = lambda p: (np.array(p) * s) @ R.T + [x, y]
    for w in ((0, 2.2), (9.4, 2.2)): ax.add_patch(Circle(g(w), 2.25 * s, fc='white', ec=c, lw=.95, zorder=6)); ax.add_patch(Circle(g(w), .35 * s, fc=c, ec='none', zorder=6))
    for q in ([(0, 2.2), (3., 6.4), (7.8, 6.6), (4.2, 2.4), (0, 2.2)], [(4.2, 2.4), (2.7, 7.3)], [(9.4, 2.2), (7.6, 7.9), (8.9, 8.5)]): ax.plot(*g(q).T, c=c, lw=.95, zorder=6, solid_joinstyle='round')
    for q in ([(2.7, 7.6), (5.6, 12.4), (8.2, 8.6)], [(3., 7.4), (5.5, 5.2), (4.4, 2.2)]): ax.plot(*g(q).T, c=c, lw=1.7, zorder=6.1, solid_joinstyle='round')
    ax.add_patch(Circle(g((6.8, 14.4)), 1.75 * s, fc=c, ec='none', zorder=6.2))
at(-13); txt(61, 150.5, 'one rider, two causes', w='bold', c=SLATE, size=7.4)
ax.add_patch(Polygon([[9, 106], [55, 106], [55, 121.5]], fc='#EBD9B4', ec='#A98C55', lw=.7, zorder=3)); bike(23, 112.8, 1.38, BRICK, 18.6); txt(48, 110.6, '$s$', c=BRICK, size=8)
ax.add_patch(Polygon([[67, 103.4], [113, 103.4], [113, 106], [67, 106]], fc='#EBD9B4', ec='#A98C55', lw=.7, zorder=3)); bike(71.5, 106.2, 1.38, NAVY)
for k, (yy, l) in enumerate(((131, 21), (125, 25), (119, 21), (113, 16))): t = np.linspace(0, 1, 40); xx = 114 - l * t; ax.plot(xx, yy + .9 * np.sin(t * 9), c=TEAL, lw=.95, zorder=5); ax.add_patch(Polygon([[xx[-1] - 2.8, yy + .9 * np.sin(9)], [xx[-1] + .8, yy + 1.6 + .9 * np.sin(9)], [xx[-1] + .8, yy - 1.6 + .9 * np.sin(9)]], fc=TEAL, ec='none', zorder=5))
at(-12.5); txt(31, 97, 'climb', c=BRICK); txt(89, 97, 'headwind', c=NAVY)
at(-11); rounded(ax, 14, 72.5, 94, 16.5, PALE[OCHRE], 'none', r=3.5, lw=0, z=3); txt(61, 80.3, r'$b\,s\;\;\equiv\;\;-\,\mathbf{e}_{ij}\!\cdot\mathbf{w}_t$', size=8.6, z=6)
at(-8.5); txt(61, 62.5, 'wind tilts the city', c=INK); at(-4.5)
def plate(cx, cy, s, tx, ty, c, z=4, dots=True, seed=1, al=1.):
    """a small tilted city plate"""
    u = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float); iso = lambda p: np.c_[cx + s * (p[:, 0] * .95 + p[:, 1] * .42), cy + s * (p[:, 1] * .34 - p[:, 0] * .10) + s * (tx * p[:, 0] + ty * p[:, 1])]
    fl = np.c_[cx + s * (u[:, 0] * .95 + u[:, 1] * .42), cy - s * .52 + s * (u[:, 1] * .34 - u[:, 0] * .10)]; ax.add_patch(Polygon(fl, fc='#3A4654', ec='none', alpha=.10, zorder=z - .2)); q = iso(u); ax.add_patch(Polygon(q, fc=PALE[c], ec=c, lw=.9, zorder=z, alpha=al))
    for a in np.linspace(-1, 1, 5)[1:-1]: ax.plot(*iso(np.array([[a, -1], [a, 1]])).T, c=c, lw=.3, alpha=.6, zorder=z + .1); ax.plot(*iso(np.array([[-1, a], [1, a]])).T, c=c, lw=.3, alpha=.6, zorder=z + .1)
    if dots: p = np.random.default_rng(seed).uniform(-.8, .8, (9, 2)); ax.scatter(*iso(p).T, s=3.2, c=c, zorder=z + .3, linewidths=0)
    return iso
plate(32, 29, 18, .0, .0, SLATE); plate(88, 30, 18, -.24, .10, OCHRE, seed=1); ax.add_patch(FancyArrowPatch((53, 29), (67, 29), arrowstyle='-|>,head_width=1.6,head_length=2.6', lw=1., color=OCHRE, zorder=6, shrinkA=0, shrinkB=0)); ax.add_patch(FancyArrowPatch((113, 53), (95, 41), arrowstyle='-|>,head_width=1.8,head_length=3', lw=1.2, color=TEAL, zorder=7, shrinkA=0, shrinkB=0))

# ============================================================ 2 two-way evidence
x0, w = 129, 124; panel(x0, TOP, w, HT, BRICK, 2, 'Two-way evidence'); at(-13.2); t = np.linspace(-1, 1, 160); g = lambda m, s, a: a * np.exp(-.5 * ((t - m) / s) ** 2) * (1 + .5 * np.tanh((t - m) * 4)); bx, by, bw = x0 + 8, 226, w - 16
for m, c, a in ((-.32, TEAL, 32), (.16, BRICK, 29)): y = g(m, .17, a) + .25 * g(m + .35, .22, a * .7); ax.fill_between(bx + (t + 1) / 2 * bw, by, by + y, color=c, alpha=.20, lw=0, zorder=3); ax.plot(bx + (t + 1) / 2 * bw, by + y, c=c, lw=1.3, ls='-' if c == BRICK else (0, (3.4, 1.2)), zorder=3.2)
ax.plot([bx, bx + bw], [by, by], c=MUTE, lw=.6, zorder=3); X1, X2 = bx + (-.29 + 1) / 2 * bw, bx + (.20 + 1) / 2 * bw
for X, c, l in ((X1, TEAL, 33), (X2, BRICK, 30)): ax.plot([X, X], [by, by + l], c=c, lw=.7, ls=(0, (2, 1.4)), zorder=3.1)
ax.annotate('', (X2, by - 5.4), (X1, by - 5.4), arrowprops=dict(arrowstyle='<|-|>,head_width=.13,head_length=.26', color=OCHRE, lw=1., shrinkA=0, shrinkB=0), zorder=6); txt(X1 - 20, 252, '$j\\!→\\!i$', c=TEAL); txt(X2 + 24, 252, '$i\\!→\\!j$', c=BRICK); txt(bx + bw, by - 6., r'$\log T$', c=MUTE, ha='right')
at(-13.9, 2); chip(x0 + 6, 200.6, w - 12, r'$\log T_{ij}/T_{ji}=2b\,(h_j-h_i)/L$', BRICK, h=13.8, size=7.2)
at(-11.2, 3); a, b = np.array([x0 + 17, 182.7]), np.array([x0 + w - 17, 190.2]); ax.add_patch(Polygon([[x0 + 8, 177.3], [x0 + w - 8, 177.3], [x0 + w - 8, 185.6], [x0 + 8, 178]], fc='#EBD9B4', ec='#A98C55', lw=.5, zorder=2.5));
for k in range(5): ax.add_patch(FancyArrowPatch(b + [-5, 1.5 + (k - 2) * 1.5], a + [5, 1.5 + (k - 2) * 1.5], connectionstyle=f'arc3,rad={.06 + .026 * k}', arrowstyle='-|>,head_width=1,head_length=1.8', lw=.8, color=TEAL, zorder=3.5, shrinkA=0, shrinkB=0))
ax.add_patch(FancyArrowPatch(a + [5, -1], b + [-5, -2.5], connectionstyle='arc3,rad=.05', arrowstyle='-|>,head_width=1,head_length=1.8', lw=.8, color=BRICK, zorder=3.6, shrinkA=0, shrinkB=0))
for q, s in ((a, '$i$'), (b, '$j$')): ax.add_patch(Circle(q, 5.4, fc='white', ec=INK, lw=.8, zorder=4)); txt(*(q - [0, .3]), s, size=7.6)
at(-11.2, 2); chip(x0 + 6, 162.6, w - 12, r'$\log n_{ji}/n_{ij}=g\,(h_j-h_i)$', TEAL, h=13.4, size=7.2)

# ============================================================ 3 evidence graph
x0, w = 264, 112; panel(x0, TOP, w, HT, OCHRE, 3, 'Evidence graph'); at(-13.5); N = np.array([[.08, .62], [.2, .2], [.3, .86], [.42, .48], [.52, .1], [.6, .78], [.72, .42], [.86, .86], [.93, .2], [.96, .58]]); q = N * [w - 24, 52] + [x0 + 12, 206]; hv = np.array([.1, .22, .32, .45, .16, .62, .74, .95, .5, .82])
E = [(0, 1), (0, 2), (0, 3), (1, 3), (1, 4), (2, 3), (2, 5), (3, 4), (3, 5), (3, 6), (4, 6), (4, 8), (5, 6), (5, 7), (6, 7), (6, 8), (6, 9), (7, 9), (8, 9)]
for k, (i, j) in enumerate(E): wv = .5 + 1.9 * r.random(); ax.plot(*q[[i, j]].T, c=OCHRE if k not in (6, 11) else HAIR, lw=wv if k not in (6, 11) else .7, zorder=3, alpha=.85)
for i, j in ((0, 5), (2, 7), (1, 8), (3, 9), (0, 4)): ax.add_patch(FancyArrowPatch(q[i], q[j], connectionstyle='arc3,rad=-.25', arrowstyle='-', lw=.75, ls=(0, (2, 1.5)), color=TEAL, zorder=2.8))
ax.scatter(*q.T, s=46, c=RELIEF(hv * .85), edgecolors='white', linewidths=1., zorder=4); ax.scatter(*q.T, s=52, facecolors='none', edgecolors=INK, linewidths=.55, zorder=4.1)
at(-12); tt = np.linspace(-3.6, 3.6, 120); bx, by = x0 + 9, 177
ax.fill_between(bx + (tt + 3.6) / 7.2 * 42, by, by + 20 * 5 / (4 + tt ** 2 * 2.2) / 1.25, color=OCHRE, alpha=.22, lw=0, zorder=3); ax.plot(bx + (tt + 3.6) / 7.2 * 42, by + 20 * 5 / (4 + tt ** 2 * 2.2) / 1.25, c=OCHRE, lw=1.1, zorder=3.1); ax.plot([bx, bx + 42], [by, by], c=MUTE, lw=.6, zorder=3); txt(bx + 21, 169.6, 'residual', c=MUTE); txt(x0 + 81, 193, 'robust', c=INK); txt(x0 + 81, 184, 'weights', c=INK)
txt(x0 + 82.5, 170.6, r'$\mathbf{L}=\sum\omega\,\mathbf{d}\,\mathbf{d}^{\top}$', size=7.6, c=OCHRE)

# ============================================================ 4 spatial prior chosen by evidence
x0, w = 387, 102; panel(x0, TOP, w, HT, MOSS, 4, 'Terrain prior'); at(-19.5); n = 15; s = np.sort(r.random(n)); K = (1 + np.abs(s[:, None] - s[None]) * 6) * np.exp(-np.abs(s[:, None] - s[None]) * 6); cm = ramp('m', ['#FBFAF3', '#D5E0C6', '#94B07F', '#5B7F4B', '#35562E'])
for i in range(n):
    for j in range(n): ax.add_patch(Rectangle((x0 + 7 + j * 2.62, 262 - i * 2.62), 2.62, 2.62, fc=cm(K[i, j]), ec='white', lw=.15, zorder=3))
ax.add_patch(Rectangle((x0 + 7, 225.3), 39.3, 39.3, fc='none', ec=MOSS, lw=.7, zorder=3.5)); txt(x0 + 73.6, 257, 'covariance', c=INK, size=7); txt(x0 + 74.5, 245.5, r'$\mathbf{K}=a^2 k_{\ell}$', size=8, c=MOSS); txt(x0 + 74.5, 233, 'of heights', c=INK, size=7)
at(-12); gx, gy = np.meshgrid(np.linspace(-2, 2, 60), np.linspace(-1.3, 1.3, 40)); zz = np.exp(-(gx - .5) ** 2 / 1.1 - (gy + .1 - .25 * gx) ** 2 / .5); Pj = surface(ax, gx, gy, zz, cm, -.1, 1.25, view=(-68, 36), zs=1.15, scale=(17, 17), off=(x0 + 51, 192.5), base=-.08, skirt='#EAF1E4', zorder=3); ax.scatter(*Pj(.5, .02, 1.04), marker='*', s=38, c=OCHRE, edgecolors=INK, linewidths=.5, zorder=8)
txt(x0 + 51, 168.6, r'evidence sets $a,\ell$', c=INK)

# ============================================================ 5 terrain solve
x0, w = 499, 213; panel(x0, TOP, w, HT, NAVY, 5, 'Solve for the terrain'); at(-20); rounded(ax, x0 + 7, 238.5, 113, 26, 'white', 'none', r=3.5, lw=0, z=3); txt(x0 + 63.5, 257, 'posterior mean', c=MUTE); txt(x0 + 63.5, 246, r'$\mathbf{h}=(\mathbf{K}^{-1}\!+\mathbf{L})^{-1}\,\mathbf{r}$', size=8.4, z=6)
at(-16); sp = np.zeros((13, 13), bool)
for i, j in E: sp[i, j] = sp[j, i] = True
for i in range(13): sp[i, i] = True; sp[i, (i * 5 + 2) % 13] = sp[(i * 5 + 2) % 13, i] = True
for i in range(13):
    for j in range(13): ax.add_patch(Rectangle((x0 + 9 + j * 2.55, 229 - i * 2.55), 2.3, 2.3, fc=(NAVY if i == j else '#7F9CC0') if sp[i, j] else '#EEF1F6', ec='none', zorder=3))
for k in range(13): ax.add_patch(Rectangle((x0 + 52, 229 - k * 2.55), 3.4, 2.3, fc=RELIEF(.8 * ((k * 7) % 13) / 13), ec='none', zorder=3)); ax.add_patch(Rectangle((x0 + 68, 229 - k * 2.55), 3.4, 2.3, fc=mpl.colormaps['Greys'](.15 + .5 * ((k * 5) % 13) / 13), ec='none', zorder=3))
txt(x0 + 47.4, 214.5, '×', size=8); txt(x0 + 61.8, 214.5, '=', size=8); th = np.linspace(-.6, 4.3, 60); ax.plot(x0 + 97 + 11 * np.cos(th), 218 + 9.5 * np.sin(th), c=NAVY, lw=1., zorder=4); e_ = np.array([x0 + 97 + 11 * np.cos(-.6), 218 + 9.5 * np.sin(-.6)]); ax.add_patch(Polygon([e_ + [-3.4, 1.6], e_ + [2.4, 1.8], e_ + [-1.6, -3.4]], fc=NAVY, ec='none', zorder=5)); txt(x0 + 97, 217.6, r'$\omega$', size=8, c=OCHRE); txt(x0 + 97, 200, 'reweight', c=INK)
at(-10.5); gx, gy = np.meshgrid(np.linspace(0, 1, 64), np.linspace(0, 1, 50)); zz = f(gx, gy); Pj = surface(ax, gx, gy, zz, RELIEF, -.35, 1.25, view=(-62, 36), zs=.40, scale=(62, 66), off=(x0 + 125, 216), base=-.55, zorder=3, light=.42); pp = P[[0, 1, 2, 3, 4, 5, 6, 7, 8]]
for a_, b_ in pp: u, v = Pj(a_, b_, f(a_, b_)); u2, v2 = Pj(a_, b_, f(a_, b_) + .30); ax.plot([u, u2], [v, v2], c=INK, lw=.55, zorder=7); ax.add_patch(Circle((u2, v2), 1.7, fc='white', ec=INK, lw=.6, zorder=7.1))
at(-12); txt(x0 + 9, 183.5, 'city relief', c=NAVY, w='bold', size=7.8, ha='left'); txt(x0 + 9, 173, 'with uncertainty', c=INK, ha='left')
for k in range(20): X, Yh, sd = x0 + 92 + k * 5.95, 171.8 + .56 * k + 1.7 * np.sin(k * 1.9), 2.6 + 1.7 * abs(np.sin(k * 1.3 + .4)); ax.plot([X, X], [Yh - sd, Yh + sd], c='#7F9CC0', lw=2.2, solid_capstyle='round', zorder=3); ax.add_patch(Circle((X, Yh), 1.7, fc=RELIEF(.04 + .042 * k), ec=INK, lw=.5, zorder=4))

# ============================================================ 6 expected time
x0, w = 129, 112; panel(x0, BOT, w, HB, TEAL, 6, 'Expected time'); at(-9.5); y1 = 84
def mini(x, y, ww, hh, lab): ax.add_patch(Rectangle((x, y), ww, hh, fc='white', ec=HAIR, lw=.6, zorder=2.5)); txt(x + ww / 2, y - 6., lab, c=MUTE, size=7)
mini(x0 + 7, y1, 29, 25, 'distance'); u = np.linspace(.03, 1, 40); ax.plot(x0 + 8.5 + u * 26, y1 + 3 + 19 * u ** .6, c=TEAL, lw=1.3, zorder=3); ax.scatter(x0 + 8.5 + r.random(16) * 26, y1 + 3 + 19 * np.sort(r.random(16)) ** .62, s=2.2, c=SLATE, alpha=.0, zorder=3)
mini(x0 + 42, y1, 29, 25, 'docks'); [ax.add_patch(Rectangle((x0 + 45 + k * 4, y1 + 12.5), 2.7, v, fc=TEAL if v > 0 else BRICK, ec='none', alpha=.8, zorder=3)) for k, v in enumerate((6, -4, 9, -7, 4, -2.5))]; ax.plot([x0 + 43, x0 + 70], [y1 + 12.5] * 2, c=MUTE, lw=.5, zorder=3.1)
mini(x0 + 77, y1, 29, 25, 'climb'); ax.plot([x0 + 80, x0 + 103], [y1 + 4, y1 + 21], c=NAVY, lw=1.4, zorder=3); ax.plot([x0 + 80, x0 + 103], [y1 + 12.5] * 2, c=HAIR, lw=.5, zorder=2.9); ax.plot([x0 + 91.5] * 2, [y1 + 2, y1 + 23], c=HAIR, lw=.5, zorder=2.9)
for X in (39, 74): ax.plot([x0 + X - 2.1, x0 + X + 2.1], [y1 + 12.5] * 2, c=TEAL, lw=1.1, zorder=4, solid_capstyle='butt'); ax.plot([x0 + X] * 2, [y1 + 10.4, y1 + 14.6], c=TEAL, lw=1.1, zorder=4, solid_capstyle='butt')
ax.plot([x0 + 21.5, x0 + 21.5, x0 + 91.5, x0 + 91.5], [71.5, 68, 68, 71.5], c=TEAL, lw=.8, zorder=3); arrow([(x0 + 56, 68), (x0 + 56, 58.5)], TEAL, lw=1., head=4, halo=False); rounded(ax, x0 + 7, 40.5, 98, 17.5, PALE[TEAL], 'none', r=3.2, lw=0, z=3); txt(x0 + 56, 48.6, r'pooled into $\mu_{ij}$', size=7.8)
at(-5); txt(x0 + 56, 29.5, 'trip residual', c=MUTE); txt(x0 + 56, 17.8, r'$r_k=\log T_k-\mu_{ij}$', size=8.2, c=INK)

# ============================================================ 7 commuter tides
x0, w = 252, 96; panel(x0, BOT, w, HB, PLUM, 7, 'Commuters'); at(-9.5); cp = ramp('p', ['#3D6A9B', '#C9D8E4', '#FAF6EE', '#E9CFC2', '#A63D3A'])
for i in range(6):
    for j in range(5): ax.add_patch(Rectangle((x0 + 20 + j * 13.8, 100.5 - i * 6.9), 13.2, 6.4, fc=cp(np.clip(.5 + .42 * np.sin(i * 1.7 + 1) * (1 if j in (1,) else -1 if j == 3 else .15 * (-1) ** (i + j)), 0, 1)), ec='white', lw=.3, zorder=3))
for j, s in enumerate(('', 'am', '', 'pm', '')): txt(x0 + 26.6 + j * 13.8, 60.4, s, c=MUTE, size=7)
txt(x0 + 12, 86.5, 'dock pairs', c=MUTE, size=7, rotation=90)
def rose(cx, cy, R, v, c, z=4):
    for k, a in enumerate(v): th0 = k * 30; ax.add_patch(Wedge((cx, cy), 4 + R * a, th0 + 2, th0 + 28, width=R * a + 1, fc=c, ec='white', lw=.3, zorder=z, alpha=.86))
    for q in (.5, 1.): ax.add_patch(Circle((cx, cy), 4 + R * q, fc='none', ec=HAIR, lw=.4, zorder=z - .5))
at(-6); an = np.radians(np.arange(12) * 30 + 15); rose(x0 + 25, 32, 14, np.clip(.45 + .32 * np.cos(an - 2.4) + .3 * np.cos(2 * an), .08, 1), PLUM); rose(x0 + 72, 32, 14, np.clip(.45 + .38 * np.cos(an - 2.4), .08, 1), TEAL); arrow([(x0 + 44.5, 32), (x0 + 53, 32)], PLUM, lw=1.1, head=4.2, halo=False)
# ============================================================ 8 trust network
x0, w = 360, 124; panel(x0, BOT, w, HB, BRICK, 8, 'Trip weights'); at(-6); L = [6, 7, 7, 1]; xs = [x0 + 56, x0 + 73, x0 + 90, x0 + 109]; pos = [[(X, 74 + (k - (m - 1) / 2) * (9.6 if m == 6 else 7.6)) for k in range(m)] for X, m in zip(xs, L)]
for a, b in zip(pos[:-1], pos[1:]):
    for p in a:
        for q in b: ax.plot(*zip(p, q), c=BRICK if r.random() < .3 else '#D9B6AE', lw=.32, alpha=.8, zorder=2.6)
for l, ps in enumerate(pos):
    for p in ps: ax.add_patch(Circle(p, 2.7 if l < 3 else 6.4, fc='white' if l < 3 else PALE[BRICK], ec=BRICK, lw=.8, zorder=3.2))
for k, s in enumerate(('hour', 'weekend', 'rider', 'trips', 'distance', 'spread')): yy = pos[0][k][1]; ax.add_patch(Rectangle((x0 + 5, yy - 4.3), 45, 8.6, fc=PALE[BRICK] if k % 2 else '#FBEFEB', ec='none', zorder=3)); ax.plot([x0 + 50, yy and x0 + 53.3], [yy, yy], c=BRICK, lw=.7, zorder=3); txt(x0 + 27.5, yy - .3, s, c=INK, size=7)
txt(pos[3][0][0] - .5, pos[3][0][1] + .7, r'$\sigma_k$', size=7.4, c=BRICK, z=7)
at(-1); tt = np.linspace(-4, 4, 160); bx, by, bw = x0 + 8, 17.5, 46
for s, c in ((.55, TEAL), (1.25, BRICK)): y = 19 / s * .55 * (1 + (tt / s) ** 2 / 4) ** -2.5; ax.fill_between(bx + (tt + 4) / 8 * bw, by, by + y, color=c, alpha=.16, lw=0, zorder=3); ax.plot(bx + (tt + 4) / 8 * bw, by + y, c=c, lw=1.1, ls='-' if c == BRICK else (0, (3, 1.1)), zorder=3.1)
ax.plot([bx, bx + bw], [by, by], c=MUTE, lw=.6, zorder=3); txt(x0 + 90, 34.5, 'fit to trip', c=INK); txt(x0 + 90, 25.5, 'likelihood,', c=INK); txt(x0 + 90, 16.5, 'no labels', c=INK); txt(bx + bw / 2, 11, 'trip noise', c=MUTE, size=7)

# ============================================================ 9 hourly tilt
x0, w = 496, 122; panel(x0, BOT, w, HB, NAVY, 9, 'Hourly tilt'); at(-9.5); cs = [(x0 + 23, 84), (x0 + 61, 84), (x0 + 99, 84)]; tl = [(-.10, .16), (.20, -.02), (.12, -.20)]
for (cx, cy), (tx, ty), s, sd in zip(cs, tl, (r'$t\!-\!1$', r'$t$', r'$t\!+\!1$'), (1, 1, 1)): plate(cx, cy, 13.2, tx, ty, NAVY, seed=sd); ax_ = np.array([-tx, -ty]) / np.hypot(tx, ty); ax.add_patch(FancyArrowPatch((cx - ax_[0] * 9, cy + 6.5 - ax_[1] * 5), (cx + ax_[0] * 9, cy + 6.5 + ax_[1] * 5), arrowstyle='-|>,head_width=1.8,head_length=3', lw=1.4, color=OCHRE, zorder=7, shrinkA=0, shrinkB=0)); txt(cx, 104.5, s, size=7.4, c=NAVY)
yy = 58
for k, (cx, _) in enumerate(cs): ax.add_patch(Circle((cx, yy), 6.6, fc='white', ec=NAVY, lw=.9, zorder=4)); txt(cx, yy - .4, r'$\mathbf{w}$', size=7.6, c=NAVY); arrow([(cx, 71.5), (cx, yy + 6.8)], SLATE, lw=.8, head=3.4, halo=False)
for a, b in ((0, 1), (1, 2)): X1, X2 = cs[a][0] + 6.4, cs[b][0] - 6.4; ax.add_patch(FancyArrowPatch((X1, yy + 2.3), (X2, yy + 2.3), arrowstyle='-|>,head_width=1.4,head_length=2.6', lw=1., color=NAVY, zorder=5, shrinkA=0, shrinkB=0)); ax.add_patch(FancyArrowPatch((X2, yy - 2.3), (X1, yy - 2.3), arrowstyle='-|>,head_width=1.4,head_length=2.6', lw=1., color=TEAL, zorder=5, shrinkA=0, shrinkB=0))
txt(x0 + 34, 46.4, 'forward', c=NAVY, size=7); txt(x0 + 88, 46.4, 'backward', c=TEAL, size=7); at(-3); rounded(ax, x0 + 5, 9.5, 112, 24.6, PALE[NAVY], 'none', r=3.5, lw=0, z=3); txt(x0 + 61, 27.8, 'trips of one hour', c=MUTE, size=7); txt(x0 + 61, 17, r'$(\mathbf{P}^{-1}\!+\mathbf{H}_t)\,\mathbf{w}_t=\mathbf{P}^{-1}\mathbf{m}_t+\mathbf{g}_t$', size=7)
# ============================================================ 10 city wind
x0, w = 630, 82; panel(x0, BOT, w, HB, TEAL, 10, 'City wind'); at(-8.5); n = 15; tt = np.linspace(0, 1, n); U = np.c_[np.cos(tt * 5.2 - 2.4) * (8 + 5 * np.sin(tt * 7)), np.sin(tt * 6.6 + .6) * (13 + 4 * np.sin(tt * 7))]
for k in range(n): X = x0 + 10 + k * 4.5; c = DIV(.5 + U[k, 0] / 30); ax.add_patch(FancyArrowPatch((X, 92), (X + U[k, 0] * .85, 92 + U[k, 1] * .85), arrowstyle='-|>,head_width=1.2,head_length=2.2', lw=1., color=TEAL if k % 1 == 0 else NAVY, zorder=5, shrinkA=0, shrinkB=0, alpha=.45 + .55 * k / n))
ax.plot([x0 + 7, x0 + w - 7], [92, 92], c=MUTE, lw=.5, zorder=4); txt(x0 + w - 6, 75, 'hours', c=MUTE, ha='right', size=7)
at(-2.5); cx, cy = x0 + 41, 36.5
for q in (9, 18, 27): ax.add_patch(Circle((cx, cy), q * 1., fc='none', ec=HAIR, lw=.5, zorder=3))
for k in range(4): a = k * np.pi / 4; ax.plot([cx - 27 * np.cos(a), cx + 27 * np.cos(a)], [cy - 27 * np.sin(a), cy + 27 * np.sin(a)], c=HAIR, lw=.4, zorder=3)
s = np.linspace(0, 1, 200); hx, hy = cx + (9 + 15.3 * s) * np.cos(s * 4.7 + .7), cy + (9 + 15.3 * s) * np.sin(s * 4.7 + .7); pts = np.stack([hx, hy], 1)[:, None]; ax.add_collection(LineCollection(np.concatenate([pts[:-1], pts[1:]], 1), colors=ramp('w', ['#BFDADB', TEAL, NAVY])(s[:-1]), linewidths=2., zorder=5, capstyle='round')); arrow([(cx, cy), (hx[-1], hy[-1])], BRICK, lw=1.5, head=5, z=6); txt(cx + 27.5, cy - 20.5, r'$\mathbf{w}_t$', c=BRICK, size=8.4, z=8)
for s, a in (('N', (cx, cy + 31.3)),): txt(*a, s, size=7, c=MUTE)

# ============================================================ connectors
at(0, 2); Y1, Y2, Y3 = 144.4, 136.6, 125.2
arrow([(118, 216), (129, 216)], SLATE); arrow([(118, 52), (129, 52)], SLATE); arrow([(253, 220), (264, 220)], BRICK); arrow([(253, 172), (264, 172)], TEAL, dash=False)
arrow([(320, TOP), (320, Y1), (494, Y1), (494, 184), (499, 184)], OCHRE, head=4.2); arrow([(489, 216), (499, 216)], MOSS); arrow([(376, 212), (387, 212)], OCHRE)
arrow([(590, TOP), (590, Y2), (184, Y2), (184, BOT + HB)], NAVY); txt(424, Y2 + .1, 'terrain enters the expected time', c=NAVY, size=7.2, z=9, bbox=dict(fc='white', ec='none', pad=.1))
arrow([(241, 40), (252, 40)], TEAL); arrow([(348, 52), (360, 52)], PLUM); arrow([(484, 75), (496, 75)], BRICK); arrow([(496, 46), (484, 46)], NAVY); arrow([(618, 52), (630, 52)], NAVY)
arrow([(640, BOT + HB), (640, Y3), (148, Y3), (148, TOP)], TEAL, dash=True); txt(424, Y3 + .1, 'wind is taken out of the trips, then solve again', c=TEAL, size=7.2, z=9, bbox=dict(fc='white', ec='none', pad=.1))
# constants carried from other cities
rounded(ax, 650, 122.8, 62, 20.4, PALE[OCHRE], 'none', r=4, lw=0, z=6); txt(681, 137.8, 'other cities', c='#94641A', w='bold', size=7.2, z=9); txt(681, 128.8, r'scales $\kappa,\,\gamma$', size=7.2, z=9); arrow([(681, 143.2), (681, TOP)], OCHRE, lw=1.1, head=4.2, halo=False); arrow([(681, 122.8), (681, BOT + HB)], OCHRE, lw=1.1, head=4.2, halo=False)
save(fig, sys.argv[1] + '/fig1_method')
