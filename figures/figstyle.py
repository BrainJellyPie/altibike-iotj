"""Shared look of all figures: Inter (embedded), classic academic palette, exactly as wide as the IEEE text block (516 pt = 7.14 in), text 7 to 8.6 pt."""
import os, glob, numpy as np, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt, matplotlib.font_manager as fm, matplotlib.colors as mc, matplotlib.patheffects as pe
from matplotlib.collections import PolyCollection, LineCollection
HERE = os.path.dirname(os.path.abspath(__file__))
for f in glob.glob(HERE + '/fonts/*.ttf'): fm.fontManager.addfont(f)

NAVY, BRICK, OCHRE, MOSS, TEAL, PLUM, SLATE, SAND = '#1F3B63', '#A63D3A', '#C98A2B', '#5B7F4B', '#2F7F86', '#6E4B72', '#5C6B7A', '#E9DFC9'
INK, MUTE, HAIR = '#22282F', '#59636E', '#C9CED4'
PALE = {NAVY: '#E6ECF4', BRICK: '#F6E7E4', OCHRE: '#FAF0DC', MOSS: '#EAF1E4', TEAL: '#E2F0F0', PLUM: '#F0E8F1', SLATE: '#EEF1F4'}
W = 516 / 72.27


def ramp(name, cols): return mc.LinearSegmentedColormap.from_list(name, cols, 256)


# hypsometric tints of a printed atlas: river green, meadow, sand, ochre, brick brown, stone
RELIEF = ramp('relief', ['#2F6B5E', '#5E9470', '#A9BE86', '#E8DDAE', '#DDB46C', '#BF7F47', '#8F4A35', '#D9CDC6'])
DIV = ramp('div', ['#14305A', '#3D6A9B', '#9DB9D3', '#F4F0E6', '#E2AE93', '#B8574B', '#7A1F26'])
SEQ = ramp('seq', ['#F7F3E8', '#DCE3D6', '#9FC1C0', '#4F8E9C', '#24587C', '#152E52'])
HEAT = ramp('heat', ['#F8F4E9', '#F0DDB0', '#E0B061', '#C67A45', '#A2443B', '#6C1F2C'])
NAMES = dict(sf='San Francisco', eb='East Bay', bos='Boston', dc='Washington', jc='Jersey City', nyc='New York', chi='Chicago', msp='Minneapolis', pdx='Portland', cmh='Columbus', sj='San Jose', lon='London', mtl='Montreal', mex='Mexico City', bue='Buenos Aires')
SHORT = dict(NAMES, sf='San Fran.', dc='Washington', jc='Jersey C.', nyc='New York', msp='Minneap.', mex='Mexico C.', bue='B. Aires', cmh='Columbus')


def setup():
    mpl.rcParams.update({'font.family': 'InterTT', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'mathtext.fontset': 'custom', 'mathtext.rm': 'InterTT', 'mathtext.it': 'InterTT:italic', 'mathtext.bf': 'InterTT:bold', 'mathtext.sf': 'InterTT', 'mathtext.cal': 'InterTT:italic', 'mathtext.tt': 'InterTT', 'mathtext.fallback': 'stixsans',
                         'axes.linewidth': .7, 'axes.edgecolor': '#6B7580', 'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': '#4B5560', 'ytick.color': '#4B5560', 'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.size': 2.4, 'ytick.major.size': 2.4, 'xtick.major.pad': 2., 'ytick.major.pad': 2., 'axes.labelpad': 2., 'axes.titlepad': 3.5,
                         'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'legend.handlelength': 1.3, 'legend.handletextpad': .45, 'legend.columnspacing': 1., 'legend.borderaxespad': .2, 'legend.labelspacing': .3, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'axes.unicode_minus': True, 'savefig.dpi': 600, 'figure.dpi': 200, 'lines.solid_capstyle': 'round', 'axes.axisbelow': True})


def letter(fig, x, y, s): fig.text(x, y, s, fontsize=9, fontweight='bold', color=INK, ha='left', va='top')


def title(ax, s, letter=None, x=0., pad=3.5, color=INK, size=8.5):
    """panel letter and short title on one line above the axes, left aligned"""
    t = f'({letter})' if letter else ''; ax.annotate(t, (x, 1), (0, pad), xycoords='axes fraction', textcoords='offset points', fontsize=size, fontweight='bold', color=color, ha='left', va='bottom', annotation_clip=False)
    ax.annotate(s, (x, 1), (15.5 if letter else 0, pad), xycoords='axes fraction', textcoords='offset points', fontsize=size, color=color, ha='left', va='bottom', annotation_clip=False)


def shade(z, az=315, alt=42, ve=1.):
    gy, gx = np.gradient(z * ve); s = np.pi / 2 - np.arctan(np.hypot(gx, gy)); a = np.arctan2(-gx, gy); A, B = np.radians(360 - az + 90), np.radians(alt); return np.clip(np.sin(B) * np.sin(s) + np.cos(B) * np.cos(s) * np.cos(A - a), 0, 1)


def surface(ax, X, Y, Z, cmap, vmin, vmax, view=(-62, 34), zs=1., lw=.0, mask=None, base=None, edge=None, light=.55, zorder=2, scale=(1, 1), off=(0, 0), skirt='#EFE6D3', alpha=1., C=None):
    """Orthographic block diagram drawn as vector polygons: relief surface plus a pale cut-away skirt. Returns the projector."""
    a, e = np.radians(view[0]), np.radians(view[1]); ca, sa, se, ce = np.cos(a), np.sin(a), np.sin(e), np.cos(e)
    def P(x, y, z): u = -sa * x + ca * y; d = ca * x + sa * y; return off[0] + scale[0] * u, off[1] + scale[1] * (-d * se + z * zs * ce)
    n, m = Z.shape; U, V = P(X, Y, Z); D = ca * X + sa * Y; q = np.stack([np.stack([U[:-1, :-1], V[:-1, :-1]], -1), np.stack([U[1:, :-1], V[1:, :-1]], -1), np.stack([U[1:, 1:], V[1:, 1:]], -1), np.stack([U[:-1, 1:], V[:-1, 1:]], -1)], 2).reshape(-1, 4, 2)
    zc = (Z[:-1, :-1] + Z[1:, 1:] + Z[1:, :-1] + Z[:-1, 1:]) / 4; cc = zc if C is None else (C[:-1, :-1] + C[1:, 1:] + C[1:, :-1] + C[:-1, 1:]) / 4; dep = (D[:-1, :-1] + D[1:, 1:]).ravel(); ok = np.isfinite(zc).ravel() if mask is None else (np.isfinite(zc) & mask[:-1, :-1] & mask[1:, 1:] & mask[1:, :-1] & mask[:-1, 1:]).ravel(); rgb = mpl.colormaps[cmap](np.clip((cc - vmin) / (vmax - vmin), 0, 1)) if isinstance(cmap, str) else cmap(np.clip((cc - vmin) / (vmax - vmin), 0, 1))
    gy, gx = np.gradient(Z, Y[:, 0] if Y.ndim == 2 else Y, X[0] if X.ndim == 2 else X); gx, gy = gx * zs, gy * zs; nrm = np.sqrt(1 + gx ** 2 + gy ** 2); l = np.array([-.55, .45, .70]); sh = ((-gx * l[0] - gy * l[1] + l[2]) / nrm)[:-1, :-1] / np.linalg.norm(l); sh = np.nan_to_num(sh, nan=.7); f = np.clip(1 - light + light * sh / .72, .35, 1.25)[..., None]; rgb = rgb.copy(); rgb[..., :3] = np.where(f <= 1, rgb[..., :3] * f, 1 - (1 - rgb[..., :3]) * (2 - f)); rgb[..., 3] = alpha
    if base is not None:                                                         # front and side walls
        for xs, ys, zz in ((X[0], Y[0], Z[0]), (X[-1], Y[-1], Z[-1]), (X[:, 0], Y[:, 0], Z[:, 0]), (X[:, -1], Y[:, -1], Z[:, -1])):
            if not np.isfinite(zz).all(): continue
            u1, v1 = P(xs, ys, zz); u2, v2 = P(xs, ys, np.full_like(zz, base)); ax.fill(np.r_[u1, u2[::-1]], np.r_[v1, v2[::-1]], fc=skirt, ec='#9C8F78', lw=.35, zorder=zorder - .5 + (.6 if (ca * xs.mean() + sa * ys.mean()) > D.mean() else 0))
    o = np.argsort(dep)[ok[np.argsort(dep)]]; ax.add_collection(PolyCollection(q[o], facecolors=rgb.reshape(-1, 4)[o], edgecolors=rgb.reshape(-1, 4)[o] if edge is None else edge, linewidths=lw if lw else .25, zorder=zorder)); return P


def rounded(ax, x, y, w, h, fc, ec, r=4., lw=.9, z=1, shadow=False, alpha=1., ls='-'):
    from matplotlib.patches import FancyBboxPatch
    if shadow: ax.add_patch(FancyBboxPatch((x + .9, y - 1.1), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc='#3A4654', ec='none', alpha=.10, zorder=z - .02))
    p = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, zorder=z, alpha=alpha, ls=ls); ax.add_patch(p); return p


def region(held):
    """design regions: open blue marks and broken lines; held-out regions: filled red marks and solid lines"""
    return (dict(facecolors=BRICK, edgecolors='white'), dict(c=BRICK, ls='-')) if held else (dict(facecolors='white', edgecolors=NAVY), dict(c=NAVY, ls=(0, (3.2, 1.3))))


def region_keys(ms=3.6):
    from matplotlib.lines import Line2D
    return [Line2D([], [], marker='o', mfc='white', mec=NAVY, mew=.9, ls='', ms=ms), Line2D([], [], marker='o', mfc=BRICK, mec=BRICK, ls='', ms=ms)], ['development', 'test']


def save(fig, path):
    """the vector file at the final width; a preview picture only where FIG_PNG names a folder"""
    fig.savefig(path + '.pdf', bbox_inches=None); w, h = fig.get_size_inches(); assert w / h >= 21 / 9, (w, h)
    if os.environ.get('FIG_PNG'): fig.savefig(os.path.join(os.environ['FIG_PNG'], os.path.basename(path) + '.png'), bbox_inches=None, dpi=400)
    print(os.path.basename(path), f'{w * 25.4:.1f} x {h * 25.4:.1f} mm, ratio {w / h:.2f}'); plt.close(fig)
