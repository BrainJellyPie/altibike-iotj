"""All methods on all regions, and what every part of the method contributes.  usage: fig_compare.py ROOT OUTDIR"""
import sys, json
from figstyle import *
setup(); ROOT, O = sys.argv[1:3]; S = json.load(open(f'{ROOT}/out/summary.json')); DES, HELD = ['sf', 'eb', 'bos', 'dc', 'jc', 'nyc'], ['chi', 'msp', 'pdx', 'cmh', 'sj', 'lon', 'mtl', 'mex', 'bue']; ALL = DES + HELD; H = 2.68; fig = plt.figure(figsize=(W, H))
nice = {'Least absolute deviation': 'Least absolute dev.', 'Theil-Sen (subset medians)': 'Theil–Sen', 'Kernel least squares': 'Kernel regression'}
lum = lambda c: float(np.dot([.2126, .7152, .0722], [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in mc.to_rgb(c)]))
contrast = lambda a, b='white': (max(lum(a), lum(b)) + .05) / (min(lum(a), lum(b)) + .05)
# ---- (a) heat map of hourly correlations
T = S['wind_H']; T = dict(sorted(T.items(), key=lambda q: -q[1]['held'])); ms = [m for m in T if m != 'ALTIBIKE']; ms = ['ALTIBIKE'] + ms[:15]; order = sorted(DES, key=lambda k: -T['ALTIBIKE'][k]) + sorted(HELD, key=lambda k: -T['ALTIBIKE'][k]); M = np.array([[T[m][k] for k in order] for m in ms]); n, c = M.shape
ax = fig.add_axes([.152, .43 / H, .50, 2.005 / H]); gap = .35; xs = np.r_[np.arange(6), np.arange(6, 15) + gap]; cm = SEQ; nm = mc.PowerNorm(.9, 0, .92)
for i in range(n):
    best = M[i] >= M.max(0) - 5e-4
    for j in range(c):
        ax.add_patch(plt.Rectangle((xs[j], n - 1 - i), .95, .93, fc=cm(nm(max(M[i, j], 0))), ec='none', zorder=2)); fc_ = cm(nm(max(M[i, j], 0))); dark = contrast(fc_) > contrast(fc_, INK); ax.text(xs[j] + .475, n - 1 - i + .45, f'{max(M[i, j], 0):.2f}'[1:] if M[i, j] < 1 else '1', fontsize=7, color='white' if dark else INK, ha='center', va='center', zorder=3, fontweight='bold' if best[j] else 'normal')
ax.set_xlim(-.05, xs[-1] + 1.05); ax.set_ylim(0, n + .05); ax.set_yticks(np.arange(n)[::-1] + .46); ax.set_yticklabels([nice.get(m.replace(' (supervised)', ''), m.replace(' (supervised)', '')) + ('*' if 'superv' in m else '') for m in ms], fontsize=7.2); ax.get_yticklabels()[0].set_color(BRICK); ax.get_yticklabels()[0].set_fontweight('bold')
ax.set_xticks(xs + .475); ax.set_xticklabels([{'dc': 'Wash.'}.get(k, SHORT[k]) for k in order], rotation=42, ha='right', rotation_mode='anchor', fontsize=7.2); ax.tick_params(length=0, pad=1.5); [ax.spines[s].set_visible(False) for s in ax.spines]
for a, b, s in ((0, 6, 'development regions'), (6 + gap, 15 + gap, 'test regions')): ax.plot([a + .05, b - .1], [n + .28] * 2, c=SLATE, lw=.8, clip_on=False); ax.text((a + b) / 2, n + .42, s, fontsize=7.6, ha='center', va='bottom', color=SLATE)
fig.text(.004, 2.5236 / H, '(a)', fontsize=8.5, fontweight='bold', va='bottom'); fig.text(.031, 2.5236 / H, 'hourly wind r', fontsize=8.5, va='bottom')
# ---- (b) wind ablation, change against the full method
ab = S['wind_ablation']; lab = {'w/o hourly state': 'link of hours', 'online (forward only)': 'later hours', 'w/o trust network': 'trip weights', 'w/o tide removal': 'commuters', 'w/o pooled expected time': 'pooled time'}; r = np.random.default_rng(1)
ax = fig.add_axes([.772, 1.66 / H, .222, .815 / H]); ks = list(lab)
for i, a in enumerate(ks):
    y = len(ks) - 1 - i; d = np.array([ab[a][k] - ab['full'][k] for k in ALL]); m = d.mean(); ax.barh(y, m, height=.62, color='#D9C7A0' if i else '#C9A25C', zorder=2, lw=0); jit = y + np.linspace(-.24, .24, 15)[r.permutation(15)]; [ax.scatter(d[hd], jit[hd], s=6.5 if g else 6, linewidths=.25 if g else .65, zorder=3 + g, **region(g)[0]) for g in (0, 1) for hd in [np.array([(k in HELD) == g for k in ALL])]]
ax.axvline(0, c=INK, lw=.7, zorder=4); ax.set_yticks(range(len(ks))); ax.set_yticklabels([lab[a] for a in ks][::-1], fontsize=7.2); ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False); ax.set_ylim(-.6, 4.6); ax.set_xlim(-.39, .03); ax.set_xticks([-.3, -.2, -.1, 0], ['\u22120.3', '\u22120.2', '\u22120.1', '0']); ax.set_xlabel('change of r without the part'); title(ax, 'wind, part removed', 'b', x=-.43)
# ---- (c) terrain ablation, ratio of errors
ab = S['terrain_ablation']; lab = {'w/o time evidence': 'trip times', 'w/o robust noise': 'robust weights', 'w/o spatial prior': 'terrain prior', 'w/o demand evidence': 'demand'}; ax = fig.add_axes([.772, .36 / H, .222, .755 / H]); ks = list(lab)
for i, a in enumerate(ks):
    y = len(ks) - 1 - i; d = np.array([ab[a][k] / ab['full'][k] for k in ALL]); m = np.exp(np.log(d).mean()); ax.barh(y, m - 1, left=1, height=.62, color='#D9C7A0' if i else '#C9A25C', zorder=2, lw=0); jit = y + np.linspace(-.24, .24, 15)[r.permutation(15)]; [ax.scatter(d[hd], jit[hd], s=6.5 if g else 6, linewidths=.25 if g else .65, zorder=3 + g, **region(g)[0]) for g in (0, 1) for hd in [np.array([(k in HELD) == g for k in ALL])]]
ax.axvline(1, c=INK, lw=.7, zorder=4); ax.set_xscale('log'); ax.set_xlim(.68, 3.4); ax.set_xticks([.7, 1, 1.5, 2, 3], ['0.7', '1', '1.5', '2', '3']); ax.minorticks_off(); ax.set_yticks(range(len(ks))); ax.set_yticklabels([lab[a] for a in ks][::-1], fontsize=7.2); ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False); ax.set_xlabel('height error / full method'); title(ax, 'terrain, part removed', 'c', x=-.43)
fig.legend(*region_keys(3.2), loc='upper left', bbox_to_anchor=(.768, 2.02 / H), fontsize=7.1, handlelength=.6, labelspacing=.15)
save(fig, O + '/fig7_compare')
