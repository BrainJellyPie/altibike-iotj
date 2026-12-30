"""Hourly wind read from bike trips.  usage: fig_wind.py ROOT OUTDIR"""
import sys, json, datetime as dt
from figstyle import *
import refwind as R
from matplotlib.patches import FancyArrowPatch
setup(); ROOT, O = sys.argv[1:3]; DES, HELD = ['sf', 'eb', 'bos', 'dc', 'jc', 'nyc'], ['chi', 'msp', 'pdx', 'cmh', 'sj', 'lon', 'mtl', 'mex', 'bue']; ALL = DES + HELD; A = {k: np.load(f'{ROOT}/results_main/main_{k}.npz') for k in ALL}; S = json.load(open(f'{ROOT}/out/summary.json')); G = S['wind_gain']
FH = 2.63; fig = plt.figure(figsize=(W, FH)); day = lambda s: (dt.date.fromisoformat(s) - dt.date(1970, 1, 1)).days


def series(k, d0, n):
    a = A[k]; h, w = a['hour'], a['w'] * G[k]; q = (h % 24 >= 8) & (h % 24 < 20); hr, ref = a['refh'], a['ref']; t, X, Y = R.align(h, w, hr, ref, 'H'); mx, my = X.mean(0), Y.mean(0); s = (h >= d0 * 24) & (h < (d0 + n) * 24); r = (hr >= d0 * 24) & (hr < (d0 + n) * 24); return h[s] / 24 - d0, w[s] - mx, hr[r] / 24 - d0, ref[r] - my, np.sqrt(np.trace(a['P'][s], axis1=1, axis2=2) / 2) * G[k], R.vcorr(X[(t >= d0 * 24) & (t < (d0 + n) * 24)], Y[(t >= d0 * 24) & (t < (d0 + n) * 24)])


# ---- (a, b) two storms
for c, (k, d, n, lab, x0, wd) in enumerate((('lon', '2018-01-03', 7, 'London, January 2018', .060, .405), ('bos', '2018-02-28', 7, 'Boston, nor\u2019easter of March 2018', .575, .405))):
    h, w, hr, ref, sd, rr = series(k, day(d), n); lim = np.ceil(max(np.nanmax(np.abs(ref)), np.abs(w).max()) / 5) * 5 + 1.
    for j, (nm, col, pale) in enumerate((('to the east', BRICK, '#E9C9C2'), ('to the north', NAVY, '#C5D2E3'))):
        ax = fig.add_axes([x0, (2.035 - j * .432) / FH, wd, .405 / FH]); ax.fill_between(hr, 0, ref[:, j], color=pale, lw=0, zorder=2); ax.plot(hr, ref[:, j], c=pale, lw=.8, zorder=2.1); ax.axhline(0, c='#8A939C', lw=.6, zorder=3); br = np.where(np.diff(h) > .3)[0]; hh, ww, ss = [np.insert(v.astype(float), br + 1, np.nan) for v in (h, w[:, j], sd)]; ax.fill_between(hh, ww - 1.28 * ss, ww + 1.28 * ss, color=col, alpha=.18, lw=0, zorder=3.5); ax.plot(hh, ww, c=col, lw=1.5, zorder=4)
        ax.set_xlim(0, n); ax.set_ylim(-lim, lim); ax.set_yticks([-10, 0, 10]); ax.set_xticks(range(n + 1)); ax.set_xticklabels([]); ax.grid(axis='x', color='#E4E7EA', lw=.5); ax.spines['bottom'].set_visible(False); ax.tick_params(axis='x', length=0); ax.text(.995, .97, nm, transform=ax.transAxes, fontsize=7.2, color=col, ha='right', va='top', zorder=6)
        if j == 0: title(ax, lab, 'ab'[c], x=-.115); ax.annotate(f'r = {rr:.2f}', (1, 1), (0, 3.5), xycoords='axes fraction', textcoords='offset points', ha='right', va='bottom', fontsize=8, color=INK)
        else: ax.set_ylabel('anomaly (m/s)', y=1.03)
    ax = fig.add_axes([x0, 1.315 / FH, wd, .27 / FH]); ax.set_xlim(0, n); ax.set_ylim(-1.25, 1.25); ax.axis('off'); L = .30; sc = L / 14
    from matplotlib.transforms import blended_transform_factory
    fw, fh = wd * W, .27; ux = n / fw; uy = 2.5 / fh
    KEY = .0095                                                                   # inches per m/s
    for y, tt, V, col in ((.55, hr, ref, '#8C98A5'), (-.62, h, w, TEAL)):
        for b in np.arange(9 / 24, n, 6 / 24):
            i = np.argmin(np.abs(tt - b))
            if abs(tt[i] - b) > .03 or not np.isfinite(V[i]).all(): continue
            v = V[max(0, i - 1):i + 2].mean(0) * KEY; ax.annotate('', (b + v[0] * ux, y + v[1] * uy), (b, y), arrowprops=dict(arrowstyle='-|>,head_width=.085,head_length=.14', color=col, lw=.95, shrinkA=0, shrinkB=0), zorder=5, annotation_clip=False)
    if c == 0:                                                                    # one key for both arrow strips, drawn at their scale
        xk, yk = (x0 + wd) * W * 72 - 78, (2.035 + .405) * 72 + 8.; ax.annotate('', (xk + 10 * KEY * 72, yk), (xk, yk), xycoords='figure points', textcoords='figure points', annotation_clip=False, arrowprops=dict(arrowstyle='-|>,head_width=.085,head_length=.14', color=MUTE, lw=.95, shrinkA=0, shrinkB=0)); ax.annotate('10 m/s', (xk + 10 * KEY * 72 + 3, yk), xycoords='figure points', ha='left', va='center', fontsize=7.4, color=MUTE, annotation_clip=False)
    for y, s, col in ((.55, 'stations', '#6F7B87'), (-.62, 'bikes', TEAL)): ax.text(-.07, y, s, fontsize=7.2, color=col, ha='right', va='center', rotation=0)
    for q in range(n): ax.text(q + .5, -1.75, (dt.date.fromisoformat(d) + dt.timedelta(q)).strftime('%b %-d').replace('Jan 3', '3 Jan').replace('Feb 28', '28 Feb').replace('Mar 1', '1 Mar') if q == 0 or (dt.date.fromisoformat(d) + dt.timedelta(q)).day == 1 else str((dt.date.fromisoformat(d) + dt.timedelta(q)).day), fontsize=7.5, ha='center', va='center', color='#4B5560', clip_on=False)

# ---- (c) all daytime hours of the large held-out systems
big = ['lon', 'chi', 'mtl', 'bue']
for j, (nm, col, x0) in enumerate((('to the east', BRICK, .063), ('to the north', NAVY, .222))):
    ax = fig.add_axes([x0, .42 / FH, .142, .575 / FH]); P, Q = [], []
    for k in big: t, X, Y = R.align(A[k]['hour'], A[k]['w'] * G[k], A[k]['refh'], A[k]['ref'], 'H'); P.append(Y[:, j] - Y[:, j].mean()); Q.append(X[:, j] - X[:, j].mean())
    P, Q = np.concatenate(P), np.concatenate(Q); ax.hexbin(P, Q, gridsize=(38, 21), extent=(-15 - 60 / 34, 15 + 60 / 34, -15 - 30 / 19, 15 + 30 / 19), bins='log', mincnt=1, cmap=ramp('q' + str(j), ['#F4EFE3', mc.to_hex(.55 * np.array(mc.to_rgb(col)) + .45), col, '#1B1F2A']), linewidths=.1, edgecolors='none'); ax.plot([-16.55, 16.55], [-16.55, 16.55], c=INK, lw=.8, ls=(0, (4, 2))); ax.set_xlim(-16.55, 16.55); ax.set_ylim(-16.55, 16.55); ax.set_xticks([-10, 0, 10]); ax.set_yticks([-10, 0, 10]); ax.set_xlabel('stations (m/s)')
    ax.text(.04, .955, nm, transform=ax.transAxes, fontsize=7.2, color=col, va='top')
    if j == 0: ax.set_ylabel('bikes (m/s)', labelpad=1.5); title(ax, f'{len(P):,} hours, four test regions', 'c', x=-.33)
    else: ax.set_yticklabels([])

# ---- (d) direction error against wind speed
ax = fig.add_axes([.421, .42 / FH, .219, .575 / FH]); b = np.array([0, 1, 2, 3, 4, 5, 6.5, 8, 11]); keys = ['chi', 'bue', 'mtl', 'msp', 'lon']
for k, c, m, ls in zip(keys, (BRICK, OCHRE, MOSS, PLUM, NAVY), 'D^svo', ('-', (0, (4, 1.2)), (0, (1.2, .9)), (0, (4, 1, 1.2, 1)), '-')):
    t, X, Y = R.align(A[k]['hour'], A[k]['w'], A[k]['refh'], A[k]['ref'], 'H'); X, Y = X - X.mean(0), Y - Y.mean(0); sp = np.hypot(*Y.T); an = np.abs(np.degrees(np.angle((X[:, 0] + 1j * X[:, 1]) * (Y[:, 0] - 1j * Y[:, 1])))); i = np.digitize(sp, b) - 1; v = [(sp[i == q].mean(), np.median(an[i == q])) for q in range(len(b) - 1) if (i == q).sum() > 40]; ax.plot(*np.array(v).T, c=c, lw=1.2, ls=ls, marker=m, ms=3.2, mec='white', mew=.4, label=SHORT[k])
ax.axhline(90, c=INK, lw=.7, ls=(0, (3, 2))); ax.set_xlim(0, 10.6); ax.set_ylim(0, 97); ax.set_yticks([0, 45, 90]); ax.set_xticks([0, 2, 4, 6, 8, 10]); ax.set_xlabel('wind anomaly, stations (m/s)'); ax.set_ylabel('angle (°)', labelpad=1); hs, ls_ = ax.get_legend_handles_labels(); hs, ls_ = [hs[0], hs[1], mpl.lines.Line2D([], [], ls=''), hs[3], hs[4], hs[2]], [ls_[0], ls_[1], '', ls_[3], ls_[4], ls_[2]]; ax.legend(hs, ls_, loc='upper right', bbox_to_anchor=(1.02, .925), labelspacing=.06, handlelength=1.5, fontsize=7.1, ncols=2, columnspacing=.6, handletextpad=.35, borderaxespad=0, borderpad=.1); title(ax, 'angle between the winds', 'd', x=-.17)

# ---- (e) are the bikes as good as one more station?
ax = fig.add_axes([.722, .42 / FH, .274, .575 / FH]); T = S['regions']; off = dict(eb=(4, -1, 'left'), jc=(4, -1, 'left'), sf=(4, 0, 'left'), bue=(-4, 1, 'right'))
order = sorted([k for k in ALL if T[k]['station_r'] == T[k]['station_r']], key=lambda k: -T[k]['bike_station_r'])
for i, k in enumerate(order): mk, ln = region(k in HELD); ax.plot([i, i], [T[k]['bike_station_r'], T[k]['station_r']], c='#D5D9DE', lw=3.2, solid_capstyle='round', zorder=1); ax.scatter(i, T[k]['station_r'], s=17, marker='D', fc='white', ec=SLATE, lw=.9, zorder=3); ax.scatter(i, T[k]['bike_station_r'], s=19 if k in HELD else 16, zorder=4, linewidths=.3 if k in HELD else 1., **mk)
ax.set_xticks(range(len(order))); ax.set_xticklabels([{'dc': 'Wash.', 'nyc': 'New York'}.get(k, SHORT[k]) for k in order], rotation=48, ha='right', rotation_mode='anchor', fontsize=7); ax.tick_params(axis='x', length=0, pad=1); ax.set_ylim(0, 1.05); ax.set_yticks([0, .5, 1], ['0', '0.5', '1']); ax.set_ylabel('wind r', labelpad=1.5); ax.set_xlim(-.6, len(order) - .4)
from matplotlib.lines import Line2D
ax.legend([Line2D([], [], marker='D', mfc='white', mec=SLATE, ls='', ms=4), (Line2D([], [], marker='o', c=BRICK, ls='', ms=4.4), Line2D([], [], marker='o', mfc='white', mec=NAVY, mew=1., ls='', ms=4.2))], ['station–station', 'bikes–station'], handler_map={tuple: mpl.legend_handler.HandlerTupleBase() if False else __import__('matplotlib.legend_handler', fromlist=['x']).HandlerTuple(ndivide=None, pad=.3)}, loc='lower left', bbox_to_anchor=(-.02, -.05), fontsize=7.1, handlelength=1.4, labelspacing=.15); title(ax, 'agreement with stations', 'e', x=-.15)
save(fig, O + '/fig5_wind')
