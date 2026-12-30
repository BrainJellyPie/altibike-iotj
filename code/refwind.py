"""Scoring of wind estimates against the reference stations (mean vector of the stations closest to the docks)."""
import numpy as np, warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)


def reference(C, k, nearest=False):
    w = np.load(f'{C}/wind_{k}.npz'); f = (lambda a: a[0].astype(float)) if nearest else (lambda a: np.nanmean(a.astype(float), 0)); return w['hour'], np.c_[f(w['u']), f(w['v'])]


def vcorr(a, b):
    """Real part of the complex correlation of two vector series after removing their means; 1 is a perfect match in size pattern and direction."""
    a, b = a - a.mean(0), b - b.mean(0); za, zb = a[:, 0] + 1j * a[:, 1], b[:, 0] + 1j * b[:, 1]; return float((za * zb.conj()).sum().real / np.sqrt((abs(za) ** 2).sum() * (abs(zb) ** 2).sum()))


def align(hour, W, hr, R, unit='H', lo=8, hi=20):
    """Daytime hours (or daily daytime means) where both series exist."""
    q = (hour % 24 >= lo) & (hour % 24 < hi) & np.isfinite(W).all(1); hour, W = hour[q], W[q]; ix = np.searchsorted(hr, hour); ok = (ix < len(hr)); ix = np.minimum(ix, len(hr) - 1); ok &= (hr[ix] == hour) & np.isfinite(R[ix]).all(1); hour, A, B = hour[ok], W[ok], R[ix[ok]]
    if unit == 'H': return hour, A, B
    d, i = np.unique(hour // 24, return_inverse=True); n = np.bincount(i); m = lambda X: np.stack([np.bincount(i, X[:, c]) / n for c in range(2)], 1); g = n >= 6; return d[g], m(A)[g], m(B)[g]


def score(hour, W, hr, R, unit='H', gain=None):
    t, A, B = align(hour, W, hr, R, unit); a, b = A - A.mean(0), B - B.mean(0); out = dict(n=len(t), r=vcorr(A, B), gain=float((a * b).sum() / (b * b).sum()), inv=float((a * b).sum() / (a * a).sum()))
    s = np.hypot(*B.T) > 4; ang = np.degrees(np.angle((a[:, 0] + 1j * a[:, 1]) * (b[:, 0] - 1j * b[:, 1]))); bb = np.hypot(*b.T); out['angle'] = float(np.median(np.abs(ang[bb > 3])))
    if gain is not None: out['rmse'] = float(np.sqrt(((a * gain - b) ** 2).sum(1).mean())); out['rmse0'] = float(np.sqrt((b ** 2).sum(1).mean()))
    return out
