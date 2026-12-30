"""ALTIBIKE: terrain and hourly wind of a city from the start and end times of docked bike trips.

pass 1   two-way pair statistics -> force-balance terrain solver
wind     trip residuals to the expected time -> commuter tides removed -> label-free trust network <-> hourly tilt smoother
pass 2   hourly wind removed from every trip -> terrain solved again
Three numbers travel between cities: height per unit of slope cost, demand per metre (both fixed in terrain.PHYS), and one height scale / wind gain.

All constants were set on the six design regions (sf eb bos dc jc nyc).
"""
import numpy as np, terrain as T, wind as W


def with_time(z, dlog): return dict(z, dur=np.exp(np.log(z['dur'].astype(np.float64)) - dlog))


def tailwind(z, S):
    """log-time saved by the wind of its hour on every trip"""
    a, b = z['a'], z['b']; dx, dy = z['x'][b] - z['x'][a], z['y'][b] - z['y'][a]; L = np.hypot(dx, dy); h = z['t'] // 3600; ix = np.minimum(np.searchsorted(S['hour'], h), len(S['hour']) - 1); return np.where(S['hour'][ix] == h, (S['w'][ix, 0] * dx + S['w'][ix, 1] * dy) / L, 0.)


def run(z, seed=0, minc=3):
    """returns terrain of pass 1 and 2 (metres before the transferred scale), terrain s.d., wind state"""
    p1 = T.pairstats(z); h1 = T.physical(p1, minc=minc); S = W.altibike_wind(z, h1, seed=seed); p2 = T.pairstats(with_time(z, -tailwind(z, S))); h2, hyp, sd = T.physical(p2, minc=minc, full=True)
    return dict(h1=h1, h2=h2, sd=sd, hyp=hyp, S=S, p1=p1, p2=p2)


def scale(hs, ts):
    """one multiplier from regions with surveyed heights (each region counts once)"""
    ts = [t - t.mean() for t in ts]; return sum((h @ t) / (t @ t) for h, t in zip(hs, ts)) / sum((h @ h) / (t @ t) for h, t in zip(hs, ts))
