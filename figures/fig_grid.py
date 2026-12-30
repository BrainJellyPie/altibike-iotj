import numpy as np
from terrain import kern
def grid(x, y, h, n=70, l=1.6, nug=.06, pad=.35, cut=.985):
    """smooth surface through dock heights (Matern interpolation) on the bounding box of the docks"""
    q = (np.abs(x - np.median(x)) < np.quantile(np.abs(x - np.median(x)), cut)) & (np.abs(y - np.median(y)) < np.quantile(np.abs(y - np.median(y)), cut)); x, y, h = x[q], y[q], h[q]; X, Y = np.meshgrid(np.linspace(x.min() - pad, x.max() + pad, n), np.linspace(y.min() - pad, y.max() + pad, n)); G = np.c_[np.ones(len(x)), x, y]; c, *_ = np.linalg.lstsq(G, h, rcond=None); r = h - G @ c
    K = kern(x, y, l) + nug * np.eye(len(x)); D = np.sqrt((X.ravel()[:, None] - x) ** 2 + (Y.ravel()[:, None] - y) ** 2) * np.sqrt(3) / l; Z = c[0] + c[1] * X.ravel() + c[2] * Y.ravel() + ((1 + D) * np.exp(-D)) @ np.linalg.solve(K, r); return X, Y, Z.reshape(n, n)
