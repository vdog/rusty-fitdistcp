"""R2 gev_p1n calibrating-prior predictions."""

import numpy as np

from . import _fitdistcp


def _tmat(t):
    a = np.asarray(t, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    return np.ascontiguousarray(a)


def ppf(x, t, t0=None, n0=None, p=np.arange(0.1, 1.0, 0.1), waicscores=False, logscores=False, ru=False, ru_nsamples=100000):
    t0 = None if t0 is None else np.atleast_1d(np.asarray(t0, dtype=float))
    n0 = None if n0 is None else np.atleast_1d(np.asarray(n0, dtype=float))
    return _fitdistcp.ppf_gev_p1n_ref(np.atleast_1d(np.asarray(x, dtype=float)), _tmat(t), t0=t0, n0=n0, p=np.atleast_1d(np.asarray(p, dtype=float)), waicscores=waicscores, logscores=logscores, ru=ru, ru_nsamples=ru_nsamples)


def pdf(x, t, y=None, ru=False, ru_nsamples=1000):
    y = None if y is None else np.atleast_1d(np.asarray(y, dtype=float))
    return _fitdistcp.pdf_gev_p1n_ref(np.atleast_1d(np.asarray(x, dtype=float)), _tmat(t), y=y, ru=ru, ru_nsamples=ru_nsamples)


def cdf(x, t, y=None, ru=False, ru_nsamples=1000):
    y = None if y is None else np.atleast_1d(np.asarray(y, dtype=float))
    return _fitdistcp.cdf_gev_p1n_ref(np.atleast_1d(np.asarray(x, dtype=float)), _tmat(t), y=y, ru=ru, ru_nsamples=ru_nsamples)


def rvs(n, x, t, ru=False, mlcp=True):
    return _fitdistcp.rvs_gev_p1n_ref(int(n), np.atleast_1d(np.asarray(x, dtype=float)), _tmat(t), ru=ru, mlcp=mlcp)


def theta(n, x, t):
    return _fitdistcp.theta_gev_p1n_ref(int(n), np.atleast_1d(np.asarray(x, dtype=float)), _tmat(t))
