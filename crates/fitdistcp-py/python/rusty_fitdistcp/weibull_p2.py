"""R2 weibull_p2 calibrating-prior predictions."""

import numpy as np

from . import _fitdistcp


def ppf(x, t, t0=None, n0=None, p=np.arange(0.1, 1.0, 0.1), waicscores=False, logscores=False, ru=False, ru_nsamples=100000):
    return _fitdistcp.ppf_weibull_p2_ref(np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(t, dtype=float)), t0=t0, n0=n0, p=np.atleast_1d(np.asarray(p, dtype=float)), waicscores=waicscores, logscores=logscores, ru=ru, ru_nsamples=ru_nsamples)


def pdf(x, t, t0=None, n0=None, y=None, ru=False, ru_nsamples=1000):
    y = None if y is None else np.atleast_1d(np.asarray(y, dtype=float))
    return _fitdistcp.pdf_weibull_p2_ref(np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(t, dtype=float)), t0=t0, n0=n0, y=y, ru=ru, ru_nsamples=ru_nsamples)


def cdf(x, t, t0=None, n0=None, y=None, ru=False, ru_nsamples=1000):
    y = None if y is None else np.atleast_1d(np.asarray(y, dtype=float))
    return _fitdistcp.cdf_weibull_p2_ref(np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(t, dtype=float)), t0=t0, n0=n0, y=y, ru=ru, ru_nsamples=ru_nsamples)


def rvs(n, x, t, t0=None, n0=None, ru=False, mlcp=True):
    return _fitdistcp.rvs_weibull_p2_ref(int(n), np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(t, dtype=float)), t0=t0, n0=n0, ru=ru, mlcp=mlcp)


def theta(n, x, t):
    return _fitdistcp.theta_weibull_p2_ref(int(n), np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(t, dtype=float)))
