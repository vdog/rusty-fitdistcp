"""R2 gev_p123 calibrating-prior predictions."""

import numpy as np

from . import _fitdistcp


def ppf(x, t1,t2,t3, t01=None, n01=None, t02=None, n02=None, t03=None, n03=None, p=np.arange(0.1, 1.0, 0.1), waicscores=False, logscores=False, ru=False, ru_nsamples=100000):
    return _fitdistcp.ppf_gev_p123_ref(np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(t1, dtype=float)),np.atleast_1d(np.asarray(t2, dtype=float)),np.atleast_1d(np.asarray(t3, dtype=float)), t01=t01, n01=n01, t02=t02, n02=n02, t03=t03, n03=n03, p=np.atleast_1d(np.asarray(p, dtype=float)), waicscores=waicscores, logscores=logscores, ru=ru, ru_nsamples=ru_nsamples)


def pdf(x, t1,t2,t3, t01=None, n01=None, t02=None, n02=None, t03=None, n03=None, y=None, ru=False, ru_nsamples=1000):
    y = None if y is None else np.atleast_1d(np.asarray(y, dtype=float))
    return _fitdistcp.pdf_gev_p123_ref(np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(t1, dtype=float)),np.atleast_1d(np.asarray(t2, dtype=float)),np.atleast_1d(np.asarray(t3, dtype=float)), t01=t01, n01=n01, t02=t02, n02=n02, t03=t03, n03=n03, y=y, ru=ru, ru_nsamples=ru_nsamples)


def cdf(x, t1,t2,t3, t01=None, n01=None, t02=None, n02=None, t03=None, n03=None, y=None, ru=False, ru_nsamples=1000):
    y = None if y is None else np.atleast_1d(np.asarray(y, dtype=float))
    return _fitdistcp.cdf_gev_p123_ref(np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(t1, dtype=float)),np.atleast_1d(np.asarray(t2, dtype=float)),np.atleast_1d(np.asarray(t3, dtype=float)), t01=t01, n01=n01, t02=t02, n02=n02, t03=t03, n03=n03, y=y, ru=ru, ru_nsamples=ru_nsamples)


def rvs(n, x, t1,t2,t3, t01=None, n01=None, t02=None, n02=None, t03=None, n03=None, ru=False, mlcp=True):
    return _fitdistcp.rvs_gev_p123_ref(int(n), np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(t1, dtype=float)),np.atleast_1d(np.asarray(t2, dtype=float)),np.atleast_1d(np.asarray(t3, dtype=float)), t01=t01, n01=n01, t02=t02, n02=n02, t03=t03, n03=n03, ru=ru, mlcp=mlcp)


def theta(n, x, t1,t2,t3):
    return _fitdistcp.theta_gev_p123_ref(int(n), np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(t1, dtype=float)),np.atleast_1d(np.asarray(t2, dtype=float)),np.atleast_1d(np.asarray(t3, dtype=float)))
