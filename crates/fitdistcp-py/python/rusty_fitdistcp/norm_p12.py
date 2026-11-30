"""R2 norm_p12 calibrating-prior predictions."""

import numpy as np

from . import _fitdistcp


def ppf(x, t1,t2, t01=None, n01=None, t02=None, n02=None, p=np.arange(0.1, 1.0, 0.1), waicscores=False, logscores=False, ru=False, ru_nsamples=100000):
    return _fitdistcp.ppf_norm_p12_ref(np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(t1, dtype=float)),np.atleast_1d(np.asarray(t2, dtype=float)), t01=t01, n01=n01, t02=t02, n02=n02, p=np.atleast_1d(np.asarray(p, dtype=float)), waicscores=waicscores, logscores=logscores, ru=ru, ru_nsamples=ru_nsamples)


def pdf(x, t1,t2, t01=None, n01=None, t02=None, n02=None, y=None, ru=False, ru_nsamples=1000):
    y = None if y is None else np.atleast_1d(np.asarray(y, dtype=float))
    return _fitdistcp.pdf_norm_p12_ref(np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(t1, dtype=float)),np.atleast_1d(np.asarray(t2, dtype=float)), t01=t01, n01=n01, t02=t02, n02=n02, y=y, ru=ru, ru_nsamples=ru_nsamples)


def cdf(x, t1,t2, t01=None, n01=None, t02=None, n02=None, y=None, ru=False, ru_nsamples=1000):
    y = None if y is None else np.atleast_1d(np.asarray(y, dtype=float))
    return _fitdistcp.cdf_norm_p12_ref(np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(t1, dtype=float)),np.atleast_1d(np.asarray(t2, dtype=float)), t01=t01, n01=n01, t02=t02, n02=n02, y=y, ru=ru, ru_nsamples=ru_nsamples)


def rvs(n, x, t1,t2, t01=None, n01=None, t02=None, n02=None, ru=False, mlcp=True):
    return _fitdistcp.rvs_norm_p12_ref(int(n), np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(t1, dtype=float)),np.atleast_1d(np.asarray(t2, dtype=float)), t01=t01, n01=n01, t02=t02, n02=n02, ru=ru, mlcp=mlcp)


def theta(n, x, t1,t2):
    return _fitdistcp.theta_norm_p12_ref(int(n), np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(t1, dtype=float)),np.atleast_1d(np.asarray(t2, dtype=float)))
