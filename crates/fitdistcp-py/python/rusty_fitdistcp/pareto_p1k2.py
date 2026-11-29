"""R2 pareto_p1k2 calibrating-prior predictions."""

import numpy as np

from . import _fitdistcp


def ppf(x, t, t0=None, n0=None, p=np.arange(0.1, 1.0, 0.1), waicscores=False, logscores=False, ru=False, ru_nsamples=100000, kscale=1.0):
    return _fitdistcp.ppf_pareto_p1k2_ref(np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(t, dtype=float)), t0=t0, n0=n0, p=np.atleast_1d(np.asarray(p, dtype=float)), waicscores=waicscores, logscores=logscores, ru=ru, ru_nsamples=ru_nsamples, kscale=kscale)


def pdf(x, t, t0=None, n0=None, y=None, ru=False, ru_nsamples=1000, kscale=1.0):
    y = None if y is None else np.atleast_1d(np.asarray(y, dtype=float))
    return _fitdistcp.pdf_pareto_p1k2_ref(np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(t, dtype=float)), t0=t0, n0=n0, y=y, ru=ru, ru_nsamples=ru_nsamples, kscale=kscale)


def cdf(x, t, t0=None, n0=None, y=None, ru=False, ru_nsamples=1000, kscale=1.0):
    y = None if y is None else np.atleast_1d(np.asarray(y, dtype=float))
    return _fitdistcp.cdf_pareto_p1k2_ref(np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(t, dtype=float)), t0=t0, n0=n0, y=y, ru=ru, ru_nsamples=ru_nsamples, kscale=kscale)


def rvs(n, x, t, t0=None, n0=None, ru=False, mlcp=True, kscale=1.0):
    return _fitdistcp.rvs_pareto_p1k2_ref(int(n), np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(t, dtype=float)), t0=t0, n0=n0, ru=ru, mlcp=mlcp, kscale=kscale)


def theta(n, x, t, kscale=1.0):
    return _fitdistcp.theta_pareto_p1k2_ref(int(n), np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(t, dtype=float)), kscale=kscale)
