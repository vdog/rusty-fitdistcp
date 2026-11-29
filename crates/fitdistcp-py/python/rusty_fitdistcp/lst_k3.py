"""R2 lst_k3 calibrating-prior predictions."""

import numpy as np

from . import _fitdistcp


def ppf(x, p=np.arange(0.1, 1.0, 0.1), waicscores=False, logscores=False, ru=False, ru_nsamples=100000, kdf=5.0):
    return _fitdistcp.ppf_lst_k3_ref(np.atleast_1d(np.asarray(x, dtype=float)), np.atleast_1d(np.asarray(p, dtype=float)), waicscores=waicscores, logscores=logscores, ru=ru, ru_nsamples=ru_nsamples, kdf=kdf)


def pdf(x, y=None, ru=False, ru_nsamples=1000, kdf=5.0):
    y = None if y is None else np.atleast_1d(np.asarray(y, dtype=float))
    return _fitdistcp.pdf_lst_k3_ref(np.atleast_1d(np.asarray(x, dtype=float)), y, ru=ru, ru_nsamples=ru_nsamples, kdf=kdf)


def cdf(x, y=None, ru=False, ru_nsamples=1000, kdf=5.0):
    y = None if y is None else np.atleast_1d(np.asarray(y, dtype=float))
    return _fitdistcp.cdf_lst_k3_ref(np.atleast_1d(np.asarray(x, dtype=float)), y, ru=ru, ru_nsamples=ru_nsamples, kdf=kdf)


def rvs(n, x, ru=False, mlcp=True, kdf=5.0):
    return _fitdistcp.rvs_lst_k3_ref(int(n), np.atleast_1d(np.asarray(x, dtype=float)), ru=ru, mlcp=mlcp, kdf=kdf)


def theta(n, x, kdf=5.0):
    return _fitdistcp.theta_lst_k3_ref(int(n), np.atleast_1d(np.asarray(x, dtype=float)), kdf=kdf)
