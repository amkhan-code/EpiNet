"""
core/serial_interval.py
Discrete serial interval utilities.
"""
import numpy as np
from scipy.stats import lognorm


def make_serial_interval(mean: float = 5.5, sd: float = 3.0, max_days: int = 21) -> np.ndarray:
    """
    Build a discretised log-normal serial interval PMF.
    Returns w: shape (max_days+1,), w[0]=0, sums to 1.
    """
    cv2 = (sd / max(mean, 0.1)) ** 2
    mu  = np.log(mean / np.sqrt(1 + cv2))
    sig = np.sqrt(np.log(1 + cv2))
    dist = lognorm(s=sig, scale=np.exp(mu))
    days = np.arange(max_days + 1)
    w = dist.cdf(days + 0.5) - dist.cdf(days - 0.5)
    w[0] = 0.0
    total = w.sum()
    if total > 0:
        w /= total
    return w.astype(np.float64)


discretise_si = make_serial_interval  # backward-compat alias


def compute_infectiousness(cases: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Lambda[t,l,v] = sum_{s=1}^{S} I[t-s,l,v] * w[s]
    cases: (T,L,V), w: (S+1,)  ->  lam: (T,L,V)
    """
    T, L, V = cases.shape
    S = len(w) - 1
    lam = np.zeros((T, L, V))
    for s in range(1, min(S + 1, T)):
        lam[s:, :, :] += cases[:T - s, :, :] * w[s]
    return lam


def compute_lambda_all(cases_lv: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Lambda for (T,L) cases, single variant. Returns (T,L)."""
    T, L = cases_lv.shape
    return compute_infectiousness(cases_lv[:, :, np.newaxis], w)[:, :, 0]
