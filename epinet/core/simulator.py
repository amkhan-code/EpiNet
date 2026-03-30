"""
core/simulator.py  —  Epidemic simulator for training and validation.
"""
from __future__ import annotations
import numpy as np
from epinet.core.serial_interval import make_serial_interval


class EpidemicSimulator:
    """
    Simulate two-variant epidemics under the renewal equation.

    Parameters
    ----------
    seed : int
    si_max_days : int
    """

    def __init__(self, seed: int = 42, si_max_days: int = 21):
        self.rng = np.random.default_rng(seed)
        self.si_max_days = si_max_days

    def simulate(
        self,
        T: int   = 60,
        L: int   = 4,
        epsilon: float = 1.5,
        rt_base: float = 1.2,
        si_mean: float = 5.5,
        si_sd:   float = 3.0,
        si_mean_new: float = None,
        si_sd_new:   float = None,
        seed_cases: int = 5,
        report_delay_mean: float = 3.0,
        report_prob: float = 0.8,
        seed: int = None,
    ) -> dict:
        """
        Returns dict with keys:
            reported_cases  : (T, L, 2)
            true_cases      : (T, L, 2)
            true_epsilon    : float
            true_epsilon_t  : (T,)
            true_rt         : (T, L)
            serial_interval : (S+1,)
        """
        rng = np.random.default_rng(
            seed if seed is not None else int(self.rng.integers(0, 2**31))
        )
        if si_mean_new is None: si_mean_new = si_mean
        if si_sd_new   is None: si_sd_new   = si_sd

        w_ref = make_serial_interval(si_mean,     si_sd,     self.si_max_days)
        w_new = make_serial_interval(si_mean_new, si_sd_new, self.si_max_days)

        log_rt = np.log(rt_base) + np.cumsum(
            rng.normal(0, 0.03, size=(T, L)), axis=0
        )
        rt_true  = np.exp(log_rt)
        eps_true = np.full(T, float(epsilon))

        I_true = np.zeros((T, L, 2), dtype=float)
        I_true[0, :, 0] = rng.poisson(50, size=L)
        I_true[0, :, 1] = rng.poisson(max(seed_cases, 1), size=L)

        S = self.si_max_days
        for t in range(1, T):
            for l in range(L):
                lam_ref = sum(I_true[t-s, l, 0]*w_ref[s]
                              for s in range(1, min(t+1, S+1)))
                lam_new = sum(I_true[t-s, l, 1]*w_new[s]
                              for s in range(1, min(t+1, S+1)))
                I_true[t, l, 0] = rng.poisson(min(max(rt_true[t,l]*lam_ref, 0), 1e6))
                I_true[t, l, 1] = rng.poisson(min(max(eps_true[t]*rt_true[t,l]*lam_new, 0), 1e6))

        I_obs = I_true.copy()
        if report_prob < 1.0:
            I_obs = np.where(rng.uniform(size=I_true.shape) < report_prob, I_true, 0.0)

        I_reported = np.zeros_like(I_obs)
        if report_delay_mean > 0:
            # Vectorised: treat each cell's count as Binomial spread across delay bins
            # Build delay PMF (truncated Poisson), then convolve
            max_delay = min(14, T - 1)
            delay_days = np.arange(max_delay + 1)
            from scipy.stats import poisson as _poisson
            delay_pmf = _poisson.pmf(delay_days, report_delay_mean)
            delay_pmf = delay_pmf / delay_pmf.sum()  # normalise truncation

            for v in range(2):
                for l in range(L):
                    series = I_obs[:, l, v]
                    for d_shift, prob in enumerate(delay_pmf):
                        if prob < 1e-6:
                            continue
                        # Fraction of cases delayed by d_shift days
                        counts = rng.binomial(
                            series.astype(int),
                            prob / max(delay_pmf[d_shift:].sum(), 1e-10)
                            if d_shift == 0 else prob
                        )
                        # Actually simpler: just directly shift the expected value
                        shifted = np.zeros(T)
                        shifted[d_shift:] = series[:T - d_shift] * prob
                        I_reported[:, l, v] += shifted
            # Round to integers
            I_reported = np.round(I_reported).astype(float)
        else:
            I_reported = I_obs.copy()

        return {
            'reported_cases':  I_reported.astype(float),
            'true_cases':      I_true,
            'true_epsilon':    float(epsilon),
            'true_epsilon_t':  eps_true,
            'true_rt':         rt_true,
            'serial_interval': w_ref,
        }

    def generate_training_batch(
        self, n: int,
        epsilon_range: tuple = (1.0, 3.5),
        T_range: tuple = (21, 90),
        L_range: tuple = (2, 12),
    ) -> dict:
        """Generate n simulations for NPE training. Returns dict with X list and y array."""
        X_list, y_list = [], []
        for _ in range(n):
            eps = float(self.rng.uniform(*epsilon_range))
            sim = self.simulate(
                T=int(self.rng.integers(*T_range)),
                L=int(self.rng.integers(*L_range)),
                epsilon=eps,
                rt_base=float(self.rng.uniform(0.8, 1.8)),
                si_mean=float(self.rng.uniform(4.0, 8.0)),
                si_sd=float(self.rng.uniform(1.5, 3.5)),
                report_delay_mean=float(self.rng.uniform(0, 5)),
                report_prob=float(self.rng.uniform(0.4, 1.0)),
                seed=int(self.rng.integers(0, 2**31)),
            )
            X_list.append(sim['reported_cases'])
            y_list.append(eps)
        return {'X': X_list, 'y': np.array(y_list, dtype=np.float32)}
