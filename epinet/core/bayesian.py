"""
core/bayesian.py  —  Gibbs sampler for Rt and epsilon(t) inference.

fit() returns a dict:
    epsilon_mean, epsilon_std, epsilon_ci,
    epsilon_trajectory (T,), epsilon_trajectory_ci (T,2),
    rt_mean (T,L), rt_ci (T,L,2),
    converged (bool), r_hat (float), samples (dict)
"""
from __future__ import annotations
import numpy as np


class BayesianCore:
    def __init__(
        self,
        time_varying:    bool  = True,
        n_iter:          int   = 1500,
        n_burnin:        int   = 400,
        n_chains:        int   = 2,
        prior_rt_shape:  float = 1.0,
        prior_rt_scale:  float = 5.0,
        prior_eps_shape: float = 1.0,
        prior_eps_scale: float = 5.0,
        sigma_rw:        float = 0.05,
        r_hat_threshold: float = 1.1,
        seed:            int   = 42,
    ):
        self.time_varying    = time_varying
        self.n_iter          = n_iter
        self.n_burnin        = n_burnin
        self.n_chains        = n_chains
        self.a = prior_rt_shape
        self.b = prior_rt_scale
        self.c = prior_eps_shape
        self.d = prior_eps_scale
        self.sigma_rw        = sigma_rw
        self.r_hat_threshold = r_hat_threshold
        self.rng = np.random.default_rng(seed)

    def fit(self, cases, lam, mobility=None, verbose=False) -> dict:
        cases = np.asarray(cases, dtype=float)
        lam   = np.asarray(lam,   dtype=float)
        T, L, V = cases.shape
        if mobility is not None:
            lam = self._apply_coupling(lam, np.asarray(mobility))

        all_eps, all_rt = [], []
        for ch in range(self.n_chains):
            seed_c = int(self.rng.integers(0, 2**31))
            eps_s, rt_s = self._run_chain(cases, lam, T, L, ch, seed_c, verbose)
            all_eps.append(eps_s)
            all_rt.append(rt_s)

        eps_pool = np.concatenate(all_eps, axis=0)   # (chains*n_iter, T)
        rt_pool  = np.concatenate(all_rt,  axis=0)   # (chains*n_iter, T, L)

        r_hat     = self._gelman_rubin([s[:, -1] for s in all_eps])
        converged = r_hat < self.r_hat_threshold

        eps_traj   = eps_pool.mean(axis=0)
        eps_traj_ci = np.stack([
            np.percentile(eps_pool, 2.5,  axis=0),
            np.percentile(eps_pool, 97.5, axis=0),
        ], axis=1)

        eps_flat = eps_pool.ravel()
        return {
            'epsilon_mean':          float(eps_flat.mean()),
            'epsilon_std':           float(eps_flat.std()),
            'epsilon_ci':            (float(np.percentile(eps_flat, 2.5)),
                                      float(np.percentile(eps_flat, 97.5))),
            'epsilon_trajectory':    eps_traj,
            'epsilon_trajectory_ci': eps_traj_ci,
            'rt_mean':               rt_pool.mean(axis=0),
            'rt_ci':                 np.stack([
                np.percentile(rt_pool, 2.5,  axis=0),
                np.percentile(rt_pool, 97.5, axis=0),
            ], axis=-1),
            'converged': converged,
            'r_hat':     r_hat,
            'samples':   {'epsilon': eps_pool, 'rt': rt_pool},
        }

    # ---- chain --------------------------------------------------------

    def _run_chain(self, cases, lam, T, L, chain_idx, seed, verbose):
        rng = np.random.default_rng(seed)
        rt      = self._init_rt(cases, lam)
        eps_vec = np.full(T, self._init_eps(cases, lam))

        eps_store = np.zeros((self.n_iter, T))
        rt_store  = np.zeros((self.n_iter, T, L))
        total     = self.n_burnin + self.n_iter

        for it in range(total):
            rt = self._sample_rt(cases, lam, eps_vec, rng)
            if self.time_varying:
                eps_vec = self._sample_eps_tv(cases, lam, rt, rng)
            else:
                eps_vec = np.full(T, self._sample_eps_scalar(cases, lam, rt, rng))

            if it >= self.n_burnin:
                i = it - self.n_burnin
                eps_store[i] = eps_vec
                rt_store[i]  = rt

            if verbose and (it + 1) % 500 == 0:
                print(f"    chain {chain_idx} iter {it+1}/{total} eps={eps_vec[-1]:.3f}")

        return eps_store, rt_store

    # ---- Gibbs steps --------------------------------------------------

    def _sample_rt(self, cases, lam, eps_vec, rng):
        w_lam      = lam[:, :, 0] + eps_vec[:, None] * lam[:, :, 1]
        post_shape = self.a + cases.sum(axis=2)
        post_rate  = np.maximum((1.0 / self.b) + w_lam, 1e-12)
        return np.clip(rng.gamma(post_shape, 1.0 / post_rate), 1e-4, 20.0)

    def _sample_eps_scalar(self, cases, lam, rt, rng):
        post_shape = self.c + cases[:, :, 1].sum()
        post_rate  = max((1.0 / self.d) + (rt * lam[:, :, 1]).sum(), 1e-12)
        return float(rng.gamma(max(post_shape, 0.01), 1.0 / post_rate))

    def _sample_eps_tv(self, cases, lam, rt, rng):
        eps0    = self._sample_eps_scalar(cases, lam, rt, rng)
        log_eps = np.full(len(rt), np.log(max(eps0, 1e-4)))
        T = len(log_eps)
        for t in range(1, T):
            log_prop = rng.normal(log_eps[t - 1], self.sigma_rw)
            eps_p, eps_c = np.exp(log_prop), np.exp(log_eps[t])
            lam_1t = lam[t, :, 1]; rt_t = rt[t, :]; I_1t = cases[t, :, 1]
            mu_p = np.maximum(eps_p * rt_t * lam_1t, 1e-10)
            mu_c = np.maximum(eps_c * rt_t * lam_1t, 1e-10)
            ll   = (I_1t * (np.log(mu_p) - np.log(mu_c)) - (mu_p - mu_c)).sum()
            log_eps[t] = log_prop if np.log(rng.uniform() + 1e-300) < ll else log_eps[t-1]
        return np.exp(log_eps)

    # ---- helpers ------------------------------------------------------

    def _apply_coupling(self, lam, M):
        lam_c = lam.copy()
        L = lam.shape[1]
        for l in range(L):
            for l2 in range(L):
                if l != l2 and M[l, l2] > 0:
                    lam_c[:, l, :] += M[l, l2] * lam[:, l2, :]
        return lam_c

    def _init_rt(self, cases, lam):
        tot_lam = lam.sum(axis=2)
        tot_I   = cases.sum(axis=2)
        safe    = np.maximum(tot_lam, 1e-8)
        return np.clip(
            np.where(tot_lam > 1e-8, tot_I / safe, self.a * self.b),
            0.1, 10.0
        )

    def _init_eps(self, cases, lam):
        safe0  = np.maximum(lam[:,:,0], 1e-8)
        safe1  = np.maximum(lam[:,:,1], 1e-8)
        rt_ref = np.where(lam[:,:,0]>1e-8, cases[:,:,0]/safe0, 1.0)
        rt_new = np.where(lam[:,:,1]>1e-8, cases[:,:,1]/safe1, 1.0)
        safe_r = np.maximum(rt_ref, 1e-3)
        ratio  = np.where(rt_ref>1e-3, rt_new/safe_r, 1.0).ravel()
        valid  = ratio[(ratio > 0.2) & (ratio < 10.0)]
        return float(np.median(valid)) if len(valid) > 0 else 1.5

    @staticmethod
    def _gelman_rubin(chains):
        if len(chains) < 2: return 1.0
        n = min(len(c) for c in chains)
        chains = [np.asarray(c[:n]) for c in chains]
        cm = np.array([c.mean() for c in chains])
        gm = cm.mean()
        B  = n / (len(chains)-1) * np.sum((cm-gm)**2)
        W  = np.mean([c.var(ddof=1) for c in chains])
        return float(np.sqrt(((1-1/n)*W + B/n) / max(W, 1e-12)))
