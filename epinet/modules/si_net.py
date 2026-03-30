"""
modules/si_net.py
Module 2: SINet — joint serial interval estimation via EM + Dirichlet posterior.

The serial interval (time between infector and infectee symptom onset)
is a critical input that the original paper takes as fixed.
SINet learns it from contact-tracing pairs, producing a full
Dirichlet posterior that propagates SI uncertainty into the Bayesian core.

The EM loop:
    E-step: given SI posterior, run Bayesian Gibbs to get Rt, epsilon
    M-step: given Rt, epsilon, update SI posterior from contact data
            + marginal likelihood of case counts
"""
import numpy as np
from scipy.special import digamma, gammaln


class SINet:
    """
    Bayesian serial interval estimator using Dirichlet-Multinomial model.

    Parameters
    ----------
    max_si : int — maximum serial interval in days to model
    prior_mean : float — prior mean SI in days
    prior_sd : float — prior SD; wider = more uncertainty
    em_iterations : int — outer EM iterations with Bayesian core
    """

    def __init__(
        self,
        max_si: int = 21,
        prior_mean: float = 5.5,
        prior_sd: float = 3.0,
        em_iterations: int = 5,
        seed: int = 42,
    ):
        self.max_si = max_si
        self.prior_mean = prior_mean
        self.prior_sd   = prior_sd
        self.em_iterations = em_iterations
        self.rng = np.random.default_rng(seed)

        # Initialise Dirichlet concentration parameters
        self.alpha = self._init_dirichlet_prior()
        self._posterior_alpha = self.alpha.copy()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, contact_pairs: np.ndarray = None, case_data: np.ndarray = None):
        """
        Estimate serial interval posterior.

        Parameters
        ----------
        contact_pairs : shape (N, 3) — [infector_onset_day, infectee_onset_day, variant]
                        May be None if only case data available.
        case_data : shape (T, L, 2) — case counts (used in M-step of EM)

        Returns
        -------
        self
        """
        alpha = self._posterior_alpha.copy()

        # Update from contact pairs (M-step counts)
        if contact_pairs is not None and len(contact_pairs) > 0:
            alpha = self._update_from_contacts(alpha, contact_pairs)

        # EM loop: iterate between SI and case likelihood
        if case_data is not None:
            for em_iter in range(self.em_iterations):
                # Current SI estimate
                si_mean = alpha / alpha.sum()
                # Compute marginal likelihood gradient w.r.t. alpha
                alpha = self._m_step_from_cases(alpha, si_mean, case_data)

        self._posterior_alpha = alpha
        return self

    @property
    def posterior_mean(self) -> np.ndarray:
        """Posterior mean serial interval: shape (max_si+1,)."""
        return self._posterior_alpha / self._posterior_alpha.sum()

    @property
    def posterior_std(self) -> np.ndarray:
        """Posterior std for each SI bin."""
        alpha = self._posterior_alpha
        alpha0 = alpha.sum()
        p = alpha / alpha0
        return np.sqrt(p * (1 - p) / (alpha0 + 1))

    def sample(self, n_samples: int = 1000) -> np.ndarray:
        """
        Draw n_samples serial interval distributions from the Dirichlet posterior.
        Returns shape (n_samples, max_si+1).
        """
        return self.rng.dirichlet(self._posterior_alpha, size=n_samples)

    def credible_interval(self, q: float = 0.95) -> tuple:
        """
        Posterior credible interval for the mean SI.
        Returns (lower, upper) in days.
        """
        samples = self.sample(5000)
        days    = np.arange(self.max_si + 1)
        mean_si = (samples * days).sum(axis=1)
        lo = np.percentile(mean_si, (1 - q) / 2 * 100)
        hi = np.percentile(mean_si, (1 + q) / 2 * 100)
        return float(lo), float(hi)

    def mean_si_days(self) -> float:
        """Posterior mean of the mean serial interval in days."""
        days = np.arange(self.max_si + 1)
        return float((self.posterior_mean * days).sum())

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _init_dirichlet_prior(self) -> np.ndarray:
        """
        Convert prior mean/SD into Dirichlet concentration parameters.
        Uses a discretised log-normal as the prior shape.
        """
        from scipy.stats import lognorm
        days = np.arange(self.max_si + 1, dtype=float)
        cv2  = (self.prior_sd / max(self.prior_mean, 0.1)) ** 2
        mu   = np.log(self.prior_mean / np.sqrt(1 + cv2))
        sig  = np.sqrt(np.log(1 + cv2))
        dist = lognorm(s=sig, scale=np.exp(mu))

        probs = dist.cdf(days + 0.5) - dist.cdf(days - 0.5)
        probs[0] = 0.0
        probs /= probs.sum()

        # Concentration: total pseudo-count = 20 (weak prior)
        return probs * 20.0

    def _update_from_contacts(
        self, alpha: np.ndarray, pairs: np.ndarray
    ) -> np.ndarray:
        """
        Bayesian update: count observed serial intervals from contact pairs
        and add to Dirichlet concentration (conjugate update).
        """
        alpha_new = alpha.copy()
        for row in pairs:
            infector_day, infectee_day = int(row[0]), int(row[1])
            si_obs = infectee_day - infector_day
            if 1 <= si_obs <= self.max_si:
                alpha_new[si_obs] += 1.0
        return alpha_new

    def _m_step_from_cases(
        self,
        alpha: np.ndarray,
        si_current: np.ndarray,
        cases: np.ndarray,
        step_size: float = 0.05,
    ) -> np.ndarray:
        """
        Gradient step on Dirichlet parameters to improve marginal
        likelihood of observed case counts.

        Approximation: use expected SI gradient from renewal equation.
        For a proper EM this would use the Bayesian core's Rt samples;
        here we use a fast approximation for efficiency.
        """
        T, L, V = cases.shape
        alpha0  = alpha.sum()
        p       = alpha / alpha0

        # Gradient of log marginal likelihood w.r.t. each SI bin probability
        # From renewal equation: d log L / d w[s] ≈
        #   sum_{t,l,v} [I[t,l,v]/Lambda[t,l,v] - Rt] * I[t-s,l,v]
        grad = np.zeros(len(alpha))

        # Quick Rt approximation: I[t] / Lambda[t]
        for s in range(1, min(len(si_current), T)):
            shifted = np.zeros((T, L, V))
            shifted[s:] = cases[:T-s]
            lam = si_current[s] * shifted
            lam_total   = lam.sum(axis=(1, 2))
            cases_total = cases.sum(axis=(1, 2))
            safe_lam    = np.maximum(lam_total, 1e-10)
            rt_approx   = np.where(lam_total > 0, cases_total / safe_lam, 1.0)

            residual = cases_total - rt_approx * lam_total
            grad[s] += np.clip(residual.sum(), -10, 10)

        # Update Dirichlet concentrations
        # Dirichlet log-likelihood gradient: d/d alpha[s] = digamma(alpha[s]) - digamma(alpha0)
        psi_alpha  = digamma(alpha)
        psi_alpha0 = digamma(alpha0)
        dirichlet_grad = psi_alpha - psi_alpha0

        # Combined gradient step
        alpha_new = alpha + step_size * (grad + 0.1 * dirichlet_grad)
        alpha_new = np.maximum(alpha_new, 0.01)   # keep positive
        alpha_new[0] = 0.01                        # SI cannot be 0

        return alpha_new
