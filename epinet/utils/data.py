"""
EpiNet data structures and preprocessing utilities.
"""
from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class EpidemicData:
    """
    Container for all data inputs to EpiNet.

    cases: np.ndarray, shape (T, L, V)
        Daily confirmed cases.
        T = number of days, L = locations, V = variants (0=reference, 1=new)
    serial_interval: np.ndarray, shape (S,)
        Discrete probability mass function. serial_interval[s] = P(SI = s days).
        Index 0 is unused (SI cannot be 0 days).
    contact_pairs: Optional[np.ndarray], shape (N, 3)
        Contact-tracing pairs: [infector_day, infectee_day, variant_id].
        Used by SINet to refine SI posterior. May be None.
    location_names: list[str]
        Human-readable region names, length L.
    variant_names: list[str]
        Variant labels, e.g. ['wildtype', 'alpha']. Length V.
    dates: Optional[np.ndarray]
        Array of date strings, length T.
    mobility_matrix: Optional[np.ndarray], shape (L, L)
        M[i,j] = fraction of population in location i that visits j per day.
        If None, locations treated as independent.
    """
    cases: np.ndarray
    serial_interval: np.ndarray
    contact_pairs: Optional[np.ndarray] = None
    location_names: Optional[list] = None
    variant_names: Optional[list] = None
    dates: Optional[np.ndarray] = None
    mobility_matrix: Optional[np.ndarray] = None

    def __post_init__(self):
        assert self.cases.ndim == 3, "cases must be shape (T, L, V)"
        self.T, self.L, self.V = self.cases.shape
        assert self.V == 2, "V must be 2 (reference + new variant)"
        assert np.abs(self.serial_interval.sum() - 1.0) < 1e-6, \
            "serial_interval must sum to 1"
        if self.location_names is None:
            self.location_names = [f"Location_{i}" for i in range(self.L)]
        if self.variant_names is None:
            self.variant_names = ["reference", "new_variant"]

    def infectiousness(self, si: np.ndarray) -> np.ndarray:
        """
        Compute Lambda[t, l, v] = sum_s I[t-s, l, v] * si[s]
        for all t, l, v.  Shape: (T, L, V).
        Lambda is the total infectious pressure from past cases.
        """
        T, L, V = self.cases.shape
        S = len(si)
        lam = np.zeros((T, L, V))
        for s in range(1, min(S, T)):
            lam[s:, :, :] += self.cases[:T-s, :, :] * si[s]
        return lam


@dataclass
class EpiNetResult:
    """
    Full output from EpiNet.fit().
    """
    # Core transmission advantage
    epsilon_mean: float
    epsilon_std: float
    epsilon_ci: tuple          # (lower, upper) 95% credible interval
    epsilon_trajectory: np.ndarray   # shape (T,) — time-varying posterior mean
    epsilon_trajectory_ci: np.ndarray  # shape (T, 2) — lower/upper

    # Reproduction numbers
    rt_mean: np.ndarray        # shape (T, L) — posterior mean Rt per location
    rt_ci: np.ndarray          # shape (T, L, 2)

    # Serial interval posterior
    si_posterior_mean: np.ndarray   # shape (S,)
    si_posterior_std: np.ndarray    # shape (S,)

    # Alert
    alert_score: float         # 0–1 probability of VOC
    alert_label: str           # 'routine', 'watch', or 'alert'

    # Diagnostics
    nowcast_correction: np.ndarray  # shape (T, L, V) — corrected case estimates
    gibbs_converged: bool
    npe_used: bool             # True if NPE ran; False if fell back to Gibbs
    runtime_seconds: float

    # Severity (if hospitalisation data provided)
    psi_mean: Optional[float] = None
    psi_ci: Optional[tuple] = None

    def summary(self) -> str:
        lines = [
            f"EpiNet result",
            f"  epsilon = {self.epsilon_mean:.3f} "
            f"(95% CI {self.epsilon_ci[0]:.3f}–{self.epsilon_ci[1]:.3f})",
            f"  SI mean = {(self.si_posterior_mean * np.arange(len(self.si_posterior_mean))).sum():.1f} days",
            f"  Alert: {self.alert_label} (score {self.alert_score:.2f})",
            f"  Runtime: {self.runtime_seconds:.2f}s  |  "
            f"{'NPE' if self.npe_used else 'Gibbs'}  |  "
            f"Converged: {self.gibbs_converged}",
        ]
        if self.psi_mean is not None:
            lines.append(
                f"  Severity psi = {self.psi_mean:.3f} "
                f"(95% CI {self.psi_ci[0]:.3f}–{self.psi_ci[1]:.3f})"
            )
        return "\n".join(lines)
