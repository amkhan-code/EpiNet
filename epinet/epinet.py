"""
epinet/epinet.py
Main EpiNet class — orchestrates all four ML modules + Bayesian core.
"""
import time
import numpy as np

from epinet.core.bayesian import BayesianCore
from epinet.core.simulator import EpidemicSimulator
from epinet.modules.nowcast_net import NowcastNet
from epinet.modules.si_net import SINet
from epinet.modules.npe import NPE
from epinet.modules.alert_net import AlertNet
from epinet.utils.data import EpidemicData, EpiNetResult


class EpiNet:
    """
    EpiNet: ML-augmented transmission advantage estimation.

    Wraps four ML modules around the MV-EpiEstim+ Bayesian core:
        1. NowcastNet  — delay correction
        2. SINet       — serial interval learning
        3. NPE         — fast amortised inference
        4. AlertNet    — VOC early warning

    Parameters
    ----------
    use_npe : bool — use NPE for fast inference (default True).
              Falls back to Gibbs sampler if NPE fails.
    use_nowcast : bool — apply NowcastNet delay correction (default True)
    use_si_learning : bool — use SINet to update SI from contact data
    time_varying_epsilon : bool — model epsilon as random walk over time
    backend : str — 'numpy' (default) or 'torch' (requires PyTorch)
    n_npe_train : int — simulations for NPE training (more = better)
    n_alert_train : int — simulations for AlertNet training
    verbose : bool
    """

    def __init__(
        self,
        use_npe: bool = True,
        use_nowcast: bool = True,
        use_si_learning: bool = True,
        time_varying_epsilon: bool = True,
        backend: str = 'numpy',
        n_npe_train: int = 3000,
        n_alert_train: int = 2000,
        gibbs_iter: int = 1500,
        gibbs_burnin: int = 400,
        seed: int = 42,
        verbose: bool = True,
    ):
        self.use_npe = use_npe
        self.use_nowcast = use_nowcast
        self.use_si_learning = use_si_learning
        self.backend = backend
        self.verbose = verbose
        self.seed = seed
        self._n_alert_train = n_alert_train

        # Instantiate all modules
        self.nowcast = NowcastNet(backend=backend)
        self.si_net  = SINet(seed=seed)
        self.npe     = NPE(n_training_simulations=n_npe_train,
                           backend=backend, seed=seed)
        self.alert   = AlertNet(backend=backend, seed=seed)
        self.bayes   = BayesianCore(
            time_varying=time_varying_epsilon,
            n_iter=gibbs_iter,
            n_burnin=gibbs_burnin,
            seed=seed,
        )

        self._simulator = EpidemicSimulator(seed=seed)
        self._trained   = False

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train_ml_modules(self):
        """
        Train NPE and AlertNet on simulated data.
        Should be called once before fit().
        """
        self._log("Training ML modules on simulated data...")

        if self.use_npe:
            self.npe.train(self._simulator)

        self.alert.train(self._simulator, n_events=self._n_alert_train)
        self._trained = True
        self._log("ML modules trained.")
        return self

    # ------------------------------------------------------------------
    # Main inference
    # ------------------------------------------------------------------

    def fit(
        self,
        cases: np.ndarray,
        serial_interval: np.ndarray,
        contact_pairs: np.ndarray = None,
        mobility: np.ndarray = None,
        hospitalisations: np.ndarray = None,
    ) -> EpiNetResult:
        """
        Run full EpiNet inference pipeline.

        Parameters
        ----------
        cases : shape (T, L, 2) — daily cases [reference, new_variant]
        serial_interval : shape (S,) — prior SI distribution (sum to 1)
        contact_pairs : shape (N, 3) optional — for SINet
        mobility : shape (L, L) optional — spatial coupling
        hospitalisations : shape (T, L, 2) optional — for severity psi

        Returns
        -------
        EpiNetResult
        """
        t0 = time.time()

        if not self._trained:
            self._log("Auto-training ML modules (call train_ml_modules() "
                      "first to control training)")
            self.train_ml_modules()

        data = EpidemicData(cases, serial_interval,
                            contact_pairs=contact_pairs,
                            mobility_matrix=mobility)

        # ── Step 1: NowcastNet — correct reporting delays ──────────────
        if self.use_nowcast:
            self._log("Step 1/5: NowcastNet — correcting reporting delays...")
            now_result = self.nowcast.fit_transform(cases)
            corrected_cases = now_result['corrected']
        else:
            corrected_cases = cases.astype(float)

        # ── Step 2: SINet — update serial interval posterior ──────────
        if self.use_si_learning:
            self._log("Step 2/5: SINet — estimating serial interval...")
            self.si_net.fit(
                contact_pairs=contact_pairs,
                case_data=corrected_cases,
            )
            si_posterior = self.si_net.posterior_mean
            si_std       = self.si_net.posterior_std
        else:
            si_posterior = serial_interval
            si_std       = np.zeros_like(serial_interval)

        # ── Step 3: Compute infectiousness Lambda ──────────────────────
        data_si = EpidemicData(corrected_cases, si_posterior,
                               mobility_matrix=mobility)
        lam = data_si.infectiousness(si_posterior)

        # ── Step 4: Inference (NPE or Gibbs) ──────────────────────────
        npe_used      = False
        gibbs_converged = True

        if self.use_npe:
            self._log("Step 3/5: NPE — fast posterior inference...")
            try:
                npe_result = self.npe.predict(corrected_cases)
                eps_mean   = npe_result['epsilon_mean']
                eps_std    = npe_result['epsilon_std']
                eps_ci     = npe_result['epsilon_ci']

                # Run Gibbs for full Rt estimates (fast subset)
                self._log("Step 4/5: Gibbs (Rt only, NPE provided epsilon)...")
                bayes_result = self.bayes.fit(
                    corrected_cases.astype(int), lam, mobility
                )
                rt_mean = bayes_result['rt_mean']
                rt_ci   = bayes_result['rt_ci']
                gibbs_converged = bayes_result['converged']

                # Build epsilon trajectory from NPE samples
                T = cases.shape[0]
                eps_traj = np.full(T, eps_mean)
                eps_traj_ci = np.column_stack([
                    np.full(T, eps_ci[0]),
                    np.full(T, eps_ci[1]),
                ])
                npe_used = True

            except Exception as e:
                self._log(f"NPE failed ({e}), falling back to Gibbs...")
                npe_used = False

        if not npe_used:
            self._log("Step 3-4/5: Gibbs sampler (full inference)...")
            bayes_result = self.bayes.fit(
                corrected_cases.astype(int), lam, mobility
            )
            eps_mean  = bayes_result['epsilon_mean']
            eps_std   = bayes_result['epsilon_std']
            eps_ci    = bayes_result['epsilon_ci']
            eps_traj  = bayes_result['epsilon_trajectory']
            eps_traj_ci = bayes_result['epsilon_trajectory_ci']
            rt_mean   = bayes_result['rt_mean']
            rt_ci     = bayes_result['rt_ci']
            gibbs_converged = bayes_result['converged']

        # ── Step 5: AlertNet — VOC classification ─────────────────────
        self._log("Step 5/5: AlertNet — variant alert scoring...")
        alert_result = self.alert.predict(eps_traj, corrected_cases)

        # ── Optional: severity estimation ─────────────────────────────
        psi_mean, psi_ci = None, None
        if hospitalisations is not None:
            psi_mean, psi_ci = self._estimate_severity(
                hospitalisations, corrected_cases, eps_mean
            )

        runtime = time.time() - t0
        self._log(f"Done in {runtime:.2f}s")

        return EpiNetResult(
            epsilon_mean=eps_mean,
            epsilon_std=eps_std,
            epsilon_ci=eps_ci,
            epsilon_trajectory=eps_traj,
            epsilon_trajectory_ci=eps_traj_ci,
            rt_mean=rt_mean,
            rt_ci=rt_ci,
            si_posterior_mean=si_posterior,
            si_posterior_std=si_std,
            alert_score=alert_result['alert_score'],
            alert_label=alert_result['alert_label'],
            nowcast_correction=corrected_cases,
            gibbs_converged=gibbs_converged,
            npe_used=npe_used,
            runtime_seconds=runtime,
            psi_mean=psi_mean,
            psi_ci=psi_ci,
        )

    # ------------------------------------------------------------------
    # Severity estimation
    # ------------------------------------------------------------------

    def _estimate_severity(
        self,
        hosp: np.ndarray,
        cases: np.ndarray,
        epsilon: float,
        delay_days: int = 10,
    ) -> tuple:
        """
        Simple Gamma posterior for severity advantage psi.
        P(H[t] | I[t-delta]) ~ NegBin(psi * IFR_baseline * I[t-delta], phi)
        Approximated as Gamma conjugate update.
        """
        T = hosp.shape[0]
        if T <= delay_days:
            return None, None

        # Align cases and hospitalisations with delay
        cases_delayed = cases[:T-delay_days, :, 1].sum(axis=1)
        hosp_new = hosp[delay_days:, :, 1].sum(axis=1)

        # Moment-matching Gamma estimator
        ratio = hosp_new.sum() / max(cases_delayed.sum() * 0.02, 1e-8)
        psi_est = float(ratio)

        # Credible interval via Poisson approximation
        n = len(hosp_new)
        se = psi_est / np.sqrt(max(hosp_new.sum(), 1))
        ci = (max(psi_est - 1.96 * se, 0.01), psi_est + 1.96 * se)

        return psi_est, ci

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _log(self, msg: str):
        if self.verbose:
            print(f"[EpiNet] {msg}")
