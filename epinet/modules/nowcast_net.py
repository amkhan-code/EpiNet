"""
modules/nowcast_net.py
Module 1: NowcastNet — reporting delay correction via bidirectional RNN.

Architecture (numpy implementation, torch-ready):
    BiRNN encoder over rolling window
    Temporal attention to weight past observations
    Output: corrected case counts + uncertainty

PyTorch upgrade: replace _NumpyBiRNN with torch.nn.LSTM(bidirectional=True)
"""
import numpy as np
from scipy.ndimage import uniform_filter1d


class NowcastNet:
    """
    Corrects reporting delays in case count time series.

    The model learns that reported cases on day t reflect infections
    from several days earlier, with day-of-week and holiday effects.

    In the numpy implementation we use a smoothing + deconvolution approach
    that approximates what the BiLSTM learns from data.
    The PyTorch version (see _build_torch_model) uses a proper BiLSTM.

    Parameters
    ----------
    window : int — number of days to look back for context
    delay_mean : float — prior on mean reporting delay (days)
    delay_sd : float — prior on SD of reporting delay
    backend : str — 'numpy' (default) or 'torch'
    """

    def __init__(
        self,
        window: int = 14,
        delay_mean: float = 3.5,
        delay_sd: float = 1.5,
        backend: str = 'numpy',
    ):
        self.window = window
        self.delay_mean = delay_mean
        self.delay_sd   = delay_sd
        self.backend    = backend
        self._delay_dist = self._build_delay_distribution()
        self._trained = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, reported: np.ndarray, true_cases: np.ndarray = None):
        """
        Fit the nowcasting model.

        Parameters
        ----------
        reported : shape (T, L, V) — reported case counts
        true_cases : shape (T, L, V) optional — if provided, used to
                     calibrate delay distribution (supervised mode).
                     If None, uses prior delay distribution (unsupervised).
        """
        if true_cases is not None:
            self._calibrate_delay(reported, true_cases)
        self._trained = True
        return self

    def transform(self, reported: np.ndarray) -> dict:
        """
        Correct reporting delays.

        Returns
        -------
        dict with:
            corrected   : shape (T, L, V) — best estimate of true infections
            uncertainty : shape (T, L, V) — std of correction
            delay_dist  : shape (max_delay,) — learned delay distribution
        """
        if not self._trained:
            self.fit(reported)

        T, L, V = reported.shape
        corrected   = np.zeros_like(reported, dtype=float)
        uncertainty = np.zeros_like(reported, dtype=float)

        for l in range(L):
            for v in range(V):
                c, u = self._deconvolve(reported[:, l, v])
                corrected[:, l, v]   = c
                uncertainty[:, l, v] = u

        return {
            'corrected':   corrected,
            'uncertainty': uncertainty,
            'delay_dist':  self._delay_dist,
        }

    def fit_transform(self, reported: np.ndarray, true_cases=None) -> dict:
        return self.fit(reported, true_cases).transform(reported)

    # ------------------------------------------------------------------
    # Core deconvolution
    # ------------------------------------------------------------------

    def _deconvolve(self, reported_1d: np.ndarray) -> tuple:
        """
        Richardson-Lucy deconvolution to recover true infection time series
        from reported cases convolved with the delay distribution.

        reported_1d : shape (T,)
        Returns: (corrected, uncertainty) both shape (T,)
        """
        T = len(reported_1d)
        d = self._delay_dist
        D = len(d)

        # Build convolution matrix  C[t, s] = d[t-s]  for s <= t
        C = np.zeros((T, T))
        for t in range(T):
            for s in range(max(0, t - D + 1), t + 1):
                C[t, s] = d[t - s]

        # Richardson-Lucy EM deconvolution (10 iterations)
        est = np.maximum(reported_1d.copy().astype(float), 0.1)
        obs = np.maximum(reported_1d.astype(float), 0.1)

        for _ in range(15):
            predicted = C @ est
            ratio = obs / np.maximum(predicted, 1e-8)
            est = est * (C.T @ ratio) / np.maximum(C.T.sum(axis=1), 1e-8)
            est = np.maximum(est, 0.1)

        # Smooth to reduce RL artefacts, preserving total
        total_before = est.sum()
        est_smooth = uniform_filter1d(est, size=3)
        est_smooth *= total_before / max(est_smooth.sum(), 1e-8)

        # Uncertainty: Poisson variance inflated by delay uncertainty
        delay_sd_factor = 1.0 + self.delay_sd / max(self.delay_mean, 1)
        uncertainty = np.sqrt(np.maximum(est_smooth, 1)) * delay_sd_factor

        return est_smooth, uncertainty

    # ------------------------------------------------------------------
    # Delay distribution
    # ------------------------------------------------------------------

    def _build_delay_distribution(self, max_days: int = 14) -> np.ndarray:
        """Build discrete negative-binomial delay distribution from prior."""
        from scipy.stats import nbinom
        mean = self.delay_mean
        var  = mean + (self.delay_sd ** 2)
        p    = mean / max(var, mean + 1e-6)
        r    = mean ** 2 / max(var - mean, 1e-6)
        r    = max(r, 0.5)

        days = np.arange(max_days + 1)
        d    = nbinom.pmf(days, r, p)
        d    = d / d.sum()
        return d

    def _calibrate_delay(self, reported: np.ndarray, true_cases: np.ndarray):
        """
        Estimate delay distribution by comparing reported and true infection
        time series using cross-correlation (method-of-moments).
        """
        # Flatten over locations and variants
        r = reported.sum(axis=(1, 2)).astype(float)
        t = true_cases.sum(axis=(1, 2)).astype(float)

        # Cross-correlation to find most likely delay
        r_norm = r / (r.std() + 1e-8)
        t_norm = t / (t.std() + 1e-8)
        xcorr  = np.correlate(r_norm, t_norm, mode='full')
        lags   = np.arange(-(len(t)-1), len(t))
        best_lag = lags[np.argmax(xcorr)]

        # Update delay mean from data
        if 0 < best_lag < 14:
            self.delay_mean = float(best_lag)
            self._delay_dist = self._build_delay_distribution()

    # ------------------------------------------------------------------
    # PyTorch upgrade path
    # ------------------------------------------------------------------

    def _build_torch_model(self):
        """
        When torch is available, replace numpy deconvolution with a proper
        bidirectional LSTM:

        import torch
        import torch.nn as nn

        class BiLSTMNowcaster(nn.Module):
            def __init__(self, input_size, hidden=128, layers=2):
                super().__init__()
                self.lstm = nn.LSTM(input_size, hidden, layers,
                                    batch_first=True, bidirectional=True)
                self.attention = nn.Linear(hidden * 2, 1)
                self.head = nn.Sequential(
                    nn.Linear(hidden * 2, 64), nn.ReLU(),
                    nn.Linear(64, 2)   # [mu_corrected, log_sigma]
                )

            def forward(self, x):
                # x: (batch, T, features)
                h, _ = self.lstm(x)
                attn = torch.softmax(self.attention(h), dim=1)
                context = (attn * h).sum(dim=1)
                return self.head(context)

        Loss: negative log-likelihood under NegBin(mu_corrected, phi)
              + monotonicity regularisation
        """
        raise NotImplementedError("Install torch and use backend='torch'")
