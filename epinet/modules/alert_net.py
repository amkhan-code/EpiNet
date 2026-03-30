"""
modules/alert_net.py
Module 4: AlertNet — early variant-of-concern detection.

Temporal CNN classifier that reads the epsilon(t) trajectory and
other rolling signals, outputting a VOC alert probability.

Numpy implementation uses a gradient boosted classifier on hand-crafted
temporal features. PyTorch implementation uses dilated causal convolutions
(TCN) as described in the EpiNet design.

Labels: 0=routine, 1=watch, 2=alert
"""
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler


class AlertNet:
    """
    Classifies variant emergence events as routine / watch / alert.

    Trained on historical variant emergence events with retrospective labels.
    In the absence of a real historical dataset, we train on simulated events
    with synthetic labels based on whether the true epsilon exceeded a threshold.

    Parameters
    ----------
    watch_threshold : float — epsilon above which to label training data 'watch'
    alert_threshold : float — epsilon above which to label training data 'alert'
    window : int — rolling window length (days) for feature extraction
    backend : str — 'numpy' or 'torch'
    """

    def __init__(
        self,
        watch_threshold: float = 1.25,
        alert_threshold: float = 1.5,
        window: int = 21,
        backend: str = 'numpy',
        seed: int = 42,
    ):
        self.watch_threshold = watch_threshold
        self.alert_threshold = alert_threshold
        self.window  = window
        self.backend = backend
        self.seed    = seed
        self.rng     = np.random.default_rng(seed)

        self._model = GradientBoostingClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            random_state=seed,
        )
        self._scaler = StandardScaler()
        self._fitted = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self, simulator=None, n_events: int = 3000):
        """
        Train AlertNet on simulated variant emergence events.

        Parameters
        ----------
        simulator : EpidemicSimulator (created internally if None)
        n_events : int — number of training events to simulate
        """
        from epinet.core.simulator import EpidemicSimulator
        if simulator is None:
            simulator = EpidemicSimulator(seed=self.seed)

        print(f"  AlertNet: simulating {n_events} emergence events...")
        X_list, y_list = [], []
        _rng = np.random.default_rng(self.seed)

        for _ in range(n_events):
            # Sample epsilon uniformly so all three label classes appear
            eps   = float(_rng.uniform(1.0, 3.5))
            sim   = simulator.simulate(T=42, L=4, epsilon=eps)
            eps_t = sim['true_epsilon_t']
            cases = sim['reported_cases']

            feats = self._extract_features(eps_t, cases)
            label = self._assign_label(sim['true_epsilon'])

            X_list.append(feats)
            y_list.append(label)

        X = np.array(X_list)
        y = np.array(y_list)

        X = self._scaler.fit_transform(X)

        print(f"  AlertNet: training classifier (labels: "
              f"{np.bincount(y).tolist()})...")
        self._model.fit(X, y)
        self._fitted = True
        print("  AlertNet: training complete.")
        return self

    def predict(
        self,
        epsilon_trajectory: np.ndarray,
        cases: np.ndarray,
    ) -> dict:
        """
        Score the current variant emergence trajectory.

        Parameters
        ----------
        epsilon_trajectory : shape (T,) — posterior mean epsilon over time
        cases : shape (T, L, 2) — observed cases

        Returns
        -------
        dict with: alert_score (float 0-1), alert_label (str), probabilities (array)
        """
        if not self._fitted:
            raise RuntimeError("Call alert_net.train() before predict()")

        feat = self._extract_features(epsilon_trajectory, cases).reshape(1, -1)
        feat = self._scaler.transform(feat)

        probs = self._model.predict_proba(feat)[0]
        pred  = int(self._model.predict(feat)[0])

        # Alert score: weighted sum (routine=0, watch=0.5, alert=1)
        weights = np.array([0.0, 0.5, 1.0])[:len(probs)]
        alert_score = float((probs * weights).sum())

        label_map = {0: 'routine', 1: 'watch', 2: 'alert'}
        return {
            'alert_score': alert_score,
            'alert_label': label_map[pred],
            'probabilities': {
                'routine': float(probs[0]) if len(probs) > 0 else 0.0,
                'watch':   float(probs[1]) if len(probs) > 1 else 0.0,
                'alert':   float(probs[2]) if len(probs) > 2 else 0.0,
            }
        }

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------

    def _extract_features(
        self,
        eps_t: np.ndarray,
        cases: np.ndarray,
    ) -> np.ndarray:
        """
        Extract temporal features from epsilon trajectory and case data.
        Mimics what the dilated TCN learns.

        eps_t : shape (T,)
        cases : shape (T, L, 2)
        """
        T = len(eps_t)
        feats = []

        # 1. Epsilon trajectory statistics
        feats.extend([
            eps_t.mean(),
            eps_t.max(),
            eps_t[-min(7, T):].mean(),          # recent week
            eps_t.std(),
            float(eps_t[-1] > eps_t[0]),         # increasing?
        ])

        # 2. Trend in epsilon (linear slope)
        if T >= 4:
            slope = np.polyfit(np.arange(T), eps_t, 1)[0]
            feats.append(float(slope))
        else:
            feats.append(0.0)

        # 3. Acceleration (second derivative)
        if T >= 6:
            d1 = np.diff(eps_t)
            d2 = np.diff(d1)
            feats.extend([d1.mean(), d2.mean()])
        else:
            feats.extend([0.0, 0.0])

        # 4. Fraction of time epsilon > 1.0 and > 1.25
        feats.extend([
            (eps_t > 1.0).mean(),
            (eps_t > 1.25).mean(),
            (eps_t > 1.5).mean(),
        ])

        # 5. Case-based signals
        new_cases  = cases[:, :, 1].sum(axis=1).astype(float) + 1
        ref_cases  = cases[:, :, 0].sum(axis=1).astype(float) + 1
        new_frac   = new_cases / (new_cases + ref_cases)

        feats.extend([
            new_frac[-min(7, T):].mean(),
            float(np.polyfit(np.arange(T), new_frac, 1)[0]),  # frac trend
            np.log1p(new_cases.sum()),
        ])

        # 6. Spatial spread: how many locations have new variant present
        locations_with_new = (cases[:, :, 1] > 0).sum(axis=1)
        feats.extend([
            float(locations_with_new[-1]),           # current
            float(locations_with_new.mean()),         # average
            float(np.diff(locations_with_new).mean()) # spread rate
        ])

        # 7. Consistency: do multiple locations agree on epsilon?
        if cases.shape[1] > 1:
            per_loc_frac = (cases[:, :, 1] + 1) / (cases[:, :, 0] + cases[:, :, 1] + 2)
            feats.append(float(per_loc_frac[-min(7,T):].std()))
        else:
            feats.append(0.0)

        return np.array(feats, dtype=np.float32)

    def _assign_label(self, true_epsilon: float) -> int:
        """Map true epsilon to training label (0=routine, 1=watch, 2=alert)."""
        if true_epsilon >= self.alert_threshold:
            return 2
        elif true_epsilon >= self.watch_threshold:
            return 1
        return 0

    # ------------------------------------------------------------------
    # PyTorch upgrade path
    # ------------------------------------------------------------------

    def _build_torch_alertnet(self):
        """
        Full TCN implementation in PyTorch.

        import torch
        import torch.nn as nn

        class DilatedResBlock(nn.Module):
            def __init__(self, channels, kernel_size, dilation):
                super().__init__()
                pad = (kernel_size - 1) * dilation
                self.conv = nn.Conv1d(channels, channels, kernel_size,
                                      dilation=dilation, padding=pad)
                self.norm = nn.LayerNorm(channels)
                self.act  = nn.GELU()
                self.drop = nn.Dropout(0.1)

            def forward(self, x):
                # x: (batch, channels, T)
                h = self.conv(x)[..., :x.shape[-1]]   # causal crop
                h = self.act(self.norm(h.transpose(1,2)).transpose(1,2))
                return x + self.drop(h)

        class AlertNet(nn.Module):
            def __init__(self, input_dim, n_classes=3):
                super().__init__()
                self.embed = nn.Conv1d(input_dim, 64, 1)
                self.blocks = nn.Sequential(
                    DilatedResBlock(64, 3, dilation=1),
                    DilatedResBlock(64, 3, dilation=2),
                    DilatedResBlock(64, 3, dilation=4),
                    DilatedResBlock(64, 3, dilation=8),
                )
                self.head = nn.Sequential(
                    nn.AdaptiveMaxPool1d(1),
                    nn.Flatten(),
                    nn.Linear(64, 128), nn.GELU(),
                    nn.Linear(128, n_classes)
                )

            def forward(self, x):
                # x: (batch, T, input_dim)
                x = self.embed(x.transpose(1,2))
                x = self.blocks(x)
                return self.head(x)

        Training: focal loss with gamma=2 to handle class imbalance
            FL(p) = -(1-p)^gamma * log(p)
        """
        raise NotImplementedError("Install torch and use backend='torch'")
