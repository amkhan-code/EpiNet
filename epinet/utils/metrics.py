"""utils/metrics.py — evaluation metrics for EpiNet."""
import numpy as np


def coverage_probability(
    true_values: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    return float(((true_values >= lower) & (true_values <= upper)).mean())


def mean_absolute_bias(true: np.ndarray, estimated: np.ndarray) -> float:
    return float(np.abs(true - estimated).mean())


def relative_bias(true: np.ndarray, estimated: np.ndarray) -> float:
    return float(((estimated - true) / np.maximum(np.abs(true), 1e-8)).mean())


def ci_width(lower: np.ndarray, upper: np.ndarray) -> float:
    return float((upper - lower).mean())


def alert_metrics(true_labels: np.ndarray, pred_labels: np.ndarray) -> dict:
    """Precision, recall, F1 for the 'alert' class (label=2)."""
    tp = ((pred_labels == 2) & (true_labels == 2)).sum()
    fp = ((pred_labels == 2) & (true_labels != 2)).sum()
    fn = ((pred_labels != 2) & (true_labels == 2)).sum()
    precision = tp / max(tp + fp, 1)
    recall    = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    return {'precision': float(precision), 'recall': float(recall), 'f1': float(f1)}


def evaluate_npe(simulator, npe, n_eval: int = 200) -> dict:
    """Run NPE on held-out simulations and compute all metrics."""
    trues, means, lowers, uppers = [], [], [], []
    for _ in range(n_eval):
        sim  = simulator.simulate(T=42, L=4)
        out  = npe.predict(sim['reported_cases'])
        trues.append(sim['true_epsilon'])
        means.append(out['epsilon_mean'])
        lowers.append(out['epsilon_ci'][0])
        uppers.append(out['epsilon_ci'][1])

    trues  = np.array(trues)
    means  = np.array(means)
    lowers = np.array(lowers)
    uppers = np.array(uppers)

    return {
        'mean_absolute_bias': mean_absolute_bias(trues, means),
        'relative_bias':      relative_bias(trues, means),
        'coverage_95':        coverage_probability(trues, lowers, uppers),
        'ci_width':           ci_width(lowers, uppers),
        'rmse':               float(np.sqrt(((trues - means) ** 2).mean())),
    }
