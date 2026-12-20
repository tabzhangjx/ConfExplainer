"""Summarize per-seed and per-graph confidence metrics."""

import numpy as np
from scipy.stats import spearmanr

from . import metrics


def _scores(truth, predictions):
    return {
        "auc": metrics.evaluate_auc(truth, predictions),
        "nll": metrics.evaluate_nll(truth, predictions),
        "brier": metrics.evaluate_brier_score(truth, predictions),
        "ece": metrics.evaluate_ece_mce_score(truth, predictions)[0],
    }


def score_orientations(truth, predictions):
    """Keep raw scores and the release's label-selected orientation as separate fields."""
    truth = np.asarray(truth, dtype=np.float32).tolist()
    predictions = np.asarray(predictions, dtype=np.float32).tolist()
    raw = _scores(truth, predictions)
    reverse = _scores(truth, [1.0 - p for p in predictions])
    selected = raw if raw["auc"] > reverse["auc"] else reverse
    return {**raw, **{f"re_{key}": value for key, value in selected.items()}}


def summarize(rows, *, correlations=False):
    if not rows:
        raise ValueError("No scored edges available for the confidence report")
    columns = {key: np.array([row[key] for row in rows]) for key in rows[0]}
    summary = {}
    print("Graph-level metrics" if correlations else "Seed-level metrics")
    for key, values in columns.items():
        mean, std = float(values.mean()), float(values.std())
        summary[key], summary[key + "_std"] = mean, std
        label = key.replace("re_", "Reversed ").replace("brier", "Brier")
        print(f"{label}  {mean:.4f} ({std:.4f})")
    if correlations:
        for prefix in ("", "re_"):
            x = columns[prefix + "auc"]
            for metric in ("nll", "brier", "ece"):
                y = columns[prefix + metric]
                pair = f"{prefix}auc and {prefix}{metric}"
                if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
                    print(f"{pair}  correlation undefined")
                    continue
                print(
                    f"{pair}  Pearson {np.corrcoef(x, y)[0, 1]:.4f}  Spearman {spearmanr(x, y).statistic:.4f}"
                )
    return summary
