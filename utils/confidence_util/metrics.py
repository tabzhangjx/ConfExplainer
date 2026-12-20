"""Metric definitions from the original release, including its historical NLL convention."""

import numpy as np
import torch
from sklearn.metrics import brier_score_loss, roc_auc_score


def evaluate_auc(y_true, y_pred):
    """Keep the release's zero fallback for undefined ROC AUC."""
    try:
        return roc_auc_score(y_true, y_pred)
    except ValueError:
        return 0.0


def evaluate_rdd(ground_truth, explanation):
    """Reversed distribution distance is one minus root mean squared error."""
    if len(explanation) != len(ground_truth):
        raise ValueError("Expected one score per edge")
    diff = np.asarray(explanation, dtype=float) - np.asarray(ground_truth, dtype=float)
    return float(1 - np.sqrt(np.mean(diff**2)))


def evaluate_nll(tgt, src):
    """Historical score uses labels as BCE input and predicted probabilities as targets."""
    return torch.nn.functional.binary_cross_entropy(
        torch.as_tensor(tgt, dtype=torch.float32), torch.as_tensor(src, dtype=torch.float32)
    ).item()


def evaluate_brier_score(ground_truth, predictions):
    assert len(ground_truth) == len(predictions)
    brier_score = brier_score_loss(ground_truth, predictions)
    return brier_score


def evaluate_ece_mce_score(ground_truth, predictions, n_bins=10):
    """
    We estimate the expected calibration error (ECE) by dividing the predictions into N bins and computing the
    absolute difference between the accuracy and confidence in each bin.
    :param ground_truth:
    :param predictions:
    :param n_bins:
    :return:
    """
    ground_truth = np.array(ground_truth)
    predictions = np.array(predictions)
    bins = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(predictions, bins) - 1

    ece = 0
    mce = 0
    total_count = len(predictions)

    for i in range(n_bins):
        bin_mask = bin_indices == i
        bin_count = np.sum(bin_mask)

        if bin_count == 0:
            continue

        accuracy = np.mean(ground_truth[bin_mask])
        confidence = np.mean(predictions[bin_mask])
        bin_error = np.abs(accuracy - confidence)

        ece += (bin_count / total_count) * bin_error
        mce = max(mce, bin_error)

    return ece, mce
