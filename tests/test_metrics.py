import pytest

from utils.confidence_util import metrics


def test_released_score_conventions():
    truth, pred = [0.0, 1.0], [0.25, 0.75]
    assert metrics.evaluate_auc(truth, pred) == 1
    assert metrics.evaluate_rdd(truth, pred) == pytest.approx(0.75)
    assert metrics.evaluate_brier_score(truth, pred) == pytest.approx(0.0625)
    assert metrics.evaluate_nll(truth, pred) == pytest.approx(25)
    assert metrics.evaluate_ece_mce_score(truth, pred) == pytest.approx((0.25, 0.25))


def test_orientation_diagnostic_does_not_replace_raw_auc():
    from utils.confidence_util.reports import score_orientations, summarize

    row = score_orientations([0, 1], [0.9, 0.1])
    assert row["auc"] == 0 and row["re_auc"] == 1
    assert summarize([row], correlations=True)["auc"] == 0
