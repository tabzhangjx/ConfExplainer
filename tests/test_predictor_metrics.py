from types import SimpleNamespace

import pytest
import torch

from utils.predictor_metrics import classification_metrics


def test_short_batch_counts_once():
    def forward(x, *_):
        return x

    batches = [
        SimpleNamespace(
            x=torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            y=torch.tensor([0, 1]),
            edge_index=None,
            batch=None,
        ),
        SimpleNamespace(
            x=torch.tensor([[1.0, 0.0]]), y=torch.tensor([1]), edge_index=None, batch=None
        ),
    ]
    _, accuracy = classification_metrics(forward, batches)
    assert accuracy == pytest.approx(2 / 3)
