"""Reduce metrics by graph count, including the last short batch."""

import torch


@torch.no_grad()
def classification_metrics(model, loader):
    total_loss = correct = count = 0
    for batch in loader:
        logits = model(batch.x, batch.edge_index, batch.batch, getattr(batch, "edge_mask", None))
        labels = batch.y.reshape(-1).long()
        total_loss += torch.nn.functional.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(dim=-1) == labels).sum().item()
        count += labels.numel()
    if not count:
        raise ValueError("Expected a non-empty classification split")
    return total_loss / count, correct / count
