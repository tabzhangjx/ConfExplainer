"""Read and write the released per-seed JSON format without changing the summary row."""

import json
from pathlib import Path

import numpy as np


def save_confidence_results(score, expls, save_path, file_name):
    explanations = [
        [
            int(index),
            graph.detach().cpu().tolist(),
            np.asarray(truth).tolist(),
            weights.detach().cpu().tolist(),
        ]
        for index, graph, truth, weights in expls
    ]
    folder = Path(save_path)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / file_name).open("w", encoding="utf-8") as output:
        json.dump([*score, explanations], output)


def load_confidence_results(save_path, file_name):
    return json.loads((Path(save_path) / file_name).read_text(encoding="utf-8"))
