"""Resolve experiment settings before constructing any models."""

import random

from utils.paths import checkpoint_dir, data_dir


def settings(args):
    options = dict(
        action=args.action,
        dataset=args.dataset,
        model="GraphGCN",
        data_dir=str(data_dir()),
        checkpoint=str(checkpoint_dir("GraphGCN", args.dataset) / "best_model"),
    )
    if args.action == "train":
        return dict(options, epochs=args.epochs or 3000, seed=args.seed)
    name = args.explainer
    options.update(
        explainer=name,
        loss={"CONF5PGE": "ibconf5", "CONF6PGE": "ibconf5", "PGE": "ib"}[name],
        epochs=args.epochs or 30,
        weight=args.weight,
        seeds=args.seeds or list(range(10)),
    )
    return options


def train(dataset, model="GraphGCN", epochs=3000, seed=42):
    import numpy as np
    import torch

    from utils.training import GNNTrainer

    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    return GNNTrainer(dataset, model, epochs=epochs, seed=seed).train()


def run(config):
    dataset, model = config["dataset"], config["model"]
    if not (data_dir() / "dataset").is_dir():
        raise FileNotFoundError(f"Missing dataset directory: {data_dir() / 'dataset'}")
    if config["action"] == "train":
        return train(dataset, model, config["epochs"], config["seed"])
    if not (checkpoint_dir(model, dataset) / "best_model").is_file():
        raise FileNotFoundError(
            f"Missing {config['checkpoint']}. Run python run.py train --dataset {dataset} first."
        )
    params = (dataset, model, config["explainer"])
    options = dict(loss_type=config["loss"], seeds=config["seeds"], force_run=True)
    from utils.confidence_util.confidence_evaluating import ConfidenceEvaluator

    experiment = ConfidenceEvaluator(*params, **options, save_confidence_scores=True)
    explainer = experiment.explainer_manager.explainer
    explainer.epochs = config["epochs"]
    explainer.conf_loss_weight = config["weight"]
    return experiment.set_experiments()
