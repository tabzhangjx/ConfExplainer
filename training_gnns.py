"""Original training entry point. Prefer run.py train for a single experiment."""

import sys
from experiments.cli import main
from experiments.runner import train as train_

if __name__ == "__main__":
    if sys.argv[1:]:
        main(["train", *sys.argv[1:]])
    else:
        train_("ba2motif", "GraphGCN")
