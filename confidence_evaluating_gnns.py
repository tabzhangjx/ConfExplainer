"""Compatibility entry point. Use run.py explain for a single experiment."""

import sys

from experiments.cli import main

_LEGACY = [
    "run_pge_noisy_test",
    "run_confpge_noisy_test",
    "run_confpge",
    "run_time_analyze",
    "run_ablation",
    "run_baselines",
    "run_ensembles",
    "run_llm",
    "survey_the_extreme_edge_value",
]


__all__ = list(_LEGACY)


def __getattr__(name):
    if name in __all__:
        from experiments import legacy_sweeps

        return getattr(legacy_sweeps, name)
    raise AttributeError(name)


if __name__ == "__main__":
    if sys.argv[1:]:
        main(["explain", *sys.argv[1:]])
    else:
        from experiments import legacy_sweeps

        legacy_sweeps.run_time_analyze()
        legacy_sweeps.run_ensembles()
