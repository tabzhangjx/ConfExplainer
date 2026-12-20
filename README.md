<div align="center">

# ConfExplainer

**[Is Your Explanation Reliable: Confidence-Aware Explanation on Graph Neural Networks](https://doi.org/10.1145/3711896.3737010)**

Jiaxing Zhang · Xiaoou Liu · Dongsheng Luo · Hua Wei

<a href="https://doi.org/10.1145/3711896.3737010"><img alt="KDD 2025" src="https://img.shields.io/badge/KDD%202025-24466D"></a>
<a href="https://arxiv.org/abs/2506.00437"><img alt="arXiv 2506.00437" src="https://img.shields.io/badge/arXiv-2506.00437-B31B1B"></a>
<a href="#installation"><img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB"></a>
<a href="#installation"><img alt="PyTorch 2.5.1" src="https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C"></a>

<a href="https://doi.org/10.1145/3711896.3737010">Paper</a> · <a href="https://tabzhangjx.github.io/ConfExplainer/">Project page</a> · <a href="https://drive.google.com/file/d/1JkkSioiM6D0bwz5zEsuUZTMeWSUlozU1/view?usp=sharing">Dataset</a> · <a href="#quick-start">Quick start</a> · <a href="#experiments">Experiments</a> · <a href="#citation">Citation</a>

</div>

ConfExplainer studies how much confidence to place in an edge explanation. It trains an explainer with a confidence-aware loss and evaluates edge ranking alongside calibration. The same predictor can be used for a PGExplainer baseline.

## Interactive project page

[Explore the method](https://tabzhangjx.github.io/ConfExplainer/#idea) · [Compare published results](https://tabzhangjx.github.io/ConfExplainer/#results) · [Build a command](https://tabzhangjx.github.io/ConfExplainer/#code) · [Download the comparison CSV](https://tabzhangjx.github.io/ConfExplainer/results.csv)

The [CPU check](https://tabzhangjx.github.io/ConfExplainer/cpu-check.csv) pairs seeds 7, 17 and 27 for one explainer epoch. It tests the code path independently of the published benchmark. After installing the dependencies, run the [check script](examples/project_check.py) from the repository root.

```bash
python examples/project_check.py data/dataset/ba2motif.pkl
```

Save [BA-2motif.pkl](https://github.com/tabzhangjx/MixupExplainer/blob/b9fda82ce76932fcb59687e1f849768a5253e0c6/MixupExplainer/ExplanationEvaluation/datasets/pkls/BA-2motif.pkl) as `data/dataset/ba2motif.pkl`. The script checks the file digest before loading it and stores its run in a temporary directory.

The static site lives on the [gh-pages branch](https://github.com/tabzhangjx/ConfExplainer/tree/gh-pages).

## Installation

Run commands from the repository root. The CPU environment was tested with Python 3.12, PyTorch 2.5.1 and PyTorch Geometric 2.6.1.

```bash
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` in Bash. Then install the pinned dependencies.

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Preview the resolved settings with `python run.py explain --dry-run`. Use `python run.py train --help` or `python run.py explain --help` for all options.

## Quick start

The [test suite](#tests) runs on generated graphs. For a one-epoch experiment with BA-2Motifs, prepare the [input file](#data) and run both stages.

```bash
python run.py train --dataset ba2motif --epochs 1 --seed 42
python run.py explain --dataset ba2motif --explainer CONF5PGE --weight 100 --epochs 1 --seeds 7
```

## Data

Get the [ConfExplainer data archive](https://drive.google.com/file/d/1JkkSioiM6D0bwz5zEsuUZTMeWSUlozU1/view?usp=sharing) and unpack the files you need. Keep the filenames and subdirectories shown below.

| Dataset key | File under `data/dataset/` |
| --- | --- |
| `ba2motif` | `ba2motif.pkl` |
| `mutag` | `Mutagenicity.pkl` |
| `benzene` | `dataverse_files/benzene.npz` |
| `flca` | `dataverse_files/fluoride_carbonyl.npz` |
| `alca` | `dataverse_files/alkane_carbonyl.npz` |

For a BA-2Motifs example, download [BA-2motif.pkl from MixupExplainer](https://github.com/tabzhangjx/MixupExplainer/blob/main/MixupExplainer/ExplanationEvaluation/datasets/pkls/BA-2motif.pkl) and save it as `data/dataset/ba2motif.pkl`. The loader expects adjacency matrices, node features and one-hot class labels. This file was used for a one-epoch CPU check. Confirm dataset versions and splits before comparing with the paper.

The default root is `data/`. To keep runs separate, set `XAIG_DATA_DIR` to another root containing a `dataset/` subdirectory. Relative paths resolve from the repository root. Only load pickle files and checkpoints you trust.

## Experiments

Train one predictor and reuse it for the confidence model and baseline.

```bash
python run.py train --dataset ba2motif --seed 42
python run.py explain --dataset ba2motif --explainer CONF5PGE --weight 100 --seeds 0 1 2
python run.py explain --dataset ba2motif --explainer PGE --seeds 0 1 2
```

| `--explainer` | Implementation | Loss key |
| --- | --- | --- |
| `CONF5PGE` | [Conf5PGExplainer](explainers/Conf5PGExplainer.py) | `ibconf5` |
| `CONF6PGE` | [Conf6PGExplainer](explainers/Conf6PGExplainer.py) | `ibconf5` |
| `PGE` | [PGExplainer](explainers/PGExplainer.py) | `ib` |

The confidence variants share the original loss key. `--weight` scales the confidence term and defaults to 100. The predictor runs for up to 3,000 epochs with seed 42. Explanations default to 30 epochs and seeds 0–9. Validation accuracy uses every graph in the split, including the last partial batch.

## Results and checkpoints

The trainer selects a checkpoint at `data/checkpoints/GraphGCN/ba2motif/best_model`. Explanation runs write `config.json` and `scores.json` under `data/results/confidence_evaluation/scores/<explainer>/<dataset>/GraphGCN/<run-id>/`. Each score row is `[seed, AUC, RDD, legacy NLL]`. RDD is one minus the root mean squared error of the edge scores.

The run ID depends on explainer settings and seeds. Changing the predictor or dataset contents in place does not change the ID. Repeating a run can replace its files. Use separate data roots to preserve comparisons.

Detailed predictions are stored in `data/results/confidence_evaluation/logs/`. The report computes correlations over graph and seed pairs. It skips correlations for constant inputs. The [metric functions](utils/confidence_util/metrics.py) preserve the following conventions for comparability.

- The saved AUC uses the original scores. The console's “Reversed AUC” picks the better orientation using the labels. Treat it as a diagnostic.
- The historical NLL passes labels as the binary cross-entropy input and scores as the target. This differs from standard predictive log loss.
- The original calibration bins exclude scores exactly equal to 1 from the bin sums. The denominator still counts all scores.

## Code map

The [legacy sweeps](experiments/legacy_sweeps.py) preserve earlier exploratory scripts. Some refer to unreleased variants. Use the documented CLI for the supported paths.

| Module | Role |
| --- | --- |
| [`experiments/runner.py`](experiments/runner.py) | Predictor, loss and explainer settings |
| [`explainers/explainer_selector.py`](explainers/explainer_selector.py) | Method registry |
| [`utils/confidence_util/confidence_evaluating.py`](utils/confidence_util/confidence_evaluating.py) | Experiment loop and per-seed reports |
| [`utils/confidence_util/metrics.py`](utils/confidence_util/metrics.py) | AUC, RDD, NLL, Brier score and calibration errors |
| [`utils/confidence_util/reports.py`](utils/confidence_util/reports.py) | Per-seed summaries and graph-level correlations |

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The tests train GraphGCN, reload it and run a confidence-aware explainer on 30 generated graphs. They also verify the historical score definitions and classification accuracy over unequal batch sizes. These checks cover execution and numerical consistency. For benchmark results and the full protocol, see the [paper](https://doi.org/10.1145/3711896.3737010).

## Citation

If you use this work, please cite the paper.

```bibtex
@inproceedings{zhang2025confexplainer,
  title = {{Is Your Explanation Reliable: Confidence-Aware Explanation on Graph Neural Networks}},
  author = {Jiaxing Zhang and Xiaoou Liu and Dongsheng Luo and Hua Wei},
  year = {2025},
  booktitle = {Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.2},
  pages = {3740--3751},
  doi = {10.1145/3711896.3737010},
  url = {https://doi.org/10.1145/3711896.3737010}
}
```

## License

The code is distributed under the [MIT License](LICENSE).
