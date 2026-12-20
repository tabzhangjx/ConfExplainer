"""One-epoch CPU check for the project page. Run from the repository root."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile

PROJECT = "ConfExplainer"
SEEDS = ["7", "17", "27"]


def prepare(root):
    """Use the BA-2motifs file from the companion MixupExplainer repository."""
    import hashlib
    import shutil

    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/dataset/ba2motif.pkl")
    if (
        not path.is_file()
        or hashlib.sha256(path.read_bytes()).hexdigest()
        != "1bc52c4ea0bd650261f4a88d9906e091891827c1f0ed0663d84096285c95ad25"
    ):
        raise SystemExit(
            "Pass the original BA-2motif.pkl as the first argument. See the project page."
        )
    (root / "dataset").mkdir()
    shutil.copyfile(path, root / "dataset/ba2motif.pkl")


def main():
    if not Path("run.py").is_file() or not Path("README.md").is_file():
        raise SystemExit(f"Run this script from the {PROJECT} repository root.")
    with tempfile.TemporaryDirectory(prefix="graph-check-") as tmp:
        root = Path(tmp)
        prepare(root)
        env = dict(
            os.environ,
            XAIG_DATA_DIR=tmp,
            XAIG_OUTPUT_DIR=tmp,
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            MPLBACKEND="Agg",
        )

        def run(*args):
            print("python run.py", *args, flush=True)
            subprocess.run([sys.executable, "run.py", *args], env=env, check=True)

        run("train", "--dataset", "ba2motif", "--epochs", "1", "--seed", "42")
        for method in ("PGE", "CONF5PGE"):
            run(
                "explain",
                "--dataset",
                "ba2motif",
                "--explainer",
                method,
                "--epochs",
                "1",
                "--seeds",
                *SEEDS,
            )

        for scores in sorted(root.glob("results/**/scores.json")):
            print("Check scores", scores.relative_to(root), scores.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
