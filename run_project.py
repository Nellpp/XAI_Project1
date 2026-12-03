"""
Run Project 1 end to end.

    python run_project.py --conf configs/project1.yaml
    python run_project.py --conf configs/project1.yaml --seed 2027   # robustness run
"""

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent / "src"))

from freqxai.pipeline import run  # noqa: E402


def main() -> None:
    """CLI: read the config (optionally override ``seed``) and run the whole pipeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conf", type=Path, default=Path("configs/project1.yaml"))
    parser.add_argument("--seed", type=int, default=None,
                        help="override the config seed; results go to <experiment>_seed<seed>")
    args = parser.parse_args()
    with open(args.conf, encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if args.seed is not None:
        config["seed"] = args.seed
        config["experiment_name"] = f"{config['experiment_name']}_seed{args.seed}"
    run(config, args.conf)


if __name__ == "__main__":
    main()
