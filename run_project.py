"""
Run Project 1 end to end.

    python run_project.py --conf configs/project1.yaml
"""

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent / "src"))

from freqxai.pipeline import run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conf", type=Path, default=Path("configs/project1.yaml"))
    args = parser.parse_args()
    with open(args.conf, encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    run(config, args.conf)


if __name__ == "__main__":
    main()
