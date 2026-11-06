"""
How many FreqRISE masks are enough? Test-retest agreement vs. number of mask batches.

FreqRISE averages model outputs over random frequency masks, so its relevance is a
Monte-Carlo estimate. Running it twice with different mask seeds on the same model
and test series shows how much of an explanation is estimator noise. This script
does that for the trained models of one run and several mask budgets.

    python framework_demo/freqrise_convergence.py results/project1_time_vs_frequency GunPoint time
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from xai4tsc import FCN, generate_explanation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from freqxai.analysis import spearman_per_sample  # noqa: E402
from freqxai.interfaces import as_input  # noqa: E402
from freqxai.transforms import bin_relevance  # noqa: E402

BUDGETS = (200, 500, 1000)
SEEDS = (0xDEADBEEF, 12345)


def load(run: Path, dataset: str, domain: str) -> torch.nn.Module:
    ckpt = next((run / dataset / domain).glob("FCN_epoch_*.pt"))
    conf = json.loads(ckpt.with_name(ckpt.stem + "_config.json").read_text())
    model = FCN(**conf["init_params"])
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return model.eval()


def main(run: Path, dataset: str, domain: str) -> None:
    x = np.load(run / dataset / "time/splits/test_data.npy")
    model = as_input(load(run, dataset, domain), domain, "time", x.shape[-1])
    rows = []
    for budget in BUDGETS:
        rels, t0 = [], time.time()
        for seed in SEEDS:
            exp = generate_explanation(
                method="freqrise", model=model, data=x, labels=np.zeros(len(x), dtype=int),
                params={"domain": "fft", "num_batches": budget, "batch_size": 10,
                        "num_cells": 16, "probability_of_keep": 0.5, "seed": seed},
                indices=list(range(len(x))), device="cpu", data_domain="time",
            )
            rels.append(bin_relevance(exp.exp_values, stacked_reim=False))
        rho = spearman_per_sample(*rels)
        rows.append({"dataset": dataset, "model": domain, "num_batches": budget,
                     "retest_rho_mean": float(np.nanmean(rho)), "retest_rho_min": float(np.nanmin(rho)),
                     "seconds_per_run": round((time.time() - t0) / len(SEEDS), 1)})
        print(rows[-1], flush=True)
    out = run / "freqrise_convergence.csv"
    import pandas as pd

    df = pd.DataFrame(rows)
    if out.exists():
        old = pd.read_csv(out)
        df = pd.concat([old[~((old.dataset == dataset) & (old.model == domain))], df])
    df.to_csv(out, index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
