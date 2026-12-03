"""
Control for training noise: how much do explanations differ between two models
trained on the SAME domain that differ only in their initialisation seed?

The domain effect compares a time model with a frequency model. Two models of the
same domain trained with another seed also differ, so a low cross-domain agreement
only shows a domain effect if it is lower than this same-domain agreement.

For every finished run (``results/<experiment>``) and dataset this script
  * rebuilds the identical split (checked against the saved one),
  * trains one more time model and one more frequency model with a new init seed,
  * explains them with the same paths and the same explainer seeds (so FreqRISE
    uses the same masks and only the model differs),
  * compares the per-bin relevance with the saved one of the original model.

Output per run: ``<run>/model_variance.csv`` (per test series) and
``<run>/model_variance_tests.csv`` (paired Wilcoxon, cross-domain vs. same-domain,
Holm per dataset). Usage::

    python model_variance.py results/project1_time_vs_frequency [more runs ...]
"""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import wilcoxon
from xai4tsc import derive_seed

sys.path.insert(0, str(Path(__file__).parent / "src"))

from freqxai import analysis  # noqa: E402
from freqxai.pipeline import _explain, _limit_dataloader_workers, _prepare_data, _train  # noqa: E402
from freqxai.transforms import bin_relevance  # noqa: E402

PATHS = ["IG_fft", "FreqRISE", "IG_spec", "Occlusion_spec"]  # the diagram paths
logger = logging.getLogger("freqxai")


def run_one(run: Path) -> pd.DataFrame:
    """Train a second model per domain (other initialisation, same split) for one run and
    return its per-series Spearman rho with the original model's explanations, per path."""
    config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    _limit_dataloader_workers(config.get("dataloader_workers", 0))
    paths = {c["id"]: c for c in config["explain"]["paths"]}
    rows = []
    for ds_conf in config["datasets"]:
        name = ds_conf["name"]
        seed = derive_seed(config["seed"], name)  # as in pipeline.run_dataset
        with tempfile.TemporaryDirectory() as tmp:
            data = _prepare_data(name, config, Path(tmp), seed)
        saved = np.load(run / name / "time" / "splits" / "test_data.npy")
        if not np.array_equal(saved, data["test"]["time"][0]):
            raise RuntimeError(f"{run}/{name}: rebuilt split differs from the saved one")
        y_te = data["test"]["time"][1]
        for domain in ("time", "frequency"):
            out = run / name / "replicate" / domain
            model, results = _train(domain, data, config, out, derive_seed(seed, "replicate"))
            logger.info("%s %s/%s replicate: accuracy %s", run.name, name, domain, results["accuracy"])
            for pid in PATHS:
                exp = _explain(model, domain, paths[pid], data, config, out / "explanations" / pid, seed)
                rel = bin_relevance(exp.exp_values, stacked_reim=(paths[pid]["input"] == "spectrum"))
                np.save(out / "explanations" / pid / "bin_relevance.npy", rel)
                orig = np.load(run / name / domain / "explanations" / pid / "bin_relevance.npy")
                rho = analysis.spearman_per_sample(orig, rel)
                same_class = np.load(run / name / domain / "explanations" / pid / "explained_targets.npy") \
                    == exp.explained_targets
                rows += [{"run": run.name, "dataset": name, "model_domain": domain, "path": pid,
                          "test_index": i, "rho_same_domain_other_init": float(rho[i]),
                          "same_explained_class": bool(same_class[i]),
                          "replicate_correct": bool(exp.explained_targets[i] == y_te[i]),
                          "replicate_accuracy": float(results["accuracy"])}
                         for i in range(len(rho))]
    return pd.DataFrame(rows)


def tests(run: Path, mv: pd.DataFrame) -> pd.DataFrame:
    """Per path: cross-domain rho vs. the mean same-domain rho of the two domains."""
    cross = pd.read_csv(run / "agreement_per_sample.csv")
    same = mv.groupby(["dataset", "path", "test_index"]).rho_same_domain_other_init.mean().reset_index()
    out = []
    for ds, df in same.groupby("dataset"):
        rows = []
        for pid in PATHS:
            s = df[df.path == pid].sort_values("test_index")
            c = cross[(cross.dataset == ds) & (cross.path == pid)].sort_values("test_index")
            x, y = c.rho_time_vs_freq.to_numpy(float), s.rho_same_domain_other_init.to_numpy(float)
            keep = ~(np.isnan(x) | np.isnan(y))
            x, y = x[keep], y[keep]
            p = wilcoxon(x, y).pvalue if np.any(x != y) else 1.0
            rows.append({"dataset": ds, "path": pid, "n": len(x),
                         "rho_cross_domain": x.mean(), "rho_same_domain_other_init": y.mean(),
                         "effect_r": analysis._rank_biserial(x - y), "p": p})
        t = pd.DataFrame(rows)
        t["p_holm"] = analysis._holm(t.p.to_numpy())
        t["cross_lower_significant"] = (t.p_holm < 0.05) & (t.effect_r < 0)
        out.append(t)
    return pd.concat(out).round(4)


def summarise(runs: list[Path], out: Path) -> pd.DataFrame:
    """Across seeds: mean rho per path and in how many seeds cross < same-domain."""
    t = pd.concat([pd.read_csv(r / "model_variance_tests.csv").assign(run=r.name) for r in runs],
                  ignore_index=True)
    t["gap"] = t.rho_cross_domain - t.rho_same_domain_other_init  # < 0: domain effect beyond init noise
    s = t.groupby(["dataset", "path"], sort=False).agg(
        seeds=("run", "size"),
        rho_cross_domain=("rho_cross_domain", "mean"),
        rho_same_domain_other_init=("rho_same_domain_other_init", "mean"),
        largest_gap=("gap", "max"),
        seeds_gap_negative=("gap", lambda g: int((g < 0).sum())),
        seeds_cross_lower_holm=("cross_lower_significant", "sum"),
    ).reset_index().round(3)
    out.mkdir(parents=True, exist_ok=True)
    s.to_csv(out / "model_variance_across_seeds.csv", index=False)
    return s


def main() -> None:
    """CLI: run the replicate control for every given run, or with ``--summary`` only summarise existing results across seeds."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--summary", type=Path, default=None,
                        help="only aggregate existing results of the given runs into this folder")
    args = parser.parse_args()
    if args.summary:
        print(summarise(args.runs, args.summary).to_string(index=False))
        return
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for run in args.runs:
        mv = run_one(run)
        mv.to_csv(run / "model_variance.csv", index=False)
        t = tests(run, mv)
        t.to_csv(run / "model_variance_tests.csv", index=False)
        print(run.name)
        print(t.to_string(index=False))


if __name__ == "__main__":
    main()
