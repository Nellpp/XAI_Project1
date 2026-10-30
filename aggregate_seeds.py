"""
Summarise several runs of the same config that differ only in the seed.

Every seed draws its own split, initialises and trains its own models and
explains its own 40 test series, so the spread across seeds shows how much a
result depends on one particular split and training run.

    python run_project.py --conf configs/project1.yaml --seed 2027
    python run_project.py --conf configs/project1.yaml --seed 2028
    python aggregate_seeds.py results/project1_time_vs_frequency results/project1_time_vs_frequency_seed2027 ...
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
from freqxai.plots import seed_figures  # noqa: E402

KEYS = ["energy_rho", "dAUC_zero", "dAUC_train_mean", "low_freq_share", "sparseness", "complexity"]


def main(dirs: list[Path]) -> None:
    metric_frames, comp_frames, model_frames = [], [], []
    for d in dirs:
        run = d.name
        m = pd.read_csv(d / "metrics_summary.csv")
        cols = ["dataset", "model_domain", "explainer"] + [f"{k}_mean" for k in KEYS if f"{k}_mean" in m]
        metric_frames.append(m[cols].assign(run=run))
        comp_frames.append(pd.read_csv(d / "domain_vs_method.csv").assign(run=run))
        model_frames.append(pd.read_csv(d / "models.csv")[["dataset", "model_domain", "accuracy"]].assign(run=run))

    out = dirs[0].parent / "seeds_summary"
    out.mkdir(exist_ok=True)
    metrics = pd.concat(metric_frames)
    value_cols = [c for c in metrics.columns if c.endswith("_mean")]
    (metrics.groupby(["dataset", "model_domain", "explainer"], sort=False)[value_cols]
     .agg(["mean", "std", "min", "max"]).round(3).to_csv(out / "metrics_across_seeds.csv"))

    comp = pd.concat(comp_frames)
    comp["group"] = comp["kind"]
    per_pair = ~comp["kind"].eq("same model, different path")  # domain rows and test-retest rows
    comp["pair"] = comp["a"].where(per_pair, "all pairs")
    per_run = comp.groupby(["dataset", "group", "pair", "run"], sort=False)["mean_spearman"].mean()
    (per_run.groupby(["dataset", "group", "pair"], sort=False)
     .agg(["mean", "std", "min", "max"]).round(3).to_csv(out / "domain_vs_method_across_seeds.csv"))

    # a finding counts as robust only if it is Holm-significant in the same direction in every seed
    tests = pd.concat([pd.read_csv(d / "tests.csv").assign(run=d.name) for d in dirs])
    tests["sig_pos"] = tests["significant_holm_5pct"] & (tests["effect_r"] > 0)
    tests["sig_neg"] = tests["significant_holm_5pct"] & (tests["effect_r"] < 0)
    (tests.groupby(["dataset", "test", "a", "b"], sort=False)
     .agg(effect_r_mean=("effect_r", "mean"), effect_r_min=("effect_r", "min"), effect_r_max=("effect_r", "max"),
          p_holm_max=("p_holm", "max"), seeds_sig_pos=("sig_pos", "sum"), seeds_sig_neg=("sig_neg", "sum"),
          seeds=("run", "nunique"))
     .round(3).to_csv(out / "tests_across_seeds.csv"))

    models = pd.concat(model_frames)
    (models.groupby(["dataset", "model_domain"], sort=False)["accuracy"]
     .agg(["mean", "std", "min", "max"]).round(3).to_csv(out / "accuracy_across_seeds.csv"))
    seed_figures(out, metrics, comp)
    print(f"{len(dirs)} runs summarised in {out}")


if __name__ == "__main__":
    main([Path(p) for p in sys.argv[1:]])
