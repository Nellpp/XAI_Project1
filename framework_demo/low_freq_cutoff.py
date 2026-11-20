"""
Does the low-frequency finding of IG -> FFT depend on where "low" ends?

Share of the relevance in bins 0..k (k = 3, 5, 8) for the time and the frequency
model, per run, with a paired Wilcoxon test over the 40 test series.

    python framework_demo/low_freq_cutoff.py   ->  framework_demo/low_freq_cutoff.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RESULTS = Path(__file__).resolve().parents[1] / "results"
RUNS = {"FCN": ["project1_time_vs_frequency"] + [f"project1_time_vs_frequency_seed{s}" for s in range(2027, 2031)],
        "ResNet": ["project1_resnet", "project1_resnet_seed2027", "project1_resnet_seed2028"]}

rows = []
for arch, runs in RUNS.items():
    for run in runs:
        for ds in ("GunPoint", "ECG200"):
            rel = {d: np.load(RESULTS / run / ds / d / "explanations/IG_fft/bin_relevance.npy")
                   for d in ("time", "frequency")}
            for k in (3, 5, 8):
                share = {d: r[:, : k + 1].sum(1) / r.sum(1) for d, r in rel.items()}
                rows.append({"architecture": arch, "run": run, "dataset": ds, "bins": f"0-{k}",
                             "share_time_model": share["time"].mean(),
                             "share_frequency_model": share["frequency"].mean(),
                             "p": wilcoxon(share["time"], share["frequency"]).pvalue})
table = pd.DataFrame(rows)
table.to_csv(Path(__file__).with_name("low_freq_cutoff.csv"), index=False)
summary = table.assign(freq_higher=table.share_frequency_model > table.share_time_model,
                       significant=table.p < 0.05)
print(summary.groupby(["architecture", "dataset", "bins"]).agg(
    time=("share_time_model", "mean"), frequency=("share_frequency_model", "mean"),
    seeds_freq_higher=("freq_higher", "sum"), seeds_p_below_5pct=("significant", "sum"),
    seeds=("run", "size")).round(3).to_string())
