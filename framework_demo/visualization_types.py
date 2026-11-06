"""All five XAI4TSC overlay styles for one GunPoint test series, to pick one.

python framework_demo/visualization_types.py results/project1_time_vs_frequency framework_demo/visualization_types.png
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from xai4tsc.utils.plot import add_relevance

res = Path(sys.argv[1]) / "GunPoint"
out = Path(sys.argv[2])
i = 0
x = np.load(res / "time/splits/test_data.npy")[i, 0]
mag = np.abs(np.fft.rfft(x, norm="ortho"))
rows = {
    "IG, time model (time domain)": (
        x,
        pd.read_csv(res / "time/explanations/IG_time/explanation.csv").iloc[i, 2:].to_numpy(float),
    ),
    "IG â†’ FFT, time model": (
        mag,
        pd.read_csv(res / "time/explanations/IG_fft/explanation.csv").iloc[i, 2:].to_numpy(float),
    ),
    "IG, frequency model": (
        mag,
        pd.read_csv(res / "frequency/explanations/IG_spec/explanation.csv").iloc[i, 2:].to_numpy(float),
    ),
}
types = ["points", "background", "intensity", "graph", "bar"]
fig, axes = plt.subplots(len(types), len(rows), figsize=(15, 13))
for c, (name, (sig, rel)) in enumerate(rows.items()):
    r_ = rel / np.abs(rel).max()
    cmap = (
        "bwr"
        if r_.min() < 0
        else plt.matplotlib.colors.LinearSegmentedColormap.from_list("wr", ["#ffffff", "#ff0000"])
    )
    for r, t in enumerate(types):
        ax = axes[r, c]
        ax.plot(sig, color="black", lw=1.2, zorder=2)
        add_relevance(ax, sig, r_ * (sig.max() if t == "graph" else 1), rel_type=t, cmap=cmap)
        ax.set_title(f"{t} Â· {name}", fontsize=9)
fig.tight_layout()
fig.savefig(out, dpi=110)
print(out)
