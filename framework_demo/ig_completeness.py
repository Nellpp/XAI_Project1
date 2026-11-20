"""
Integrated Gradients check on the saved seed-2026 checkpoints (IG on the spectrum).

* Is the saved explanation the plain Captum IG with 64 steps?
* Completeness: |sum of attributions - (f(x) - f(0))| relative to |f(x) - f(0)|.
* Does the ranking change with 256 instead of 64 steps?

    python framework_demo/ig_completeness.py   ->  framework_demo/ig_completeness.csv
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from captum.attr import IntegratedGradients
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from xai4tsc.models import MODELS  # noqa: E402

from freqxai.interfaces import as_input  # noqa: E402
from freqxai.transforms import to_frequency  # noqa: E402

RUN = REPO / "results" / "project1_time_vs_frequency"
rows = []
for ds in ("GunPoint", "ECG200"):
    x = np.load(RUN / ds / "time/splits/test_data.npy").astype(np.float32)
    xf = torch.from_numpy(to_frequency(x))
    for dom in ("time", "frequency"):
        ckpt = next((RUN / ds / dom).glob("*_epoch_*.pt"))
        conf = json.loads(ckpt.with_name(ckpt.stem + "_config.json").read_text())
        model = MODELS[conf["model"].lower()](**conf["init_params"])
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        model = as_input(model.eval(), dom, "frequency", x.shape[-1])
        exp_dir = RUN / ds / dom / "explanations" / "IG_spec"
        tgt = torch.from_numpy(np.load(exp_dir / "explained_targets.npy")).long()
        saved = np.load(exp_dir / "exp_values.npy")
        with torch.no_grad():
            out = model(xf)
            gap = (out.gather(1, tgt[:, None]) - model(torch.zeros_like(xf)).gather(1, tgt[:, None])).squeeze()
        ig = IntegratedGradients(model)
        att, rel_err = {}, {}
        for n in (64, 256):
            a, delta = ig.attribute(xf, target=tgt, n_steps=n, return_convergence_delta=True)
            att[n] = a.detach().numpy()
            rel_err[n] = np.median(delta.abs().numpy() / (gap.abs().numpy() + 1e-9))
        rank = np.mean([spearmanr(np.abs(p).ravel(), np.abs(q).ravel()).statistic
                        for p, q in zip(att[64], att[256], strict=True)])
        rows.append({"dataset": ds, "model_domain": dom,
                     "output_is_probability": bool(torch.allclose(out.sum(1), torch.ones(len(out)), atol=1e-4)),
                     "saved_vs_captum64_max_rel_diff": float(np.abs(saved - att[64]).max() / np.abs(saved).max()),
                     "completeness_rel_error_median_64": float(rel_err[64]),
                     "completeness_rel_error_median_256": float(rel_err[256]),
                     "rank_corr_64_vs_256": float(rank)})
table = pd.DataFrame(rows)
table.to_csv(Path(__file__).with_name("ig_completeness.csv"), index=False)
print(table.round(5).to_string(index=False))
