"""
Why is FreqRISE noisy on some models? How much do random frequency masks move them?

FreqRISE estimates relevance from the model's output under random masks over the
rFFT bins. If the output hardly changes under such masks, the estimate is mostly
noise. This script measures, per trained model of a run, the spread of the
predicted-class probability over 50 random half-masks, and relates it to the
FreqRISE test-retest agreement of the same test series.

    python framework_demo/mask_sensitivity.py results/project1_time_vs_frequency
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from xai4tsc.models import MODELS
from xai4tsc.models.base import predict_probs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from freqxai.interfaces import as_input  # noqa: E402

N_MASKS, KEEP = 50, 0.5


def main(run: Path) -> None:
    per_sample = pd.read_csv(run / "metrics_per_sample.csv")
    rows = []
    for ds_dir in sorted(p for p in run.iterdir() if (p / "class_names.json").exists()):
        x = np.load(ds_dir / "time/splits/test_data.npy").astype(np.float32)
        spec = np.fft.rfft(x, axis=-1, norm="ortho")
        for domain in ("time", "frequency"):
            ckpt = next((ds_dir / domain).glob("*_epoch_*.pt"))
            conf = json.loads(ckpt.with_name(ckpt.stem + "_config.json").read_text())
            model = MODELS[conf["model"].lower()](**conf["init_params"])
            model.load_state_dict(torch.load(ckpt, map_location="cpu"))
            model = as_input(model.eval(), domain, "time", x.shape[-1])
            pred = predict_probs(model, x).argmax(axis=1)
            rng = np.random.default_rng(0)
            outs = np.array([
                predict_probs(model, np.fft.irfft(spec * (rng.random(spec.shape) < KEEP), n=x.shape[-1],
                                                  axis=-1, norm="ortho").astype(np.float32))[np.arange(len(x)), pred]
                for _ in range(N_MASKS)
            ])
            spread = outs.std(axis=0)
            sel = per_sample[(per_sample.dataset == ds_dir.name) & (per_sample.model_domain == domain)
                             & (per_sample.explainer == "FreqRISE")]
            if "test_index" in sel:  # rows are in test order anyway; older runs lack the column
                sel = sel.sort_values("test_index")
            retest = sel["retest_rho"].to_numpy()
            insensitive = spread < 0.01
            rows.append({
                "dataset": ds_dir.name, "model": domain,
                "mean_spread_of_p_under_masks": spread.mean(),
                "share_insensitive_series (spread < 0.01)": insensitive.mean(),
                "freqrise_retest_rho_insensitive": np.nanmean(retest[insensitive]) if insensitive.any() else np.nan,
                "freqrise_retest_rho_sensitive": np.nanmean(retest[~insensitive]) if (~insensitive).any() else np.nan,
            })
    out = pd.DataFrame(rows).round(3)
    out.to_csv(run / "freqrise_mask_sensitivity.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
