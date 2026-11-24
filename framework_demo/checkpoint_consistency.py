"""Re-load every saved checkpoint and check the saved results; also compares the energy
deletion reference with a deviation-from-mean-spectrum reference (train-mean fill)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from xai4tsc.models import MODELS  # noqa: E402
from xai4tsc.models.base import predict_probs  # noqa: E402

from freqxai import analysis  # noqa: E402
from freqxai.interfaces import as_input  # noqa: E402
from freqxai.transforms import NORM, bin_relevance, to_frequency  # noqa: E402

RUNS = ["project1_time_vs_frequency"] + [f"project1_time_vs_frequency_seed{s}" for s in range(2027, 2031)] \
    + ["project1_resnet", "project1_resnet_seed2027", "project1_resnet_seed2028"]
SPEC_PATHS = {"IG_spec", "Occlusion_spec", "IG_spec_mean", "Occlusion_spec_mean"}


def load_model(d: Path):
    ckpt = next(d.glob("*_epoch_*.pt"))
    conf = json.loads(ckpt.with_name(ckpt.stem + "_config.json").read_text())
    m = MODELS[conf["model"].lower()](**conf["init_params"])
    m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return m.eval()


rows, problems = [], []
for run in RUNS:
    rdir = REPO / "results" / run
    cfg = yaml.safe_load((rdir / "config.yaml").read_text(encoding="utf-8"))
    steps = cfg["evaluate"]["deletion"]["bins_per_step"]
    models_csv = pd.read_csv(rdir / "models.csv")
    metrics = pd.read_csv(rdir / "metrics_per_sample.csv")
    for ds in ("GunPoint", "ECG200"):
        dd = rdir / ds
        classes = json.loads((dd / "class_names.json").read_text())
        x = np.load(dd / "time/splits/test_data.npy").astype(np.float32)
        y = np.array([classes.index(e["label"]) for e in json.loads((dd / "time/splits/test_labels.json").read_text())])
        x_tr = np.load(dd / "time/splits/train_data.npy").astype(np.float32)
        spec = np.fft.rfft(x, axis=-1, norm=NORM)
        mean_spec = np.fft.rfft(x_tr, axis=-1, norm=NORM).mean(axis=0, keepdims=True)
        energy = (np.abs(spec) ** 2).sum(axis=1)
        dev_energy = (np.abs(spec - mean_spec) ** 2).sum(axis=1)
        T = x.shape[-1]
        for dom in ("time", "frequency"):
            model = load_model(dd / dom)
            native_in = x if dom == "time" else to_frequency(x)
            p_native = predict_probs(model, native_in)
            pred = p_native.argmax(1)
            acc = (pred == y).mean()
            acc_csv = models_csv[(models_csv.dataset == ds) & (models_csv.model_domain == dom)].accuracy.item()
            # wrapped model: other input space must give the same output
            other = "frequency" if dom == "time" else "time"
            other_in = to_frequency(x) if other == "frequency" else x
            p_wrapped = predict_probs(as_input(model, dom, other, T), other_in)
            wrap_diff = np.abs(p_native - p_wrapped).max()
            # explained targets of every path == predicted class; bin relevance re-derived
            tgt_bad, rel_diff, rho_diff = [], 0.0, 0.0
            for pdir in sorted((dd / dom / "explanations").iterdir()):
                t = np.load(pdir / "explained_targets.npy")
                if not np.array_equal(t, pred):
                    tgt_bad.append(pdir.name)
                if (pdir / "bin_relevance.npy").exists():
                    saved = np.load(pdir / "bin_relevance.npy")
                    rec = bin_relevance(np.load(pdir / "exp_values.npy"), stacked_reim=pdir.name in SPEC_PATHS)
                    rel_diff = max(rel_diff, np.abs(saved - rec).max() / (np.abs(saved).max() + 1e-12))
                    m = metrics[(metrics.dataset == ds) & (metrics.model_domain == dom) & (metrics.explainer == pdir.name)]
                    if len(m) and "energy_rho" in m:
                        mine = np.array([spearmanr(a, b).statistic for a, b in zip(saved, energy, strict=True)])
                        rho_diff = max(rho_diff, np.nanmax(np.abs(mine - m.sort_values("test_index").energy_rho.to_numpy())))
            # deletion reference for train-mean fill: order by deviation from the mean spectrum
            predict = analysis.make_spectrum_predictor(model, dom, T)
            fr, c_energy = analysis.deletion_curve(predict, spec, energy, pred, steps, mean_spec)
            fr, c_dev = analysis.deletion_curve(predict, spec, dev_energy, pred, steps, mean_spec)
            fr_rel = np.load(dd / dom / "explanations/FreqRISE/bin_relevance.npy")
            fr, c_fr = analysis.deletion_curve(predict, spec, fr_rel, np.load(dd / dom / "explanations/FreqRISE/explained_targets.npy"), steps, mean_spec)
            auc_e, auc_d, auc_f = (analysis.curve_auc(fr, c).mean() for c in (c_energy, c_dev, c_fr))
            m_e = metrics[(metrics.dataset == ds) & (metrics.model_domain == dom) & (metrics.explainer == "Energy |X|²")].deletion_auc_train_mean.mean()
            m_f = metrics[(metrics.dataset == ds) & (metrics.model_domain == dom) & (metrics.explainer == "FreqRISE")].deletion_auc_train_mean.mean()
            rows.append(dict(run=run.replace("project1_", ""), ds=ds, dom=dom, acc=acc, acc_csv=acc_csv,
                             wrap_maxdiff=wrap_diff, targets_mismatch=",".join(tgt_bad) or "-",
                             relevance_rel_diff=rel_diff, energy_rho_diff=rho_diff,
                             aucTM_energy=auc_e, aucTM_energy_csv=m_e, aucTM_devEnergy=auc_d,
                             aucTM_FreqRISE=auc_f, aucTM_FreqRISE_csv=m_f))
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
out = pd.DataFrame(rows)
print(out.round(4).to_string(index=False))
out.to_csv(Path(__file__).with_name("checkpoint_consistency.csv"), index=False)
