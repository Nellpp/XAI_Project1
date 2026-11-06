"""
Cross-check run_project.py against the XAI4TSC experiment runner on identical models.

For every dataset and domain of a finished run this writes a runner config that
loads the checkpoint trained by run_project.py (no retraining), the same test split
and the same explainer settings, lets the runner explain and score it, and then
compares the runner's raw explanations and metric scores with ours.

    python framework_demo/runner_checkpoint_check.py results/project1_time_vs_frequency

Writes results/runner/checkpoint_check/{configs/*.yaml, <experiment>/..., check.csv}.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
FREQRISE_SEED = 0xDEADBEEF  # FreqRISE's default mask seed, which run_project.py uses

EXPLAINERS = {
    "time": {  # runner explainer entry -> (our path id, our input)
        "FREQUENCY-Integrated_Gradients": (
            "IG_fft",
            {
                "method": "Frequency",
                "base": {"method": "Integrated_Gradients", "n_steps": 64},
                "transform": {"name": "rfft", "params": {}},
            },
        ),
        "FreqRISE": (
            "FreqRISE",
            {
                "method": "FreqRISE",
                "domain": "fft",
                "num_batches": 200,
                "batch_size": 10,
                "num_cells": 16,
                "probability_of_keep": 0.5,
                "seed": FREQRISE_SEED,
            },
        ),
    },
    "frequency": {
        "Integrated_Gradients": ("IG_spec", {"method": "Integrated_Gradients", "n_steps": 64}),
        "Occlusion": (
            "Occlusion_spec",
            {"method": "Occlusion", "window_shape": [2, 3], "strides": 1, "baseline": 0},
        ),
    },
}
METRICS = {"time": ["Sparseness", "Complexity", "Frequency Perturbation"], "frequency": ["Sparseness"]}


def write_config(run: Path, dataset: str, domain: str, out: Path) -> Path:
    ckpt = next((run / dataset / domain).glob("FCN_epoch_*.pt"))
    name = f"check_{dataset}_{domain}"
    metrics = [
        {
            "metric": m,
            **({"metric_class_params": {"features_in_step": 2}} if m == "Frequency Perturbation" else {}),
        }
        for m in METRICS[domain]
    ]
    conf = {
        "experiment_name": name,
        "results_rel_path": os.path.relpath(out, ROOT / "XAI4TSC"),
        "cache_path": "./cache/",
        "general": {"reproducible": True, "seed": 2026, "device": "cpu"},
        "data_config": {
            "default_settings": {"is_presplit": True, "data_domain": domain},
            "datasets": [
                {
                    "dataset": dataset,
                    "path": os.path.relpath(run / dataset / domain / "splits", ROOT / "XAI4TSC"),
                }
            ],
        },
        "train_config": {
            "models": [
                {"model": "FCN", "train": False, "model_ckpt_path": os.path.relpath(ckpt, ROOT / "XAI4TSC")}
            ]
        },
        "explanation_config": {
            "default_settings": {"target": "predicted", "samples": {"type": "all"}, "save_exp_values": True},
            "explainers": [e for _, e in EXPLAINERS[domain].values()],
        },
        "evaluation_config": {
            "default_settings": {
                "metric_class_params": {
                    "normalise": True,
                    "abs": True,
                    "disable_warnings": True,
                    "return_aggregate": True,
                }
            },
            "metrics": metrics,
        },
    }
    path = out / "configs" / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(conf, sort_keys=False), encoding="utf-8")
    return path


def runner_definition(run: Path, dataset: str, pid: str) -> float:
    """
    Our Frequency Perturbation recomputed the way the runner scores it.

    The runner passes the true test labels to the metric and aggregates the
    returned curves by their mean, i.e. 1 - mean(curve points). run_project.py
    scores against the explained (= predicted) class and takes the area over the
    curve. Recomputing our explanation under the runner's definition must give the
    runner's number if both use the same model and explanation.
    """
    import json

    import torch
    from xai4tsc import FCN
    from xai4tsc.evaluation.frequency_evaluate import _perturbation_curve, _zero_replacement
    from xai4tsc.utils.fourier_transforms import RFFTransform

    ds = run / dataset
    x = np.load(ds / "time/splits/test_data.npy").astype(np.float32)
    classes = json.loads((ds / "class_names.json").read_text())
    y = np.array(
        [classes.index(d["label"]) for d in json.loads((ds / "time/splits/test_labels.json").read_text())]
    )
    ckpt = next((ds / "time").glob("FCN_epoch_*.pt"))
    model = FCN(**json.loads(ckpt.with_name(ckpt.stem + "_config.json").read_text())["init_params"])
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    curves = np.array(
        _perturbation_curve(
            model.eval(),
            x,
            y,
            np.load(ds / "time/explanations" / pid / "exp_values.npy"),
            RFFTransform(),
            features_in_step=2,
            perturb_func=_zero_replacement(0.0),
            return_aoc=False,
        )
    )
    return float(curves.mean())


def compare(run: Path, dataset: str, domain: str, out: Path) -> list[dict]:
    res = out / f"check_{dataset}_{domain}" / dataset / "FCN"
    ours = pd.read_csv(run / "metrics_summary.csv")
    runner = (
        pd.read_csv(res / "metrics.csv")
        if (res / "metrics.csv").exists()
        else pd.read_csv(next(res.glob("*_metrics.csv")))
    )
    rows = []
    for rname, (pid, _) in EXPLAINERS[domain].items():
        ev = next((res / "explanations").glob(f"*{rname}*/**/exp_values*.npy"), None)
        mine = np.load(run / dataset / domain / "explanations" / pid / "exp_values.npy")
        if ev is not None:
            theirs = np.load(ev)
            same_shape = theirs.shape == mine.shape
            diff = float(np.max(np.abs(np.abs(theirs) - np.abs(mine)))) if same_shape else float("nan")
            rows.append(
                {
                    "dataset": dataset,
                    "model": domain,
                    "path": pid,
                    "check": "max |difference| of raw relevance",
                    "runner": diff,
                    "run_project": 0.0,
                }
            )
        o = ours[(ours.dataset == dataset) & (ours.model_domain == domain) & (ours.explainer == pid)]
        for _, r in runner[(runner.explainer == rname) & (runner.status == "ok")].iterrows():
            col = {
                "Sparseness": "sparseness_mean",
                "Complexity": "complexity_mean",
                "Frequency Perturbation": "xai4tsc_freq_perturbation_aoc_mean",
            }[r.metric]
            if r.metric == "Frequency Perturbation":
                # same quantity under the runner's definition (see runner_definition)
                rows.append(
                    {
                        "dataset": dataset,
                        "model": domain,
                        "path": pid,
                        "check": "Frequency Perturbation (runner definition: true label, mean of curve)",
                        "runner": float(r.score),
                        "run_project": runner_definition(run, dataset, pid),
                    }
                )
                continue
            rows.append(
                {
                    "dataset": dataset,
                    "model": domain,
                    "path": pid,
                    "check": r.metric,
                    "runner": float(r.score),
                    "run_project": float(o[col].iloc[0]),
                }
            )
    return rows


def main(run: Path, compare_only: bool) -> None:
    out = ROOT / "results" / "runner" / "checkpoint_check"
    env = {**os.environ, "PYTHONUTF8": "1"}
    rows = []
    for dataset in sorted(p.name for p in run.iterdir() if (p / "class_names.json").exists()):
        for domain in ("time", "frequency"):
            if not compare_only:
                conf = write_config(run, dataset, domain, out)
                log = out / f"check_{dataset}_{domain}.log"
                with open(log, "w", encoding="utf-8") as fh:
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "experiment_runner",
                            "--conf",
                            os.path.relpath(conf, ROOT / "XAI4TSC"),
                        ],
                        cwd=ROOT / "XAI4TSC",
                        env=env,
                        stdout=fh,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
            rows += compare(run, dataset, domain, out)
            print(pd.DataFrame(rows[-6:]).to_string(index=False), flush=True)
    pd.DataFrame(rows).round(6).to_csv(out / "check.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), "--compare-only" in sys.argv)
