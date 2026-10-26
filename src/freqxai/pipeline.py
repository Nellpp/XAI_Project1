"""
End-to-end pipeline for Project 1, built on the XAI4TSC package API.

Per dataset:
  1. load the UCR series, split once, save the splits (time) and their rFFT
     version (frequency) - both models see exactly the same samples
  2. train and test an FCN on each domain
  3. explain both models in the frequency domain (and the time model in time)
  4. reduce every explanation to one relevance per rFFT bin and score it
     (XAI4TSC metrics, MoRF deletion, agreement between explanations)
Everything lands under ``results/<experiment>/`` together with a copy of the
config and a log file.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xai4tsc
from xai4tsc import FCN, Domain, derive_seed, evaluate, generate_explanation, load_dataset
from xai4tsc.data import class_names
from xai4tsc.models.base import predict_probs
from xai4tsc.xai.explain import plot_exp

from . import analysis, plots
from .transforms import bin_relevance, check_roundtrip, to_frequency

logger = logging.getLogger("freqxai")

MODELS = {"FCN": FCN}


def _limit_dataloader_workers(n: int) -> None:
    """
    Cap the DataLoader workers XAI4TSC's ModelBase starts (evaluate_model uses 4).

    Worker processes need OS semaphores, which some Windows setups refuse
    ("WinError 5"); with tiny UCR sets the main process is fast enough anyway.
    """
    import xai4tsc.models.base as model_base

    original = model_base.DataLoader

    def loader(*args: object, **kwargs: object) -> object:
        kwargs["num_workers"] = min(kwargs.get("num_workers", 0), n)
        return original(*args, **kwargs)

    model_base.DataLoader = loader


def run(config: dict, config_path: Path) -> Path:
    """Run the whole experiment described by *config* and return the result dir."""
    out = Path(config["results_dir"]) / config["experiment_name"]
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(config_path, out / "config.yaml")
    xai4tsc.enable_logging(out)  # console + <out>/xai4tsc.log
    logging.getLogger("freqxai").setLevel(logging.INFO)
    logging.getLogger("freqxai").addHandler(logging.FileHandler(out / "freqxai.log"))
    logger.info("xai4tsc %s, torch %s", xai4tsc.__version__, torch.__version__)
    _limit_dataloader_workers(config.get("dataloader_workers", 0))

    model_rows, metric_rows, agreement_rows = [], [], []
    for ds_conf in config["datasets"]:
        name = ds_conf["name"]
        rows = run_dataset(name, config, out / name)
        model_rows += rows["models"]
        metric_rows += rows["metrics"]
        agreement_rows += rows["agreement"]

    pd.DataFrame(model_rows).to_csv(out / "models.csv", index=False)
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(out / "metrics_per_sample.csv", index=False)
    summary = (
        metrics.groupby(["dataset", "model_domain", "explainer"], sort=False)
        .agg(["mean", "std"])
        .round(4)
    )
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.reset_index().to_csv(out / "metrics_summary.csv", index=False)
    pd.DataFrame(agreement_rows).to_csv(out / "agreement.csv", index=False)
    analysis.paired_tests(metrics).to_csv(out / "tests.csv", index=False)
    plots.summary_figures(out, metrics, pd.DataFrame(model_rows))
    logger.info("Done. Results in %s", out.resolve())
    return out


def _prepare_data(name: str, config: dict, out: Path, seed: int) -> dict:
    """Load and split once, then derive the frequency version of every split."""
    ds = load_dataset(name, cache_dir=config.get("cache_dir"))
    split = config["split"]
    splits, encoder = ds.split(
        train_split=split["train_split"],
        val_split=split["val_split"],
        random_state=derive_seed(seed, "split"),
        stratify=split.get("stratify", True),
    )
    ds.save_splits(out / "time")
    (x_tr, y_tr, _), (x_te, y_te, _), (x_va, y_va, _) = splits
    err = max(check_roundtrip(x) for x in (x_tr, x_te, x_va))
    logger.info("%s: rFFT round-trip error %.2e (lossless transform)", name, err)

    freq_dir = out / "frequency" / "splits"
    freq_dir.mkdir(parents=True, exist_ok=True)
    data = {"encoder": encoder, "length": x_tr.shape[-1]}
    for part, x, y in (("train", x_tr, y_tr), ("test", x_te, y_te), ("val", x_va, y_va)):
        xf = to_frequency(x)
        np.save(freq_dir / f"{part}_data.npy", xf)
        shutil.copy(out / "time" / "splits" / f"{part}_labels.json", freq_dir)
        data[part] = {"time": (x, y), "frequency": (xf, y)}
    logger.info(
        "%s: train/val/test = %d/%d/%d, T=%d, F=%d, classes=%s",
        name, len(x_tr), len(x_va), len(x_te), x_tr.shape[-1], xf.shape[-1],
        class_names(encoder),
    )
    return data


def _train(domain: str, data: dict, config: dict, out: Path, seed: int) -> tuple:
    """Train one model on *domain* data and score it on the test split."""
    x_tr, y_tr = data["train"][domain]
    x_va, y_va = data["val"][domain]
    x_te, y_te = data["test"][domain]
    torch.manual_seed(derive_seed(seed, "model", domain))
    model_conf = config["model"]
    model = MODELS[model_conf["name"]](
        in_channels=x_tr.shape[1],
        num_classes=len(data["encoder"].classes_),
        **model_conf.get("init_params", {}),
    ).configure(device=config["device"], save_path=out)
    model.train_model(x_tr, y_tr, **config["train"], data_val=x_va, labels_val=y_va)
    results = model.evaluate_model(
        x_te, y_te, batchsize=config["train"]["batchsize"], save_path=out,
        class_names=class_names(data["encoder"]),
    )
    model.eval()
    return model, results


def _explain(
    model: torch.nn.Module, domain: str, conf: dict, data: dict, config: dict,
    out: Path, seed: int,
) -> xai4tsc.Explanation:
    """Run one XAI4TSC explainer on all test samples and save values + plots."""
    x_te, y_te = data["test"][domain]
    torch.manual_seed(derive_seed(seed, "explainer", domain, conf["id"]))
    exp = generate_explanation(
        method=conf["method"],
        model=model,
        data=x_te,
        labels=y_te,
        params=conf.get("params", {}),
        encoder=data["encoder"],
        indices=list(range(len(x_te))),
        device=config["device"],
        data_domain=domain,
    )
    exp_dir = out / "explanations" / conf["id"]
    exp_dir.mkdir(parents=True, exist_ok=True)
    np.save(exp_dir / "exp_values.npy", exp.exp_values)
    np.save(exp_dir / "explained_targets.npy", exp.explained_targets)
    # The framework plots need a transform for frequency explanations, which a
    # model trained on spectra does not have; those are plotted by plots.py.
    n_plot = config["explain"].get("plot_samples", 0)
    if n_plot and not (domain == "frequency"):
        sub = dataclasses.replace(
            exp,
            exp_values=exp.exp_values[:n_plot],
            data=exp.data[:n_plot],
            labels=exp.labels[:n_plot],
            indices=exp.indices[:n_plot],
            explained_targets=exp.explained_targets[:n_plot],
        )
        plot_exp(sub, save_path=exp_dir / "plots")
    return exp


def _framework_metric(
    metric: str, model: torch.nn.Module, rel: np.ndarray, spectrum_mag: np.ndarray,
    exp: xai4tsc.Explanation, config: dict, seed: int,
) -> np.ndarray:
    """Score harmonised (B, F) relevance with an attribution-only XAI4TSC metric."""
    harmonised = dataclasses.replace(
        exp,
        exp_values=rel[:, None, :].astype(np.float32),
        data=spectrum_mag[:, None, :].astype(np.float32),
        data_domain=Domain.FREQUENCY,
        explanation_domain=Domain.FREQUENCY,
    )
    score = evaluate(
        model=model,
        metric=metric,
        explanation=harmonised,
        data=harmonised.data,
        labels=exp.explained_targets,
        metric_class_params={
            "normalise": True, "abs": True, "disable_warnings": True,
            "display_progressbar": False, "return_aggregate": False,
        },
        device=config["device"],
        seed=seed,
    )
    return np.asarray(score, dtype=float)


def _as_number(value: object) -> object:
    """evaluate_model reports formatted strings ('0.8000'); keep them numeric."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return value


def run_dataset(name: str, config: dict, out: Path) -> dict:
    """Run steps 1-4 for one dataset and return its result rows."""
    seed = derive_seed(config["seed"], name)
    data = _prepare_data(name, config, out, seed)
    length = data["length"]
    x_te_time, y_te = data["test"]["time"]
    spectrum = np.fft.rfft(x_te_time, axis=-1, norm="ortho")  # (B, 1, F) complex
    spectrum_mag = np.abs(spectrum).sum(axis=1)
    eval_conf = config["evaluate"]

    rows = {"models": [], "metrics": [], "agreement": []}
    relevances: dict[str, np.ndarray] = {}
    deletion: dict[str, tuple] = {}
    explanation_store = {}
    for domain, key in (("time", "time_model"), ("frequency", "frequency_model")):
        dom_out = out / domain
        model, results = _train(domain, data, config, dom_out, seed)
        x_te = data["test"][domain][0]
        preds = predict_probs(model, x_te).argmax(axis=1)
        rows["models"].append(
            {
                "dataset": name,
                "model_domain": domain,
                "input_shape": str(tuple(x_te.shape[1:])),
                "best_epoch": model.best_epoch,
                **{k: _as_number(v) for k, v in results.items() if np.isscalar(v)},
            }
        )
        logger.info("%s/%s: test accuracy %s", name, domain, results["accuracy"])
        predict = analysis.make_spectrum_predictor(model, domain, length)
        # Random-order deletion for *this* model: the two models differ in how
        # confident they are, so AUCs are compared relative to this reference.
        steps = eval_conf["deletion"]["bins_per_step"]
        rng = np.random.default_rng(derive_seed(seed, "random_order", domain))
        random_curves = []
        for _ in range(eval_conf["deletion"].get("random_repeats", 10)):
            fr, curves = analysis.deletion_curve(
                predict, spectrum, rng.random(spectrum_mag.shape), preds, steps
            )
            random_curves.append(curves)
        random_curves = np.mean(random_curves, axis=0)
        auc_random = analysis.curve_auc(fr, random_curves)
        deletion[f"{domain[:4]}:RandomOrder"] = (fr, random_curves)
        # Energy order: delete the strongest bins of the *input* first. No model
        # is asked, so an explanation must beat this to show it adds something.
        fr, energy_curves = analysis.deletion_curve(
            predict, spectrum, spectrum_mag**2, preds, steps
        )
        deletion[f"{domain[:4]}:Energy"] = (fr, energy_curves)
        energy_auc = analysis.curve_auc(fr, energy_curves)
        for i in range(len(preds)):
            rows["metrics"].append(
                {
                    "dataset": name,
                    "model_domain": domain,
                    "explainer": "Energy |X|²",
                    "deletion_auc": energy_auc[i],
                    "deletion_auc_minus_random": energy_auc[i] - auc_random[i],
                }
            )

        for conf in config["explain"][key]:
            exp = _explain(model, domain, conf, data, config, dom_out, seed)
            label = f"{domain[:4]}:{conf['id']}"
            explanation_store[label] = exp
            if exp.explanation_domain == Domain.TIME:
                continue  # time-domain explanation only plotted, not compared
            rel = bin_relevance(exp.exp_values, stacked_reim=(domain == "frequency"))
            relevances[label] = rel
            np.save(dom_out / "explanations" / conf["id"] / "bin_relevance.npy", rel)

            targets = exp.explained_targets
            fr, curves = analysis.deletion_curve(predict, spectrum, rel, targets, steps)
            deletion[label] = (fr, curves)
            auc = analysis.curve_auc(fr, curves)
            per_sample = {
                "deletion_auc": auc,
                # < 0: the explanation finds decisive bins faster than chance
                "deletion_auc_minus_random": auc - auc_random,
                "spectral_centroid": analysis.spectral_centroid(rel),
                "low_freq_share_5": analysis.low_frequency_share(rel, 5),
            }
            for metric in eval_conf["framework_metrics"]:
                per_sample[metric.lower()] = _framework_metric(
                    metric, model, rel, spectrum_mag, exp, config,
                    derive_seed(seed, "metric", label, metric),
                )
            if domain == "time" and "frequency_perturbation" in eval_conf:
                fp = evaluate(
                    model=model,
                    metric="Frequency Perturbation",
                    explanation=exp,
                    data=exp.data,
                    labels=targets,
                    metric_class_params={
                        "features_in_step": eval_conf["frequency_perturbation"][
                            "features_in_step"
                        ],
                        "return_aoc_per_sample": True,
                    },
                    device=config["device"],
                )
                per_sample["xai4tsc_freq_perturbation_aoc"] = np.asarray(fp, float)
            for i in range(len(rel)):
                rows["metrics"].append(
                    {
                        "dataset": name,
                        "model_domain": domain,
                        "explainer": conf["id"],
                        **{k: float(v[i]) for k, v in per_sample.items()},
                    }
                )

    # Reference: the input's own power spectrum. If an explanation agrees with
    # it, it may say more about the data than about the model.
    relevances["signal:|X|^2"] = (np.abs(spectrum) ** 2).sum(axis=1)
    names, rho, jac = analysis.agreement_matrix(relevances, eval_conf["top_fraction"])
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            rows["agreement"].append(
                {"dataset": name, "a": a, "b": b, "spearman": rho[i, j], "topk_jaccard": jac[i, j]}
            )

    # Per class: does each model attend to different bands for each class?
    plots.dataset_figures(
        out, name, data, spectrum, relevances, deletion, names, rho, jac,
        explanation_store, y_te,
    )
    with open(out / "class_names.json", "w") as fh:
        json.dump(class_names(data["encoder"]), fh)
    return rows
