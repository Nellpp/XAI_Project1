"""
End-to-end pipeline for Project 1, built on the XAI4TSC package API.

Stages (the XAI4TSC "Framework Workflow"), per dataset:
  Prepare   load the UCR series, split once, save the splits (time) and their
            rFFT version (frequency) - both models see exactly the same samples
  Train     the same architecture (FCN by default) on each domain, scored on the test split
  Explain   every explanation path of the config on BOTH models; a model is
            wrapped (interfaces.py) when a path reads the other input space
  Evaluate  per-bin relevance -> deletion test (two replacement operators),
            energy coupling, XAI4TSC metrics
  Compare   same path across training domains vs. same model across paths
Everything lands under ``results/<experiment>/`` together with a copy of the
config and the log files.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xai4tsc
import yaml
from xai4tsc import Domain, derive_seed, evaluate, generate_explanation, load_dataset
from xai4tsc.data import class_names
from xai4tsc.models import MODELS  # the framework's model registry (fcn, resnet, lenet, ...)
from xai4tsc.models.base import predict_probs
from xai4tsc.utils.fourier_transforms import RFFTransform
from xai4tsc.xai.explain import plot_exp

from . import analysis, plots
from .interfaces import as_input
from .transforms import NORM, bin_relevance, check_roundtrip, to_frequency

logger = logging.getLogger("freqxai")

SPACE = {"time": "time", "spectrum": "frequency"}  # path input -> data domain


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
    shutil.copy(config_path, out / "config_source.yaml")  # the file as written, with comments
    with open(out / "config.yaml", "w", encoding="utf-8") as fh:  # what this run actually used
        yaml.safe_dump(config, fh, sort_keys=False, allow_unicode=True)
    xai4tsc.enable_logging(out)  # console + <out>/xai4tsc.log
    logging.getLogger("freqxai").setLevel(logging.INFO)
    handler = logging.FileHandler(out / "freqxai.log", mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S"))
    logging.getLogger("freqxai").addHandler(handler)
    logger.info("xai4tsc %s, torch %s", xai4tsc.__version__, torch.__version__)
    _limit_dataloader_workers(config.get("dataloader_workers", 0))

    model_rows, metric_rows, agreement_rows, comparison_rows, per_sample_rows = [], [], [], [], []
    comparison = {}
    for ds_conf in config["datasets"]:
        name = ds_conf["name"]
        rows = run_dataset(name, config, out / name)
        model_rows += rows["models"]
        metric_rows += rows["metrics"]
        agreement_rows += rows["agreement"]
        comparison_rows += rows["comparison"]
        per_sample_rows += rows["agreement_per_sample"]
        comparison[name] = {"per_sample": rows["per_sample_agreement"]}

    pd.DataFrame(model_rows).to_csv(out / "models.csv", index=False)
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(out / "metrics_per_sample.csv", index=False)
    summary = (
        metrics.drop(columns="test_index")
        .groupby(["dataset", "model_domain", "explainer"], sort=False)
        .agg(["mean", "std"])
        .round(4)
    )
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.reset_index().to_csv(out / "metrics_summary.csv", index=False)
    pd.DataFrame(agreement_rows).to_csv(out / "agreement.csv", index=False)
    pd.DataFrame(per_sample_rows).round(4).to_csv(out / "agreement_per_sample.csv", index=False)
    comparison_df = pd.DataFrame(comparison_rows).round(4)
    comparison_df.to_csv(out / "domain_vs_method.csv", index=False)
    sensitivity = {c["id"] for c in config["explain"]["paths"] if c.get("sensitivity")}
    analysis.paired_tests(metrics, comparison, sensitivity).to_csv(out / "tests.csv", index=False)
    plots.summary_figures(out, metrics, comparison_df)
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
    data = {
        "encoder": encoder,
        "length": x_tr.shape[-1],
        # mean training spectrum: the second replacement value of the deletion test
        "train_mean_spectrum": np.fft.rfft(x_tr, axis=-1, norm=NORM).mean(axis=0, keepdims=True),
    }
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
    model = MODELS[model_conf["name"].lower()](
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


def _randomized_model(domain: str, data: dict, config: dict, seed: int) -> torch.nn.Module:
    """
    The same architecture with fresh random weights, never trained.

    Model-randomisation sanity check (Adebayo et al. 2018): an explanation that
    hardly changes when the trained weights are replaced by random ones describes
    the input, not what the model has learned.
    """
    x_tr = data["train"][domain][0]
    torch.manual_seed(derive_seed(seed, "randomized_model", domain))
    model_conf = config["model"]
    model = MODELS[model_conf["name"].lower()](
        in_channels=x_tr.shape[1],
        num_classes=len(data["encoder"].classes_),
        **model_conf.get("init_params", {}),
    )
    return model.to(config["device"]).eval()  # same device as the trained model


def _explain(
    model: torch.nn.Module, domain: str, conf: dict, data: dict, config: dict,
    exp_dir: Path, seed: int, targets: np.ndarray | None = None,
) -> xai4tsc.Explanation:
    """
    Run one XAI4TSC explainer on all test samples, in the path's input space.

    By default each sample is explained for the model's predicted class. With
    *targets* the given classes are explained instead (used to explain a
    randomised model for the same classes as the trained one).
    """
    space = SPACE[conf["input"]]
    model_in = as_input(model, domain, space, data["length"])
    x_te, y_te = data["test"][space]
    torch.manual_seed(derive_seed(seed, "explainer", domain, conf["id"]))
    exp = generate_explanation(
        method=conf["method"],
        model=model_in,
        data=x_te,
        labels=y_te if targets is None else targets,
        targets="predicted" if targets is None else "label",
        params=_resolve_baselines(conf.get("params", {}), data["train"][space][0]),
        encoder=data["encoder"],
        indices=list(range(len(x_te))),
        device=config["device"],
        data_domain=space,
    )
    exp_dir.mkdir(parents=True, exist_ok=True)
    np.save(exp_dir / "exp_values.npy", exp.exp_values)
    np.save(exp_dir / "explained_targets.npy", exp.explained_targets)
    return exp


def _resolve_baselines(params: dict, x_train: np.ndarray) -> dict:
    """
    Replace the config value "train_mean" of a baseline parameter by the mean
    training input of the path's input space, recursively (a wrapper's base
    explainer takes its own params). IG calls it ``baselines``, Occlusion
    ``baseline``; both pass it on to Captum, which broadcasts a (1, C, L) tensor.
    """
    out = {}
    for key, value in params.items():
        if isinstance(value, dict):
            out[key] = _resolve_baselines(value, x_train)
        elif key in ("baselines", "baseline") and value == "train_mean":
            out[key] = torch.tensor(x_train.mean(axis=0, keepdims=True), dtype=torch.float32)
        else:
            out[key] = value
    return out


def _export_explanation(
    exp: xai4tsc.Explanation, rel: np.ndarray | None, x_time: np.ndarray,
    exp_dir: Path, n_plot: int,
) -> None:
    """
    Write the "Method Explanations [.csv, .png]" outputs of the XAI4TSC workflow.

    Time-domain explanations are exported per time step. Every frequency
    explanation is exported as its per-bin relevance and plotted with XAI4TSC's
    own frequency plot against the input's spectrum |rfft(x)|, so all paths and
    both models are drawn on the same axes.
    """
    if rel is None:  # time-domain explanation
        values, prefix = exp.exp_values[:, 0, :], "t"
        plot = exp
    else:
        values, prefix = rel, "bin"
        plot = dataclasses.replace(
            exp,
            data=x_time,
            exp_values=rel[:, None, :].astype(np.float32),
            data_domain=Domain.TIME,
            explanation_domain=Domain.FREQUENCY,
            transform=RFFTransform(),
        )
    table = pd.DataFrame(values, columns=[f"{prefix}_{i}" for i in range(values.shape[1])])
    table.insert(0, "explained_target", exp.explained_targets)
    table.insert(0, "test_index", exp.indices)
    table.to_csv(exp_dir / "explanation.csv", index=False, float_format="%.6g")
    if n_plot:
        sub = dataclasses.replace(
            plot,
            exp_values=plot.exp_values[:n_plot],
            data=plot.data[:n_plot],
            labels=plot.labels[:n_plot],
            indices=plot.indices[:n_plot],
            explained_targets=plot.explained_targets[:n_plot],
        )
        plot_exp(sub, save_path=exp_dir / "plots")
        shorten_plot_names(exp_dir / "plots")


_PLOT_NAME = re.compile(r"relevance_index_(\d+)_class_(.+?)(_frequency)?_points\.png")


def shorten_plot_names(plot_dir: Path) -> None:
    """XAI4TSC names plots 'relevance_index_0_class_1_frequency_points.png'. Together with
    the result folders that exceeds the 260-character path limit of Windows when the
    submission is unpacked in a deep folder, so rename to 'i0_c1_freq.png'."""
    for f in plot_dir.glob("relevance_index_*.png"):
        m = _PLOT_NAME.fullmatch(f.name)
        if m:
            f.replace(f.with_name(f"i{m[1]}_c{m[2]}{'_freq' if m[3] else ''}.png"))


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


def _person(config: dict, dataset: str, domain: str) -> str:
    """Who owns this dataset/domain pair in the group-work split of the config."""
    for person in ("person_1", "person_2"):
        if config.get("group", {}).get(person, {}).get(domain) == dataset:
            return person.replace("_", " ").title()
    return "unassigned"


def _replacement(op: str, data: dict) -> np.ndarray | complex:
    """Value a deleted rFFT bin is set to in the deletion test."""
    if op == "zero":
        return 0
    if op == "train_mean":
        return data["train_mean_spectrum"]
    raise ValueError(f"Unknown deletion replacement {op!r}")


def run_dataset(name: str, config: dict, out: Path) -> dict:
    """Run Prepare -> Train -> Explain -> Evaluate -> Compare for one dataset."""
    seed = derive_seed(config["seed"], name)
    logger.info("[Prepare] %s", name)
    data = _prepare_data(name, config, out, seed)
    length = data["length"]
    x_te_time, y_te = data["test"]["time"]
    spectrum = np.fft.rfft(x_te_time, axis=-1, norm=NORM)  # (B, 1, F) complex
    spectrum_mag = np.abs(spectrum).sum(axis=1)
    energy = (np.abs(spectrum) ** 2).sum(axis=1)
    eval_conf = config["evaluate"]
    del_conf = eval_conf["deletion"]
    steps = del_conf["bins_per_step"]
    ops = del_conf.get("replacements", ["zero"])
    n_plot = config["explain"].get("plot_samples", 0)

    rows = {"models": [], "metrics": [], "agreement": []}
    relevances: dict[str, np.ndarray] = {}
    deletion: dict[str, tuple] = {}
    explanation_store = {}
    correct = {}
    for domain in ("time", "frequency"):
        dom_out = out / domain
        prefix = domain[:4]
        logger.info("[Train] %s: %s model (%s)", name, domain, _person(config, name, domain))
        model, results = _train(domain, data, config, dom_out, seed)
        preds = predict_probs(model, data["test"][domain][0]).argmax(axis=1)
        correct[domain] = preds == y_te
        rows["models"].append(
            {
                "dataset": name,
                "model_domain": domain,
                "owner": _person(config, name, domain),
                "input_shape": str(tuple(data["test"][domain][0].shape[1:])),
                "best_epoch": model.best_epoch,
                **{k: _as_number(v) for k, v in results.items() if np.isscalar(v)},
            }
        )
        logger.info("%s/%s: test accuracy %s", name, domain, results["accuracy"])
        predict = analysis.make_spectrum_predictor(model, domain, length)
        randomized = _randomized_model(domain, data, config, seed)

        # References per replacement operator: random deletion order (the two
        # models differ in confidence, so AUCs are taken relative to it) and
        # deleting by input energy (an explanation must beat this to add anything)
        auc_random, energy_rows = {}, {}
        for op in ops:
            fill = _replacement(op, data)
            rng = np.random.default_rng(derive_seed(seed, "random_order", domain, op))
            random_curves = np.mean(
                [analysis.deletion_curve(predict, spectrum, rng.random(energy.shape), preds, steps, fill)[1]
                 for _ in range(del_conf.get("random_repeats", 10))],
                axis=0,
            )
            fr, energy_curves = analysis.deletion_curve(predict, spectrum, energy, preds, steps, fill)
            auc_random[op] = analysis.curve_auc(fr, random_curves)
            deletion[f"{prefix}:RandomOrder:{op}"] = (fr, random_curves)
            deletion[f"{prefix}:Energy:{op}"] = (fr, energy_curves)
            e_auc = analysis.curve_auc(fr, energy_curves)
            energy_rows[f"deletion_auc_{op}"] = e_auc
            energy_rows[f"dAUC_{op}"] = e_auc - auc_random[op]
        for i in range(len(preds)):
            rows["metrics"].append({"dataset": name, "model_domain": domain, "explainer": "Energy |X|²",
                                    "test_index": i, **{k: float(v[i]) for k, v in energy_rows.items()}})

        for conf in config["explain"]["paths"]:
            logger.info("[Explain] %s/%s model: %s (%s, %s input)", name, domain, conf["id"],
                        conf.get("output"), conf["input"])
            exp_dir = dom_out / "explanations" / conf["id"]
            exp = _explain(model, domain, conf, data, config, exp_dir, seed)
            label = f"{prefix}:{conf['id']}"
            explanation_store[label] = exp
            if exp.explanation_domain == Domain.TIME:
                # time-domain explanation: exported and plotted, not compared
                _export_explanation(exp, None, x_te_time, exp_dir, n_plot)
                continue
            rel = bin_relevance(exp.exp_values, stacked_reim=(conf["input"] == "spectrum"))
            relevances[label] = rel
            np.save(exp_dir / "bin_relevance.npy", rel)
            _export_explanation(exp, rel, x_te_time, exp_dir, n_plot)

            logger.info("[Evaluate] %s/%s model: %s", name, domain, conf["id"])
            targets = exp.explained_targets
            per_sample = {}
            for op in ops:
                fr, curves = analysis.deletion_curve(predict, spectrum, rel, targets, steps,
                                                     _replacement(op, data))
                deletion[f"{label}:{op}"] = (fr, curves)
                auc = analysis.curve_auc(fr, curves)
                per_sample[f"deletion_auc_{op}"] = auc
                # < 0: the explanation finds decisive bins faster than chance
                per_sample[f"dAUC_{op}"] = auc - auc_random[op]
            retest = config["explain"].get("retest", {}).get(conf["id"])
            if retest:
                # same model, same path, other random seed -> self-agreement ceiling
                conf2 = {**conf, "params": {**conf.get("params", {}), **retest}}
                exp2 = _explain(model, domain, conf2, data, config, exp_dir / "retest", seed)
                rel2 = bin_relevance(exp2.exp_values, stacked_reim=(conf["input"] == "spectrum"))
                per_sample["retest_rho"] = analysis.spearman_per_sample(rel, rel2)
            if config["explain"].get("model_randomization") and conf["id"] != "Random":
                # same path, same classes, but a model with random weights
                exp_r = _explain(randomized, domain, conf, data, config, exp_dir / "randomized", seed,
                                 targets=targets)
                rel_r = bin_relevance(exp_r.exp_values, stacked_reim=(conf["input"] == "spectrum"))
                per_sample["randomization_rho"] = analysis.spearman_per_sample(rel, rel_r)
                per_sample["randomized_energy_rho"] = analysis.spearman_per_sample(rel_r, energy)
            per_sample["energy_rho"] = analysis.spearman_per_sample(rel, energy)
            per_sample["low_freq_share"] = analysis.low_frequency_share(rel, eval_conf.get("low_bins", 5))
            per_sample["spectral_centroid"] = analysis.spectral_centroid(rel)
            for metric in eval_conf["framework_metrics"]:
                per_sample[metric.lower()] = _framework_metric(
                    metric, model, rel, spectrum_mag, exp, config,
                    derive_seed(seed, "metric", label, metric),
                )
            if exp.transform is not None and "frequency_perturbation" in eval_conf:
                # XAI4TSC's frequency pixel-flipping on the time-input explanations
                fp = evaluate(
                    model=as_input(model, domain, "time", length),
                    metric="Frequency Perturbation",
                    explanation=exp,
                    data=exp.data,
                    labels=targets,
                    metric_class_params={
                        "features_in_step": eval_conf["frequency_perturbation"]["features_in_step"],
                        "return_aoc_per_sample": True,
                    },
                    device=config["device"],
                )
                per_sample["xai4tsc_freq_perturbation_aoc"] = np.asarray(fp, float)
            for i in range(len(rel)):
                rows["metrics"].append(
                    {"dataset": name, "model_domain": domain, "explainer": conf["id"],
                     "test_index": i, **{k: float(v[i]) for k, v in per_sample.items()}}
                )

    # Series that both models classify correctly: the two models are not equally
    # accurate, so every comparison is also reported on this subset (aggregate_seeds.py)
    both_correct = correct["time"] & correct["frequency"]
    for m in rows["metrics"]:
        m["both_correct"] = bool(both_correct[m["test_index"]])

    # [Compare] the frequency explanations of both models on this dataset - one
    # of the arrows x / y of the group-work diagram.
    logger.info("[Compare] %s: time-domain vs. frequency-input model", name)
    compared = [c for c in config["explain"]["paths"]
                if f"time:{c['id']}" in relevances and c["id"] != "Random"]
    # sensitivity variants (e.g. another baseline) are compared across domains, but
    # kept out of the method-effect pool so that pool stays the diagram's methods
    paths = [c["id"] for c in compared if not c.get("sensitivity")]
    comp_rows, dom_agree, meth_agree = analysis.domain_vs_method(relevances, paths, seed)
    rows["agreement_per_sample"] = []
    for c in compared:
        r = analysis.spearman_per_sample(relevances[f"time:{c['id']}"], relevances[f"freq:{c['id']}"])
        if c.get("sensitivity"):
            lo, hi = analysis.bootstrap_ci(r, seed)
            comp_rows.append({"kind": "same path, different training domain", "a": f"time:{c['id']}",
                              "b": f"freq:{c['id']}", "mean_spearman": float(np.nanmean(r)),
                              "ci_low": lo, "ci_high": hi})
        rows["agreement_per_sample"] += [
            {"dataset": name, "test_index": i, "path": c["id"], "rho_time_vs_freq": float(r[i]),
             "both_correct": bool(both_correct[i])} for i in range(len(r))
        ]
    retest_rows = [m for m in rows["metrics"] if "retest_rho" in m]
    for key in sorted({(m["model_domain"], m["explainer"]) for m in retest_rows}):
        vals = np.array([m["retest_rho"] for m in retest_rows if (m["model_domain"], m["explainer"]) == key])
        lo, hi = analysis.bootstrap_ci(vals, seed)
        comp_rows.append({"kind": "same model, same path, other seed (test-retest)",
                          "a": f"{key[0][:4]}:{key[1]}", "b": f"{key[0][:4]}:{key[1]} (seed 2)",
                          "mean_spearman": float(np.nanmean(vals)), "ci_low": lo, "ci_high": hi})
    for r in comp_rows:
        r["dataset"] = name
    # Reference: the input's own power spectrum. If an explanation agrees with
    # it, it may say more about the data than about the model.
    relevances["signal:|X|^2"] = energy
    names, rho, jac = analysis.agreement_matrix(relevances, eval_conf["top_fraction"])
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            rows["agreement"].append(
                {"dataset": name, "a": a, "b": b, "spearman": rho[i, j], "topk_jaccard": jac[i, j]}
            )

    plots.dataset_figures(
        out, name, data, spectrum, relevances, deletion, names, rho, jac,
        explanation_store, y_te, paths, ops, comp_rows,
    )
    with open(out / "class_names.json", "w") as fh:
        json.dump(class_names(data["encoder"]), fh)
    rows["comparison"] = comp_rows
    rows["per_sample_agreement"] = (dom_agree, meth_agree)
    return rows
