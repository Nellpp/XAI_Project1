"""
Figures for the time-vs-frequency comparison (saved as PNG next to the CSVs).

Colour conventions used in every figure:
* model (training domain): time model blue, frequency model orange
* explanation path: one fixed colour per path, the same for both models
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .transforms import normalise

MODEL_COLORS = {"time": "#2a78d6", "freq": "#eb6834"}
MODEL_NAMES = {"time": "time-domain model", "freq": "frequency-input model"}
PATH_COLORS = {
    "IG_fft": "#6250d6",
    "FreqRISE": "#1baf7a",
    "IG_spec": "#e34948",
    "Occlusion_spec": "#008300",
    "Random": "#9a9893",
    "Energy": "#0b0b0b",
    "RandomOrder": "#9a9893",
    # baseline sensitivity: same method, mean training input as reference
    "IG_fft_mean": "#a59ae8",
    "IG_spec_mean": "#f0a3a2",
    "Occlusion_spec_mean": "#66b566",
}
# Wording of the research-question diagram in the Project 1 slides
PATH_NAMES = {
    "IG_time": "time-domain explanation (IG)",
    "IG_fft": "transformed (IG → FFT)",
    "FreqRISE": "direct (FreqRISE)",
    "IG_spec": "frequency input (IG)",
    "Occlusion_spec": "frequency input (Occlusion)",
    "Random": "random baseline",
    "Energy": "energy order |X|²",
    "RandomOrder": "random order",
    "IG_fft_mean": "transformed (IG → FFT), mean baseline",
    "IG_spec_mean": "frequency input (IG), mean baseline",
    "Occlusion_spec_mean": "frequency input (Occlusion), mean baseline",
}
# Two-line tick labels for crowded bar charts
SHORT_NAMES = {
    "IG_fft": "transformed\nIG → FFT",
    "FreqRISE": "direct\nFreqRISE",
    "IG_spec": "freq. input\nIG",
    "Occlusion_spec": "freq. input\nOcclusion",
    "Random": "random\nbaseline",
    "Energy": "energy\norder |X|²",
    "IG_fft_mean": "IG → FFT\nmean base.",
    "IG_spec_mean": "freq. IG\nmean base.",
    "Occlusion_spec_mean": "freq. Occl.\nmean base.",
}
# Cells that exist in the slide diagram; the others are the controls
NATIVE = {"time": {"IG_time", "IG_fft", "FreqRISE"}, "freq": {"IG_spec", "Occlusion_spec"}}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "lines.linewidth": 2,
    }
)


def _label(key: str) -> str:
    """'time:IG_fft' -> 'time-domain model: transformed (IG → FFT)'."""
    if key.startswith("signal"):
        return "signal power |X|²"
    model, path = key.split(":")[:2]
    return f"{MODEL_NAMES[model]}: {PATH_NAMES.get(path, path)}"


def _path_style(path: str) -> dict:
    dashed = path in ("Random", "Energy", "RandomOrder")
    return {"color": PATH_COLORS.get(path, MUTED), "label": PATH_NAMES.get(path, path),
            "linestyle": "--" if dashed else "-", "linewidth": 1.5 if dashed else 2}


def _best_window(rel: np.ndarray, width: int = 3) -> int:
    """Centre bin of the ``width``-bin window holding the most relevance."""
    return int(np.argmax(np.convolve(rel, np.ones(width), mode="same")))


def research_question_figure(
    path: Path, title: str, x: np.ndarray, spectrum: np.ndarray,
    time_rels: dict[str, np.ndarray | None], freq_rels: dict[str, list[tuple[str, np.ndarray]]],
) -> None:
    """
    One test series explained along every path, by both models side by side.

    Drawn like the time/frequency example in the Project 1 slides (Peter et al.
    2026): signal and spectrum as black lines, relevance as white-to-red points
    from XAI4TSC's ``add_relevance``, the most relevant 3-bin region shaded
    orange. Column = model, row = explanation path; cells of the slide diagram
    are marked, the others are the controls.

    Points sit on the curve, so on a spectrum they vanish wherever the amplitude
    is close to zero - relevance on high bins would look absent. Every panel
    therefore also gets XAI4TSC's "bar" strip below the curve, which shows the
    relevance independently of the amplitude.
    """
    from xai4tsc.utils.plot import add_relevance

    cmap = LinearSegmentedColormap.from_list("WhiteToRed", ["#ffffff", "#ff0000"], N=256)
    sig = x / np.abs(x).max()
    mag = np.abs(spectrum) / np.abs(spectrum).max()
    n_rows = 1 + max(len(v) for v in freq_rels.values())
    with plt.rc_context({"axes.grid": False}):
        fig, axes = plt.subplots(n_rows, 2, figsize=(12, 1.85 * n_rows), squeeze=False)
        for col, model in enumerate(("time", "freq")):
            ax = axes[0, col]
            ax.plot(sig, color="black", linewidth=1.1)
            rel = time_rels.get(model)
            if rel is not None:
                r_abs = np.abs(rel) / (np.abs(rel).max() + 1e-12)
                add_relevance(ax, sig, r_abs, "points", cmap=cmap, point_size=16)
                add_relevance(ax, sig, r_abs, "bar", cmap=cmap, bar_height=0.12)
            tag = "diagram" if "IG_time" in NATIVE[model] else "control"
            ax.set_title(f"{MODEL_NAMES[model].upper()}\ntime-domain explanation (IG) · {tag}",
                         loc="left", fontsize=9.5, color=MODEL_COLORS[model])
            ax.set_xlabel("Time step", fontsize=8.5)
            ax.margins(x=0)
            for k, (pid, r) in enumerate(freq_rels[model]):
                ax = axes[1 + k, col]
                c = _best_window(r)
                ax.axvspan(c - 1.5, c + 1.5, color="#F9C98F", alpha=0.8, zorder=-1, linewidth=0)
                ax.plot(mag, color="black", linewidth=1.1)
                ax.set_ylim(-0.05, 1.1)
                add_relevance(ax, mag, r / (r.max() + 1e-12), "points", cmap=cmap, point_size=16)
                add_relevance(ax, mag, r / (r.max() + 1e-12), "bar", cmap=cmap, bar_height=0.12)
                tag = "diagram" if pid in NATIVE[model] else "control"
                ax.set_title(f"frequency-domain explanation: {PATH_NAMES[pid]} · {tag}",
                             loc="left", fontsize=9.5)
                ax.margins(x=0.01)
                if k == len(freq_rels[model]) - 1:
                    ax.set_xlabel("Frequency bin k (cycles per series)", fontsize=8.5)
        for row in range(n_rows):
            axes[row, 0].set_ylabel("Rel. signal\namplitude" if row == 0 else "Rel. frequency\namplitude",
                                    fontsize=8.5)
        fig.suptitle(title, x=0.125, ha="left", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def dataset_figures(
    out: Path, name: str, data: dict, spectrum: np.ndarray,
    relevances: dict[str, np.ndarray], deletion: dict[str, tuple],
    names: list[str], rho: np.ndarray, jac: np.ndarray,
    explanations: dict, y_te: np.ndarray, paths: list[str], ops: list[str],
    comp_rows: list[dict],
) -> None:
    """Write the per-dataset figures to ``<out>/figures``."""
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    classes = list(data["encoder"].classes_)
    x_te = data["test"]["time"][0]
    f = spectrum.shape[-1]
    bins = np.arange(f)
    energy = relevances["signal:|X|^2"]

    # 1) Mean normalised relevance per bin, one panel per model, all paths
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, model in zip(axes, ("time", "freq"), strict=True):
        for p in [*paths, "Random"]:
            key = f"{model}:{p}"
            if key in relevances:
                ax.plot(bins, normalise(relevances[key]).mean(axis=0), **_path_style(p))
        ax.plot(bins, normalise(energy).mean(axis=0), color="#0b0b0b", linestyle=":",
                linewidth=1.5, label="signal power |X|²")
        ax.set_title(f"{name}: {MODEL_NAMES[model]} (n = {len(y_te)})", color=MODEL_COLORS[model])
        ax.set_xlabel("Frequency bin k (cycles per series)")
        ax.set_xlim(0, f - 1)
    axes[0].set_ylabel("Mean share of relevance")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "mean_relevance_per_bin.png")
    plt.close(fig)

    # 2) Agreement between all explanations (Spearman and top-10 % overlap)
    short = [_label(n).replace(": ", ":\n") for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, mat, title, cmap, vmin in ((axes[0], rho, "Mean Spearman ρ", "RdBu_r", -1),
                                       (axes[1], jac, "Mean top-10 % Jaccard", "Blues", 0)):
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=1)
        ax.set_xticks(range(len(names)), short, fontsize=6.5, rotation=60, ha="right")
        ax.set_yticks(range(len(names)), short, fontsize=6.5)
        ax.grid(False)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(mat[i, j]) > 0.6 else INK)
        ax.set_title(f"{name}: {title}")
        fig.colorbar(im, ax=ax, shrink=0.7)
    fig.tight_layout()
    fig.savefig(fig_dir / "agreement_matrix.png")
    plt.close(fig)

    # 3) Deletion curves (MoRF): rows = replacement operator, columns = model
    fig, axes = plt.subplots(len(ops), 2, figsize=(12, 3.6 * len(ops)), sharey=True, squeeze=False)
    for r, op in enumerate(ops):
        for c, model in enumerate(("time", "freq")):
            ax = axes[r, c]
            for p in ["RandomOrder", "Energy", *paths]:
                key = f"{model}:{p}:{op}"
                if key not in deletion:
                    continue
                fr, curves = deletion[key]
                m = curves.mean(axis=0)
                se = curves.std(axis=0) / np.sqrt(len(curves))
                st = _path_style(p)
                ax.plot(fr, m, **st)
                ax.fill_between(fr, m - se, m + se, color=st["color"], alpha=0.12, linewidth=0)
            ax.set_title(f"{name}: {MODEL_NAMES[model]} · deleted bins set to {op.replace('_', ' ')}",
                         color=MODEL_COLORS[model], fontsize=10)
            ax.set_ylim(0, 1.02)
            ax.set_xlabel("Fraction of rFFT bins deleted (most relevant first)")
        axes[r, 0].set_ylabel("p(originally predicted class)")
    axes[0, 1].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "deletion_curves.png")
    plt.close(fig)

    # 4) Research-question figure, one test series per class
    for c in range(len(classes)):
        i = int(np.flatnonzero(y_te == c)[0])
        time_rels = {m: (explanations[f"{m}:IG_time"].exp_values[i, 0]
                         if f"{m}:IG_time" in explanations else None) for m in ("time", "freq")}
        freq_rels = {m: [(p, relevances[f"{m}:{p}"][i]) for p in paths] for m in ("time", "freq")}
        research_question_figure(
            fig_dir / f"research_question_test{i}_class_{classes[c]}.png",
            f"{name} - test series {i}, class '{classes[c]}'",
            x_te[i, 0], spectrum[i, 0], time_rels, freq_rels,
        )

    # 5) Domain vs. method agreement for this dataset
    _domain_vs_method_axes(comp_rows, name, fig_dir / "domain_vs_method.png")


def _domain_vs_method_axes(comp_rows: list[dict], name: str, path: Path) -> None:
    """Same path across training domains vs. same model across paths."""
    dom = [r for r in comp_rows if r["kind"] == "same path, different training domain"]
    meth = [r for r in comp_rows if r["kind"] == "same model, different path"]
    retest = [r for r in comp_rows if "test-retest" in r["kind"]]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for k, r in enumerate(dom):
        p = r["a"].split(":")[1]
        ax.errorbar(k, r["mean_spearman"], yerr=[[r["mean_spearman"] - r["ci_low"]],
                    [r["ci_high"] - r["mean_spearman"]]], fmt="o", ms=8,
                    color=PATH_COLORS[p], capsize=4, label=PATH_NAMES[p])
        # self-agreement of a stochastic path (same model, other seed): the ceiling
        for t in (t for t in retest if t["a"].split(":")[1] == p):
            m = t["a"].split(":")[0]
            ax.plot(k + (-0.18 if m == "time" else 0.18), t["mean_spearman"], marker="_", ms=16,
                    mew=2.5, color=MODEL_COLORS[m])
    if retest:
        ax.text(0.01, 0.97, "– = same path, same model, other seed (test-retest ceiling)",
                transform=ax.transAxes, fontsize=7.5, va="top", color=MUTED)
    x0 = len(dom) + 0.8
    for k, r in enumerate(meth):
        m = r["a"].split(":")[0]
        ax.plot(x0 + (0 if m == "time" else 0.6) + (k % 6) * 0.06, r["mean_spearman"], "o",
                ms=6, color=MODEL_COLORS[m], alpha=0.8)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks([*range(len(dom)), x0 + 0.45],
                  [SHORT_NAMES[r["a"].split(":")[1]] for r in dom]
                  + ["same model,\nother path\n(blue: time, orange: freq.)"], fontsize=7.5)
    ax.set_ylabel("Mean Spearman ρ between explanations")
    ax.set_ylim(-0.4, 1.0)
    ax.set_title(f"{name}: same path on both models (left) vs. same model, other path (right)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def summary_figures(out: Path, metrics: pd.DataFrame, comparison: pd.DataFrame) -> None:
    """Cross-dataset bar charts: every path on both models, per dataset."""
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    datasets = list(metrics["dataset"].unique())
    cols = [c for c in ("energy_rho", "dAUC_zero", "dAUC_train_mean", "low_freq_share") if c in metrics]
    titles = {
        "energy_rho": "Coupling to signal energy\n(Spearman ρ with |X|²)",
        "dAUC_zero": "Deletion AUC − random order\nbins set to 0 (lower = more faithful)",
        "dAUC_train_mean": "Deletion AUC − random order\nbins set to train mean (lower = better)",
        "low_freq_share": "Share of relevance\nin bins 0–5",
    }
    order = ["IG_fft", "FreqRISE", "IG_spec", "Occlusion_spec", "Random", "Energy |X|²"]
    fig, axes = plt.subplots(len(datasets), len(cols), figsize=(4.3 * len(cols), 3.6 * len(datasets)),
                             squeeze=False)
    for r, ds in enumerate(datasets):
        df = metrics[metrics.dataset == ds]
        for c, col in enumerate(cols):
            ax = axes[r, c]
            present = [p for p in order if df[df.explainer == p][col].notna().any()]
            for j, model in enumerate(("time", "frequency")):
                g = df[df.model_domain == model].groupby("explainer")[col]
                mean, se = g.mean(), g.std() / np.sqrt(g.count())
                xs = np.arange(len(present)) + (j - 0.5) * 0.38
                ax.bar(xs, [mean.get(p, np.nan) for p in present], 0.36,
                       yerr=[se.get(p, np.nan) for p in present],
                       color=MODEL_COLORS[model[:4]], label=MODEL_NAMES[model[:4]],
                       error_kw={"elinewidth": 1, "ecolor": MUTED})
            ax.set_xticks(range(len(present)), [SHORT_NAMES.get(p.split(" ")[0], p) for p in present],
                          fontsize=7, rotation=0)
            ax.axhline(0, color=MUTED, linewidth=0.8)
            ax.grid(axis="x", visible=False)
            ax.set_title(f"{ds}: {titles[col]}" if c == 0 else titles[col], fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9)
    fig.savefig(fig_dir / "metric_summary.png")
    plt.close(fig)


SEED_TITLES = {
    "energy_rho": "ρ with signal energy |X|²",
    "low_freq_share": "relevance share\nin bins 0–5",
    "dAUC_zero": "Δ-AUC, bins → 0\n(lower = more faithful)",
    "dAUC_train_mean": "Δ-AUC, bins → train mean\n(lower = more faithful)",
    "sparseness": "Sparseness (Gini)\nhigher = sparser",
    "complexity": "Complexity (entropy)\nlower = simpler",
}


def seed_figures(out: Path, metrics: pd.DataFrame, comparison: pd.DataFrame) -> None:
    """Figures over several seeds: bar = mean of the per-seed means, dots = the seeds."""
    out.mkdir(exist_ok=True)
    datasets = list(metrics["dataset"].unique())
    main_order = ["IG_fft", "FreqRISE", "IG_spec", "Occlusion_spec", "Random", "Energy |X|²"]
    # zero vs. mean-training-input baseline, side by side per method
    baseline_order = ["IG_fft", "IG_fft_mean", "IG_spec", "IG_spec_mean", "Occlusion_spec", "Occlusion_spec_mean"]
    figures = [(key, title, main_order, f"seeds_{key}.png") for key, title in SEED_TITLES.items()]
    if "IG_spec_mean" in set(metrics.explainer):
        figures += [(key, SEED_TITLES[key], baseline_order, f"seeds_baseline_{key}.png")
                    for key in ("energy_rho", "low_freq_share", "dAUC_zero", "dAUC_train_mean")]
    for key, title, order, filename in figures:
        col = f"{key}_mean"
        if col not in metrics:
            continue
        fig, axes = plt.subplots(1, len(datasets), figsize=(4.5 * len(datasets), 2.9), squeeze=False)
        for ax, ds in zip(axes[0], datasets, strict=True):
            df = metrics[(metrics.dataset == ds) & metrics[col].notna()]
            present = [p for p in order if p in set(df.explainer)]
            for j, model in enumerate(("time", "frequency")):
                xs = np.arange(len(present)) + (j - 0.5) * 0.38
                for x, p in zip(xs, present, strict=True):
                    v = df[(df.model_domain == model) & (df.explainer == p)][col]
                    ax.bar(x, v.mean(), 0.36, color=MODEL_COLORS[model[:4]],
                           label=MODEL_NAMES[model[:4]] if p == present[0] else None)
                    ax.plot([x] * len(v), v, "o", ms=3.5, color=INK, alpha=0.7, zorder=3)
            ax.set_xticks(range(len(present)), [SHORT_NAMES.get(p.split(" ")[0], p) for p in present],
                          fontsize=7)
            ax.tick_params(axis="y", labelsize=8)
            ax.axhline(0, color=MUTED, linewidth=0.8)
            ax.grid(axis="x", visible=False)
            ax.set_title(ds, fontsize=10)
        axes[0, 0].set_ylabel(title, fontsize=9)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0.09, 1, 1))
        fig.legend(handles + [plt.Line2D([], [], marker="o", ls="", color=INK, ms=3.5)],
                   labels + ["one seed (split + training)"], loc="lower center", ncol=3, fontsize=8)
        fig.savefig(out / filename)
        plt.close(fig)

    # domain vs. method with the test-retest ceiling, every seed as one dot
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.6 * len(datasets), 3.6), squeeze=False, sharey=True)
    paths = ["IG_fft", "FreqRISE", "IG_spec", "Occlusion_spec"]
    for ax, ds in zip(axes[0], datasets, strict=True):
        c = comparison[comparison.dataset == ds]
        meth = c[c.kind == "same model, different path"].groupby("run")["mean_spearman"].mean()
        ax.axhspan(meth.min(), meth.max(), color=GRID, zorder=0)
        ax.axhline(meth.mean(), color=MUTED, ls="--", lw=1)
        ax.text(len(paths) - 0.45, meth.mean(), "same model,\nother path", fontsize=7.5, color=MUTED,
                va="center")
        for k, p in enumerate(paths):
            dom = c[(c.kind == "same path, different training domain") & (c.a == f"time:{p}")]["mean_spearman"]
            ax.plot([k] * len(dom), dom, "o", ms=4, color=PATH_COLORS[p], alpha=0.6)
            ax.plot(k, dom.mean(), "o", ms=10, color=PATH_COLORS[p])
            for m in ("time", "freq"):
                rt = c[c.kind.str.contains("test-retest") & (c.a == f"{m}:{p}")]["mean_spearman"]
                if len(rt):
                    ax.plot(k + (-0.2 if m == "time" else 0.2), rt.mean(), marker="_", ms=18, mew=2.5,
                            color=MODEL_COLORS[m])
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_xticks(range(len(paths)), [SHORT_NAMES[p] for p in paths], fontsize=8)
        ax.set_xlim(-0.5, len(paths) + 0.3)
        ax.set_ylim(-0.2, 1.0)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{ds}: same path, time model vs. frequency model", fontsize=10)
    axes[0, 0].set_ylabel("Mean Spearman ρ")
    legend = [plt.Line2D([], [], marker="o", ls="", color=INK, ms=9, label=f"mean of {comparison['run'].nunique()} seeds"),
              plt.Line2D([], [], marker="o", ls="", color=INK, ms=4, alpha=0.6, label="one seed"),
              plt.Line2D([], [], marker="_", ls="", color=MODEL_COLORS["time"], ms=14, mew=2.5,
                         label="FreqRISE vs. itself, other seed (time model)"),
              plt.Line2D([], [], marker="_", ls="", color=MODEL_COLORS["freq"], ms=14, mew=2.5,
                         label="… (frequency model)")]
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(handles=legend, loc="lower center", ncol=4, fontsize=8)
    fig.savefig(out / "seeds_domain_vs_method.png")
    plt.close(fig)


def redraw_research_question(run_dir: Path, paths: tuple[str, ...] = (
        "IG_fft", "FreqRISE", "IG_spec", "Occlusion_spec")) -> None:
    """Redraw the research-question figures of a finished run from its CSV files,
    so a change of the figure does not need a new training run."""
    import json

    for ds_dir in sorted(p for p in Path(run_dir).iterdir() if (p / "class_names.json").exists()):
        classes = json.loads((ds_dir / "class_names.json").read_text())
        x_te = np.load(ds_dir / "time/splits/test_data.npy")
        labels = [d["label"] for d in json.loads((ds_dir / "time/splits/test_labels.json").read_text())]
        y_te = np.array([classes.index(str(lab)) for lab in labels])
        spectrum = np.fft.rfft(x_te, norm="ortho")

        rels = {
            (m, p): pd.read_csv(ds_dir / ("time" if m == "time" else "frequency") / "explanations" / p
                                / "explanation.csv").iloc[:, 2:].to_numpy(float)
            for m in ("time", "freq") for p in ("IG_time", *paths)
        }
        for c in range(len(classes)):
            i = int(np.flatnonzero(y_te == c)[0])
            research_question_figure(
                ds_dir / "figures" / f"research_question_test{i}_class_{classes[c]}.png",
                f"{ds_dir.name} - test series {i}, class '{classes[c]}'",
                x_te[i, 0], spectrum[i, 0],
                {m: rels[(m, "IG_time")][i] for m in ("time", "freq")},
                {m: [(p, rels[(m, p)][i]) for p in paths] for m in ("time", "freq")},
            )
