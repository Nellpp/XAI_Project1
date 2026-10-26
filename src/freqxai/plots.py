"""Figures for the time-vs-frequency comparison (saved as PNG next to the CSVs)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .transforms import normalise

# One fixed colour per explanation, the same in every figure.
COLORS = {
    "time:IG_fft": "#2a78d6",
    "time:FreqRISE": "#1baf7a",
    "freq:IG": "#eb6834",
    "freq:Occlusion": "#e87ba4",
    "time:Random": "#9a9893",
    "signal:|X|^2": "#0b0b0b",
    "time:RandomOrder": "#9a9893",
    "freq:RandomOrder": "#9a9893",
    "time:Energy": "#0b0b0b",
    "freq:Energy": "#0b0b0b",
    "time:Energy |X|²": "#0b0b0b",
    "freq:Energy |X|²": "#52514e",
}
LABELS = {
    "time:IG_fft": "Time model - FFT of IG",
    "time:FreqRISE": "Time model - FreqRISE",
    "freq:IG": "Freq. model - IG",
    "freq:Occlusion": "Freq. model - Occlusion",
    "time:Random": "Random baseline",
    "signal:|X|^2": "Signal power |X|²",
    "time:RandomOrder": "Random order",
    "freq:RandomOrder": "Random order",
    "time:Energy": "Energy order |X|²",
    "freq:Energy": "Energy order |X|²",
    "time:Energy |X|²": "Energy order |X|² - time model",
    "freq:Energy |X|²": "Energy order |X|² - freq. model",
}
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


def _style(name: str) -> dict:
    dashed = name.startswith("signal") or name.endswith(("Random", "RandomOrder", "Energy"))
    return {
        "color": COLORS.get(name, MUTED),
        "label": LABELS.get(name, name),
        "linestyle": "--" if dashed else "-",
        "linewidth": 1.5 if dashed else 2,
    }


def dataset_figures(
    out: Path, name: str, data: dict, spectrum: np.ndarray,
    relevances: dict[str, np.ndarray], deletion: dict[str, tuple],
    names: list[str], rho: np.ndarray, jac: np.ndarray,
    explanations: dict, y_te: np.ndarray,
) -> None:
    """Write the per-dataset figures to ``<out>/figures``."""
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    classes = list(data["encoder"].classes_)
    x_te = data["test"]["time"][0]
    f = spectrum.shape[-1]
    bins = np.arange(f)

    # 1) Mean normalised relevance per bin, split by true class
    fig, axes = plt.subplots(1, len(classes), figsize=(5.2 * len(classes), 3.6), sharey=True)
    for ax, c in zip(np.atleast_1d(axes), range(len(classes)), strict=True):
        mask = y_te == c
        for key, rel in relevances.items():
            ax.plot(bins, normalise(rel[mask]).mean(axis=0), **_style(key))
        ax.set_title(f"{name} - class '{classes[c]}' (n={mask.sum()})")
        ax.set_xlabel("Frequency bin k (cycles per series)")
        ax.set_xlim(0, min(f - 1, 40))
    np.atleast_1d(axes)[0].set_ylabel("Mean share of relevance")
    np.atleast_1d(axes)[-1].legend(loc="upper right", fontsize=8)
    fig.savefig(fig_dir / "mean_relevance_per_bin.png")
    plt.close(fig)

    # 2) Agreement between explanations (Spearman and top-10 % overlap)
    short = [LABELS.get(n, n).replace(" - ", "\n") for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, mat, title in ((axes[0], rho, "Mean Spearman ρ"), (axes[1], jac, "Mean top-10 % Jaccard")):
        im = ax.imshow(mat, cmap="RdBu_r" if ax is axes[0] else "Blues",
                       vmin=-1 if ax is axes[0] else 0, vmax=1)
        ax.set_xticks(range(len(names)), short, fontsize=7, rotation=45, ha="right")
        ax.set_yticks(range(len(names)), short, fontsize=7)
        ax.grid(False)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(mat[i, j]) > 0.6 else INK)
        ax.set_title(f"{name}: {title}")
        fig.colorbar(im, ax=ax, shrink=0.75)
    fig.tight_layout()
    fig.savefig(fig_dir / "agreement_matrix.png")
    plt.close(fig)

    # 3) Deletion curves (MoRF), one panel per model: lower = more faithful
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, prefix, title in ((axes[0], "time", "time model"), (axes[1], "freq", "frequency model")):
        for key, (fr, curves) in deletion.items():
            # the Random explainer is the same idea as the random order, shown once
            if not key.startswith(prefix) or key.endswith(":Random"):
                continue
            m = curves.mean(axis=0)
            se = curves.std(axis=0) / np.sqrt(len(curves))
            st = _style(key)
            ax.plot(fr, m, **st)
            ax.fill_between(fr, m - se, m + se, color=st["color"], alpha=0.12, linewidth=0)
        ax.set_xlabel("Fraction of rFFT bins removed (most relevant first)")
        ax.set_title(f"{name}: deletion test - {title}")
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("p(originally predicted class)")
    fig.tight_layout()
    fig.savefig(fig_dir / "deletion_curves.png")
    plt.close(fig)

    # 4) One example per class: signal, time-IG, and every frequency explanation
    ig_time = explanations.get("time:IG_time")
    fig, axes = plt.subplots(len(classes), 2, figsize=(12, 3.2 * len(classes)))
    axes = np.atleast_2d(axes)
    for row, c in enumerate(range(len(classes))):
        i = int(np.flatnonzero(y_te == c)[0])
        ax = axes[row, 0]
        ax.plot(x_te[i, 0], color=INK, linewidth=1.5)
        if ig_time is not None:
            r = ig_time.exp_values[i, 0]
            r = r / (np.abs(r).max() + 1e-12)
            sc = ax.scatter(np.arange(len(r)), x_te[i, 0], c=r, cmap="RdBu_r", vmin=-1, vmax=1, s=14, zorder=3)
            fig.colorbar(sc, ax=ax, label="IG (time model)", shrink=0.8)
        ax.set_title(f"Test sample {i} - class '{classes[c]}' (time domain)")
        ax.set_xlabel("Time step")
        ax = axes[row, 1]
        for key, rel in relevances.items():
            ax.plot(bins, normalise(rel[i : i + 1])[0], **_style(key))
        ax.set_xlim(0, min(f - 1, 40))
        ax.set_title(f"Test sample {i} - frequency explanations")
        ax.set_xlabel("Frequency bin k")
        ax.set_ylabel("Share of relevance")
    axes[0, 1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "examples.png")
    plt.close(fig)


def summary_figures(out: Path, metrics: pd.DataFrame, models: pd.DataFrame) -> None:
    """Cross-dataset bar charts of the per-explanation scores."""
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    metrics = metrics.assign(key=metrics["model_domain"].str[:4] + ":" + metrics["explainer"])
    cols = [c for c in ("deletion_auc_minus_random", "sparseness", "complexity", "spectral_centroid") if c in metrics]
    titles = {
        "deletion_auc_minus_random": "Deletion AUC − random order\n(< 0 = more faithful than chance)",
        "sparseness": "Sparseness (Gini, higher = sparser)",
        "complexity": "Complexity (entropy, lower = simpler)",
        "spectral_centroid": "Spectral centroid of relevance (bin)",
    }
    datasets = list(metrics["dataset"].unique())
    keys = [k for k in COLORS if k in set(metrics["key"])]
    fig, axes = plt.subplots(1, len(cols), figsize=(4.2 * len(cols), 3.8))
    width = 0.8 / len(keys)
    for ax, col in zip(np.atleast_1d(axes), cols, strict=True):
        g = metrics.groupby(["dataset", "key"])[col]
        mean, se = g.mean(), g.std() / np.sqrt(g.count())
        for j, k in enumerate(keys):
            xs = np.arange(len(datasets)) + (j - (len(keys) - 1) / 2) * width
            vals = [mean.get((d, k), np.nan) for d in datasets]
            errs = [se.get((d, k), np.nan) for d in datasets]
            ax.bar(xs, vals, width * 0.92, yerr=errs, color=COLORS[k], label=LABELS[k],
                   error_kw={"elinewidth": 1, "ecolor": MUTED})
        ax.set_xticks(range(len(datasets)), datasets)
        ax.set_title(titles[col], fontsize=9)
        ax.grid(axis="x", visible=False)
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8)
    fig.savefig(fig_dir / "metric_summary.png")
    plt.close(fig)
