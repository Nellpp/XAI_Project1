"""
Comparison measures for frequency explanations of time vs. frequency models.

All functions take per-bin relevance arrays of shape (B, F) as produced by
:func:`freqxai.transforms.bin_relevance`.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch
from scipy.stats import spearmanr

from .transforms import NORM, normalise


def spearman_per_sample(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Spearman rank correlation of two explanations, one value per sample."""
    out = np.empty(len(a))
    for i, (ra, rb) in enumerate(zip(a, b, strict=True)):
        if np.ptp(ra) == 0 or np.ptp(rb) == 0:
            out[i] = np.nan
        else:
            out[i] = spearmanr(ra, rb).statistic
    return out


def topk_overlap(a: np.ndarray, b: np.ndarray, fraction: float) -> np.ndarray:
    """Jaccard index of the top-k most relevant bins, one value per sample."""
    k = max(1, math.ceil(fraction * a.shape[1]))
    top_a = np.argsort(-a, axis=1)[:, :k]
    top_b = np.argsort(-b, axis=1)[:, :k]
    return np.array(
        [
            len(set(x) & set(y)) / len(set(x) | set(y))
            for x, y in zip(top_a, top_b, strict=True)
        ]
    )


def spectral_centroid(rel: np.ndarray) -> np.ndarray:
    """Relevance-weighted mean bin index (cycles per series), one value per sample."""
    p = normalise(rel)
    return p @ np.arange(rel.shape[1])


def low_frequency_share(rel: np.ndarray, max_bin: int) -> np.ndarray:
    """Share of the relevance mass in bins 0..max_bin."""
    return normalise(rel)[:, : max_bin + 1].sum(axis=1)


def agreement_matrix(
    explanations: dict[str, np.ndarray], fraction: float
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Mean Spearman and mean top-k overlap for every pair of explanations."""
    names = list(explanations)
    n = len(names)
    rho = np.eye(n)
    jac = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = explanations[names[i]], explanations[names[j]]
            rho[i, j] = rho[j, i] = np.nanmean(spearman_per_sample(a, b))
            jac[i, j] = jac[j, i] = topk_overlap(a, b, fraction).mean()
    return names, rho, jac


def make_spectrum_predictor(
    model: torch.nn.Module, domain: str, length: int
) -> Callable[[np.ndarray], np.ndarray]:
    """
    Return f(spectrum) -> class probabilities for a model of either domain.

    The spectrum is complex with shape (B, C, F). The time model receives its
    inverse rFFT, the frequency model the stacked Re/Im parts - the exact input
    each was trained on.
    """
    from xai4tsc.models.base import predict_probs

    def predict(spec: np.ndarray) -> np.ndarray:
        if domain == "time":
            x = np.fft.irfft(spec, n=length, axis=-1, norm=NORM)
        else:
            x = np.concatenate([spec.real, spec.imag], axis=1)
        return predict_probs(model, x.astype(np.float32))

    return predict


def deletion_curve(
    predict: Callable[[np.ndarray], np.ndarray],
    spectrum: np.ndarray,
    rel: np.ndarray,
    targets: np.ndarray,
    bins_per_step: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Most-relevant-first deletion in the frequency domain.

    Bins are zeroed in order of decreasing relevance, ``bins_per_step`` at a
    time, and the probability of the originally predicted class is recorded.
    A faithful explanation makes the probability drop fast, i.e. gives a small
    area under the curve.

    Returns
    -------
    fractions : np.ndarray
        Fraction of bins removed at each step, from 0 to 1.
    curves : np.ndarray
        (B, steps) probability of the target class.
    """
    n, _, f = spectrum.shape
    order = np.argsort(-rel, axis=1)
    steps = list(range(0, f + 1, bins_per_step))
    if steps[-1] != f:
        steps.append(f)
    curves = np.empty((n, len(steps)))
    for s, k in enumerate(steps):
        spec = spectrum.copy()
        rows = np.repeat(np.arange(n), k)
        cols = order[:, :k].ravel()
        spec[rows, :, cols] = 0
        probs = predict(spec)
        curves[:, s] = probs[np.arange(n), targets]
    return np.array(steps) / f, curves


def paired_tests(metrics: "pd.DataFrame") -> "pd.DataFrame":
    """
    Paired Wilcoxon signed-rank tests over the test series of each dataset.

    * centroid: does a time-model explanation put its relevance at other
      frequencies than a frequency-model explanation of the same series?
    * faithfulness: does an explanation beat deleting by input energy |X|^2
      for its own model? (deletion AUC - random order, lower is better)
    """
    import pandas as pd
    from scipy.stats import wilcoxon

    def column(df: pd.DataFrame, domain: str, explainer: str, col: str) -> np.ndarray:
        sel = df[(df.model_domain == domain) & (df.explainer == explainer)]
        return sel[col].to_numpy()

    rows = []
    for ds, df in metrics.groupby("dataset", sort=False):
        for a in ("IG_fft", "FreqRISE"):
            for b in ("IG", "Occlusion"):
                x = column(df, "time", a, "spectral_centroid")
                y = column(df, "frequency", b, "spectral_centroid")
                rows.append({
                    "dataset": ds, "test": "spectral centroid",
                    "a": f"time:{a}", "b": f"freq:{b}",
                    "mean_a": x.mean(), "mean_b": y.mean(),
                    "p_value": wilcoxon(x, y).pvalue,
                })
        for domain, exps in (("time", ("IG_fft", "FreqRISE")), ("frequency", ("IG", "Occlusion"))):
            energy = column(df, domain, "Energy |X|²", "deletion_auc_minus_random")
            for e in exps:
                x = column(df, domain, e, "deletion_auc_minus_random")
                rows.append({
                    "dataset": ds, "test": "deletion vs energy order",
                    "a": f"{domain[:4]}:{e}", "b": f"{domain[:4]}:Energy",
                    "mean_a": x.mean(), "mean_b": energy.mean(),
                    "p_value": wilcoxon(x, energy).pvalue,
                })
    out = pd.DataFrame(rows)
    out["significant_5pct"] = out["p_value"] < 0.05
    return out.round(4)


def curve_auc(fractions: np.ndarray, curves: np.ndarray) -> np.ndarray:
    """Normalised area under each deletion curve (x axis runs from 0 to 1)."""
    trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy 1.x fallback
    return trapezoid(curves, fractions, axis=1)
