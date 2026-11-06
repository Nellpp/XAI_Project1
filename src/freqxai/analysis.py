"""
Comparison measures for frequency explanations of time vs. frequency models.

All functions take per-bin relevance arrays of shape (B, F) as produced by
:func:`freqxai.transforms.bin_relevance`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import torch
from scipy.stats import spearmanr, wilcoxon

from .transforms import NORM, normalise

if TYPE_CHECKING:
    import pandas as pd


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
    """
    Relevance-weighted mean bin index, one value per sample.

    Caution: a flat explanation has its centroid at (F - 1) / 2 whatever the
    model does, so this only describes where relevance sits for explanations
    that are clearly non-uniform. It is reported, not used as a headline.
    """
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


def bootstrap_ci(values: np.ndarray, seed: int, n_boot: int = 2000) -> tuple[float, float]:
    """95 % percentile bootstrap interval of the mean (NaNs dropped)."""
    v = values[~np.isnan(values)]
    if len(v) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def domain_vs_method(
    relevances: dict[str, np.ndarray], paths: list[str], seed: int
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """
    Separate the effect of the training domain from the effect of the method.

    * same path, different training domain: Spearman(time:p, freq:p) - only the
      training domain differs, so 1 - rho is the domain effect for path p
    * same model, different path: Spearman(m:p, m:q) - only the method differs

    Returns the summary rows plus, per test series, the mean domain agreement
    and the mean method agreement (for the paired test).
    """
    rows, dom, meth = [], [], []
    for p in paths:
        r = spearman_per_sample(relevances[f"time:{p}"], relevances[f"freq:{p}"])
        dom.append(r)
        lo, hi = bootstrap_ci(r, seed)
        rows.append({"kind": "same path, different training domain", "a": f"time:{p}",
                     "b": f"freq:{p}", "mean_spearman": np.nanmean(r), "ci_low": lo, "ci_high": hi})
    for m in ("time", "freq"):
        for i, p in enumerate(paths):
            for q in paths[i + 1 :]:
                r = spearman_per_sample(relevances[f"{m}:{p}"], relevances[f"{m}:{q}"])
                meth.append(r)
                lo, hi = bootstrap_ci(r, seed)
                rows.append({"kind": "same model, different path", "a": f"{m}:{p}",
                             "b": f"{m}:{q}", "mean_spearman": np.nanmean(r), "ci_low": lo, "ci_high": hi})
    return rows, np.nanmean(dom, axis=0), np.nanmean(meth, axis=0)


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
    fill: np.ndarray | complex = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Most-relevant-first deletion in the frequency domain.

    Bins are replaced in order of decreasing relevance, ``bins_per_step`` at a
    time, and the probability of the originally predicted class is recorded.
    A faithful explanation makes the probability drop fast, i.e. gives a small
    area under the curve.

    Parameters
    ----------
    fill : complex or np.ndarray
        Replacement for a deleted bin: 0 (remove it) or an array broadcastable to
        ``spectrum`` such as the mean training spectrum.

    Returns
    -------
    fractions : np.ndarray
        Fraction of bins removed at each step, from 0 to 1.
    curves : np.ndarray
        (B, steps) probability of the target class.
    """
    n, _, f = spectrum.shape
    fill = np.broadcast_to(np.asarray(fill, dtype=spectrum.dtype), spectrum.shape)
    order = np.argsort(-rel, axis=1)
    steps = list(range(0, f + 1, bins_per_step))
    if steps[-1] != f:
        steps.append(f)
    curves = np.empty((n, len(steps)))
    for s, k in enumerate(steps):
        spec = spectrum.copy()
        rows = np.repeat(np.arange(n), k)
        cols = order[:, :k].ravel()
        spec[rows, :, cols] = fill[rows, :, cols]
        probs = predict(spec)
        curves[:, s] = probs[np.arange(n), targets]
    return np.array(steps) / f, curves


def curve_auc(fractions: np.ndarray, curves: np.ndarray) -> np.ndarray:
    """Normalised area under each deletion curve (x axis runs from 0 to 1)."""
    trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy 1.x fallback
    return trapezoid(curves, fractions, axis=1)


def _rank_biserial(diff: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation, the effect size of a Wilcoxon test."""
    d = diff[(diff != 0) & ~np.isnan(diff)]
    if len(d) == 0:
        return 0.0
    from scipy.stats import rankdata

    r = rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def _holm(p: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values."""
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_tests(
    metrics: pd.DataFrame, comparison: dict[str, dict], sensitivity: set[str] = frozenset()
) -> pd.DataFrame:
    """
    Paired Wilcoxon signed-rank tests over the test series, Holm-corrected per
    dataset and family.

    Reported per test: both means, the median of (a - b), the rank-biserial
    effect size r (sign = direction: r < 0 means a < b) and raw / Holm p-values.
    Pairs with a missing value (e.g. a flat explanation has no Spearman rho) are
    dropped from that test; ``n`` is the number of pairs actually used.

    * energy coupling / low-frequency share: same path, time vs. frequency model
    * faithfulness: explanation vs. deleting by input energy, per model, path
      and replacement operator (lower = more faithful)
    * domain vs. method: per series, agreement across training domains (same
      path) vs. agreement across paths (same model)

    Paths in *sensitivity* (variants such as another baseline) form their own
    Holm family, so adding them does not change the correction of the main tests.
    """
    import pandas as pd

    def col(df: pd.DataFrame, domain: str, explainer: str, c: str) -> np.ndarray:
        sel = df[(df.model_domain == domain) & (df.explainer == explainer)]
        if "test_index" in sel:  # pair the two sides by test series, not by row order
            sel = sel.sort_values("test_index")
        return sel[c].to_numpy(dtype=float)

    def row(ds: str, test: str, a: str, b: str, x: np.ndarray, y: np.ndarray, family: str) -> dict:
        keep = ~(np.isnan(x) | np.isnan(y))
        x, y = x[keep], y[keep]
        diff = x - y
        p = wilcoxon(x, y).pvalue if np.any(diff != 0) else 1.0
        return {"dataset": ds, "family": family, "test": test, "a": a, "b": b, "n": len(x),
                "mean_a": np.mean(x), "mean_b": np.mean(y),
                "median_diff": np.median(diff), "effect_r": _rank_biserial(diff), "p": p}

    out = []
    for ds, df in metrics.groupby("dataset", sort=False):
        rows = []
        paths = [p for p in df.explainer.unique() if p not in ("Energy |X|²", "Random", "IG_time")]
        fam = {p: "sensitivity" if p in sensitivity else "main" for p in paths}
        for p in paths:
            for c, label in (("energy_rho", "energy coupling (ρ with |X|²)"),
                             ("low_freq_share", "low-frequency share")):
                rows.append(row(ds, label, f"time:{p}", f"freq:{p}",
                                col(df, "time", p, c), col(df, "frequency", p, c), fam[p]))
        for dom in ("time", "frequency"):
            for op in [c[len("dAUC_"):] for c in df.columns if c.startswith("dAUC_")]:
                energy = col(df, dom, "Energy |X|²", f"dAUC_{op}")
                for p in paths:
                    rows.append(row(ds, f"faithfulness vs. energy order ({op})",
                                    f"{dom[:4]}:{p}", f"{dom[:4]}:Energy",
                                    col(df, dom, p, f"dAUC_{op}"), energy, fam[p]))
        dom_agree, meth_agree = comparison[ds]["per_sample"]
        rows.append(row(ds, "agreement: domain vs. method", "same path, other domain",
                        "same model, other path", dom_agree, meth_agree, "main"))
        table = pd.DataFrame(rows)
        table["p_holm"] = np.nan
        for _, idx in table.groupby("family").groups.items():
            table.loc[idx, "p_holm"] = _holm(table.loc[idx, "p"].to_numpy())
        table["significant_holm_5pct"] = table["p_holm"] < 0.05
        out.append(table)
    return pd.concat(out).round(4)
