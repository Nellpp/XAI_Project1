"""
Checks of the measures and helpers the results are built on.

Run with ``python -m pytest tests`` or simply ``python tests/test_analysis.py``.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freqxai import analysis  # noqa: E402
from freqxai.pipeline import _resolve_baselines, shorten_plot_names  # noqa: E402
from freqxai.transforms import bin_relevance, normalise  # noqa: E402


def test_bin_relevance_combines_re_and_im_like_a_complex_number() -> None:
    stacked = np.array([[[3.0, 0.0], [4.0, -2.0]]])  # Re = [3, 0], Im = [4, -2]
    assert np.allclose(bin_relevance(stacked, stacked_reim=True), [[5.0, 2.0]])
    complex_rel = np.array([[[3 + 4j, -2j]]])
    assert np.allclose(bin_relevance(complex_rel, stacked_reim=False), [[5.0, 2.0]])


def test_normalise_and_low_frequency_share() -> None:
    rel = np.array([[1.0, 1.0, 2.0], [0.0, 0.0, 0.0]])
    p = normalise(rel)
    assert np.allclose(p[0], [0.25, 0.25, 0.5]) and np.allclose(p[1], 0)
    assert np.allclose(analysis.low_frequency_share(rel, 1), [0.5, 0.0])


def test_agreement_measures() -> None:
    a = np.array([[1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0]])
    rho = analysis.spearman_per_sample(a, a[:, ::-1])
    assert np.isclose(rho[0], -1.0) and np.isnan(rho[1])  # a flat explanation has no ranking
    assert np.allclose(analysis.topk_overlap(a[:1], a[:1], 0.5), 1.0)


def test_deletion_curve_rewards_the_true_order() -> None:
    # toy model: probability of class 0 = share of the spectrum energy still present
    spectrum = np.array([[[4.0, 2.0, 1.0, 0.5]]], dtype=complex)
    total = (np.abs(spectrum) ** 2).sum()

    def predict(spec: np.ndarray) -> np.ndarray:
        p = (np.abs(spec) ** 2).sum(axis=(1, 2)) / total
        return np.stack([p, 1 - p], axis=1)

    truth = np.abs(spectrum[:, 0]) ** 2
    fr, good = analysis.deletion_curve(predict, spectrum, truth, np.array([0]), 1)
    _, bad = analysis.deletion_curve(predict, spectrum, -truth, np.array([0]), 1)
    assert np.allclose(fr, [0, 0.25, 0.5, 0.75, 1.0])
    assert np.isclose(good[0, 0], 1.0) and np.isclose(good[0, -1], 0.0)
    assert analysis.curve_auc(fr, good)[0] < analysis.curve_auc(fr, bad)[0]
    # replacing a bin by its own value changes nothing
    _, same = analysis.deletion_curve(predict, spectrum, truth, np.array([0]), 1, fill=spectrum)
    assert np.allclose(same, 1.0)


def test_holm_and_effect_size() -> None:
    adj = analysis._holm(np.array([0.01, 0.04, 0.03, 0.005]))
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])
    assert analysis._rank_biserial(np.array([1.0, 2.0, 3.0])) == 1.0
    assert analysis._rank_biserial(np.array([-1.0, -2.0])) == -1.0


def test_paired_tests_drop_missing_pairs_and_keep_families_apart() -> None:
    rng = np.random.default_rng(0)
    rows = []
    for dom in ("time", "frequency"):
        for path in ("A", "A_mean"):
            for i in range(20):
                rows.append({"dataset": "D", "model_domain": dom, "explainer": path, "test_index": i,
                             "energy_rho": rng.random() + (0.5 if dom == "frequency" else 0),
                             "low_freq_share": rng.random(), "dAUC_zero": rng.random()})
        for i in range(20):
            rows.append({"dataset": "D", "model_domain": dom, "explainer": "Energy |X|²",
                         "test_index": i, "dAUC_zero": rng.random()})
    df = pd.DataFrame(rows)
    df.loc[(df.explainer == "A") & (df.test_index == 3), "energy_rho"] = np.nan
    comparison = {"D": {"per_sample": (rng.random(20), rng.random(20))}}
    out = analysis.paired_tests(df, comparison, sensitivity={"A_mean"})
    coupling = out[(out.test.str.startswith("energy coupling")) & (out.a == "time:A")].iloc[0]
    assert coupling.n == 19 and coupling.effect_r < 0  # time side is lower by construction
    assert set(out.family) == {"main", "sensitivity"}
    main = out[out.family == "main"]
    assert np.allclose(main.p_holm, analysis._holm(main.p.to_numpy()).round(4), atol=1e-4)


def test_bootstrap_ci_handles_all_missing() -> None:
    assert all(np.isnan(analysis.bootstrap_ci(np.array([np.nan, np.nan]), 0)))
    lo, hi = analysis.bootstrap_ci(np.arange(10.0), 0)
    assert lo < 4.5 < hi


def test_train_mean_baseline_is_resolved_recursively() -> None:
    x = np.arange(12, dtype=np.float64).reshape(3, 1, 4)
    params = {"base": {"method": "integrated_gradients", "baselines": "train_mean"}, "n": 1}
    out = _resolve_baselines(params, x)
    base = out["base"]["baselines"]
    assert isinstance(base, torch.Tensor) and base.dtype == torch.float32
    assert base.shape == (1, 1, 4) and torch.allclose(base, torch.tensor([[[4.0, 5.0, 6.0, 7.0]]]))
    assert params["base"]["baselines"] == "train_mean"  # the config itself stays untouched
    assert _resolve_baselines({"baseline": 0}, x) == {"baseline": 0}


def test_plot_names_are_shortened() -> None:
    with tempfile.TemporaryDirectory() as d:
        for name in ("relevance_index_0_class_-1_frequency_points.png", "relevance_index_12_class_2_points.png"):
            (Path(d) / name).touch()
        shorten_plot_names(Path(d))
        assert sorted(p.name for p in Path(d).iterdir()) == ["i0_c-1_freq.png", "i12_c2.png"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all analysis checks passed")
