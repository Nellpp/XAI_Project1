# Project 1 – XAI for Time Series Classification

**Research question:** Do explanations in the frequency domain depend on whether the
model was trained on time or on frequency data?

Built on the [XAI4TSC](https://github.com/TimeXAIgroup/XAI4TSC) package API
(datasets, FCN, training, explainers, Quantus metrics), pinned to commit
`4495671`.

## Design

```
                 ┌── FCN on time data x ∈ R^(1×T) ──┬─ IG (time)            → time-domain explanation
dataset ─ split ─┤                                  ├─ FFT of IG (wrapper)   → freq. explanation, transformed
  (once)         │                                  ├─ FreqRISE (rFFT masks) → freq. explanation, direct
                 │                                  └─ Random_Frequency      → sanity baseline
                 └── rFFT ─ FCN on spectrum (Re,Im) ∈ R^(2×F) ─┬─ IG         → freq. explanation, frequency model
                                                               └─ Occlusion  → freq. explanation, frequency model
```

* **Datasets:** GunPoint (T = 150, F = 76) and ECG200 (T = 96, F = 49), both 200
  series / 2 classes from the UCR archive. In the group split, dataset *x* is
  Person 1's time / Person 2's frequency dataset and *y* the other way round; one run
  produces all four models.
* **Split:** 60 / 20 / 20 (stratified) drawn **once**; the frequency models get the
  rFFT of exactly the same train/val/test series.
* **Transform to frequency:** `X = rfft(x, norm="ortho")`, input channels
  `[Re X, Im X]`. The transform is lossless (round-trip error is logged, ≈1e-7), so
  both models receive the same information – only the representation differs.
* **Model:** the same FCN (Wang et al. 2017) for both domains, Adam, early stopping
  on validation loss.
* **Harmonisation:** every frequency explanation is reduced to one non-negative
  relevance per rFFT bin (`|·|` of complex relevance; `√(Re² + Im²)` for the
  frequency model's two input channels) and compared on these F bins.

### Evaluation

| Measure | What it answers | Source |
|---|---|---|
| Spearman ρ, top‑10 % Jaccard between explanations | Do the two models' explanations rank the same frequencies as important? | `analysis.py` |
| Spectral centroid, low-frequency share | *Where* in the spectrum does the relevance sit? | `analysis.py` |
| Agreement with the signal power spectrum `|X|²` | Does an explanation just mirror signal energy? | `analysis.py` |
| Frequency deletion AUC (MoRF) | Faithfulness. Zeroing a bin is the same change to the signal for both models, so curves are directly comparable. Lower = better | `analysis.py` |
| Sparseness (Gini), Complexity (entropy) | Bonus metrics, XAI4TSC/Quantus, on the harmonised bins | `xai4tsc.evaluate` |
| Frequency Perturbation AOC | XAI4TSC's own frequency pixel-flipping for the time model (cross-check) | `xai4tsc.evaluate` |

## Results (seed 2026, 40 test series per dataset)

| Dataset | Time model acc. | Frequency model acc. |
|---|---|---|
| GunPoint | 1.000 | 0.950 |
| ECG200 | 0.825 | 0.875 |

**Answer to the research question: yes, strongly.** Explaining the *same* test series,
the time model's frequency explanations and the frequency model's explanations
put their relevance in different parts of the spectrum:

* **Where:** spectral centroid ≈ 22–28 bins for the time model (FFT of IG,
  FreqRISE) vs. ≈ 3–7 bins for the frequency model (IG, Occlusion). Paired
  Wilcoxon p < 0.001 in all 8 comparisons (`tests.csv`).
* **Agreement:** cross-model Spearman ρ between −0.09 and 0.38; within the
  frequency model IG vs. Occlusion ρ = 0.79–0.89.
* **Energy bias:** the frequency model's explanations largely reproduce the input's
  power spectrum (ρ with |X|² = 0.59–0.93). In the deletion test they are only
  marginally better than deleting bins by energy (ECG200 Occlusion: p = 0.97, no
  difference). Both IG and Occlusion use a zero baseline, i.e. "relevance ∝ input
  magnitude", and a zero-insertion deletion test rewards exactly that.
* **Faithfulness on the time model:** FreqRISE is the only explanation that clearly
  beats the energy order (ECG200: Δ-AUC −0.48 vs. −0.10). The FFT of IG is
  barely better than random. It describes the frequency content of the
  *attribution map*, not which frequencies the model uses.
* **Bonus metrics:** the frequency model's explanations look much sparser (Gini
  0.75–0.95 vs. 0.28–0.42) and simpler (entropy 1.5–2.7 vs. 3.7–4.0). Given the energy
  bias, this reflects how concentrated the signal's energy is more than how
  concentrated the model's reasoning is.

Figures: `results/project1_time_vs_frequency/figures/metric_summary.png` and
`<dataset>/figures/*.png`.

### Limitations

Only 40 test series per dataset, one architecture (FCN) and one seed. Zeroing bins
creates out-of-distribution inputs (the time model's probability can flip below 0.5,
see the ECG200 FreqRISE curve). The frequency is given in cycles per series because
neither dataset has a documented sampling rate.

## Reproduce

```bash
python -m venv .venv            # Python 3.12 or 3.13
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python run_project.py --conf configs/project1.yaml
```

All seeds derive from `seed` in the config. A full run takes a few minutes on a CPU
(the UCR download is cached in `cache/`).

## Output (`results/project1_time_vs_frequency/`)

```
config.yaml                 copy of the config used
xai4tsc.log, freqxai.log    full logs
models.csv                  test accuracy / F1 / AUC per dataset and domain
metrics_per_sample.csv      every score for every test series
metrics_summary.csv         mean ± std per dataset / model / explainer
agreement.csv               pairwise Spearman and top-k overlap
figures/metric_summary.png
<dataset>/
  time/splits/              the split (npy + json)
  frequency/splits/         its rFFT version
  <domain>/FCN_epoch_*.pt   best checkpoint (+ config json, training curves, ROC, confusion matrix)
  <domain>/explanations/<id>/exp_values.npy, bin_relevance.npy, plots/
  figures/                  mean_relevance_per_bin, agreement_matrix, deletion_curves, examples
```

## Code

| File | Purpose |
|---|---|
| `run_project.py` | CLI entry point |
| `configs/project1.yaml` | datasets, split, model, training, explainers, metrics |
| `src/freqxai/transforms.py` | time ↔ frequency transform, harmonisation to per-bin relevance |
| `src/freqxai/pipeline.py` | data → train → explain → evaluate, using the XAI4TSC API |
| `src/freqxai/analysis.py` | agreement measures and the frequency deletion test |
| `src/freqxai/plots.py` | figures |

## References

* Wang, Yan, Oates (2017). Time series classification from scratch with deep neural networks. IJCNN.
* Sundararajan, Taly, Yan (2017). Axiomatic attribution for deep networks. ICML.
* Rezaei, Liu (2024). Explanation Space: A New Perspective into Time Series Interpretability. arXiv:2409.01354.
* Brüsch et al. (2025). FreqRISE: Explaining time series using frequency masking.
* Chalasani et al. (2020). Concise explanations of neural networks using adversarial training. ICML.
* Dau et al. (2018). The UCR Time Series Archive. arXiv:1810.07758.
