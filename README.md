# Project 1 – XAI for Time Series Classification

**Research question:** Do explanations in the frequency domain depend on whether the
model was trained on time or on frequency data?

Built on the [XAI4TSC](https://github.com/TimeXAIgroup/XAI4TSC) package API
(datasets, FCN, training, explainers, Quantus metrics), pinned to commit
`4495671`.

**Short answer (3 seeds × 2 datasets × 40 test series):** yes, but less than a naive
comparison suggests. Part of what looks like a "domain effect" is a property of the
explanation *method*, not of the training domain. The details and the robustness of
each claim are in [Results](#results).

## Design

### The research-question diagram

| Output in the slide diagram | Implementation (path id) |
|---|---|
| time-domain explanation | Integrated Gradients on the time input (`IG_time`) |
| frequency-domain explanation, time model, **transformed** | IG relevance in time, transformed with the rFFT: XAI4TSC `Frequency` wrapper (`IG_fft`) |
| frequency-domain explanation, time model, **direct** | FreqRISE on the rFFT bins (`FreqRISE`) |
| frequency-domain explanation, **frequency-input model** | IG (`IG_spec`) and Occlusion (`Occlusion_spec`) on the spectrum |
| sanity baseline | XAI4TSC `Random_Frequency` (`Random`) |

### Why every path runs on *both* models

If the time model is only explained with `IG_fft`/`FreqRISE` and the frequency model
only with `IG_spec`/`Occlusion_spec`, a difference between the two can come from the
model *or* from the method, and the two cannot be separated. We therefore make each
model readable in both input spaces with a lossless wrapper
(`src/freqxai/interfaces.py`):

* `TimeInterface`: time series → rFFT → frequency model
* `SpectrumInterface`: spectrum → irFFT → time model

The wrappers compute exactly the same function as the wrapped model
(`tests/test_interfaces.py`), so **every path is run on both models**. The paths that
the slide diagram shows are marked *diagram* in the figures; the others are *controls*.
This gives two comparisons with the same unit:

* **domain effect:** same path, time model vs. frequency model
* **method effect:** same model, path A vs. path B

### Group work

As in the "Group Work" slide, each person trains a time model on one dataset and a
frequency model on the other. The explanations of the **same** dataset are compared
across persons (arrows x and y):

|  | Time domain | Frequency domain |
|---|---|---|
| **Person 1** | dataset x = GunPoint | dataset y = ECG200 |
| **Person 2** | dataset y = ECG200 | dataset x = GunPoint |

The assignment is set in `group:` of the config and written to the log
(`[Train] GunPoint: time model (Person 1)`). One run produces all four models.

### Workflow (XAI4TSC "Framework Workflow")

| Stage | Here | Output |
|---|---|---|
| Experiment configuration | `configs/project1.yaml` | `config_source.yaml` (copy) + `config.yaml` (as used) |
| Prepare | load UCR, split once, rFFT of every split | `<dataset>/{time,frequency}/splits/` |
| Train | FCN per domain | checkpoint, test results, ROC, confusion matrix, training curve |
| Explain | XAI4TSC explainers, every path on both models | `<dataset>/<domain>/explanations/<path>/` |
| Evaluate | deletion test, energy coupling, XAI4TSC metrics | `metrics_per_sample.csv`, `metrics_summary.csv` |
| Compare | domain vs. method, paired tests | `agreement.csv`, `domain_vs_method.csv`, `tests.csv`, figures |

The log marks every stage (`[Prepare]`, `[Train]`, `[Explain]`, `[Evaluate]`, `[Compare]`).

### Details

* **Datasets:** GunPoint (T = 150, F = 76 bins) and ECG200 (T = 96, F = 49), both
  200 series / 2 classes from the UCR archive.
* **Split:** 60 / 20 / 20 (stratified), drawn once per seed; the frequency model gets
  the rFFT of exactly the same series.
* **Transform:** `X = rfft(x, norm="ortho")`, input channels `[Re X, Im X]`. Lossless
  (round-trip error ≈ 1e-7 is logged), so both models get the same information.
* **Model:** the same FCN (Wang et al. 2017) for both domains, Adam, early stopping on
  validation loss.
* **Harmonisation:** every frequency explanation becomes one non-negative relevance
  per rFFT bin (`|·|` of complex relevance, `√(Re² + Im²)` for two Re/Im channels).

### Evaluation

| Measure | Question | Note |
|---|---|---|
| Spearman ρ between explanations, with bootstrap CI | Same path on both models vs. same model with another path | `domain_vs_method.csv` |
| Test-retest ρ of FreqRISE (other mask seed) | How much does a stochastic explainer agree with *itself*? This is the ceiling for its cross-model ρ | config `retest:` |
| ρ with the signal power spectrum \|X\|² | Does an explanation just mirror the signal energy? | `energy_rho` |
| Share of relevance in bins 0–5 | Where in the spectrum does the relevance sit? | `low_freq_share` |
| Frequency deletion (MoRF), Δ-AUC to random order | Faithfulness. Bins are replaced by **0** and, as a check, by the **training mean** spectrum. Reference orders: random and by energy \|X\|² | lower = more faithful |
| Sparseness (Gini), Complexity (entropy) | Bonus metrics, XAI4TSC/Quantus, on the harmonised bins | compared *within* one method only |
| Frequency Perturbation AOC | XAI4TSC's own frequency pixel flipping | = 1 − deletion AUC with fill 0, reported as a cross-check |

Paired Wilcoxon tests over the 40 test series, Holm-corrected per dataset, with
direction and rank-biserial effect size *r* (`tests.csv`). A finding is called
**robust** below only if it is Holm-significant in the same direction in all three
seeds (`results/seeds_summary/tests_across_seeds.csv`).

## Results

Three seeds (2026, 2027, 2028). Each seed draws its own split, trains its own four
models and explains its own 40 test series. Values: mean over the seeds, range in
brackets.

| Dataset | Time model acc. | Frequency model acc. |
|---|---|---|
| GunPoint | 1.000 [1.000–1.000] | 0.967 [0.950–0.975] |
| ECG200 | 0.850 [0.825–0.900] | 0.908 [0.875–0.950] |

### 1. Domain vs. method (`seeds_domain_vs_method.png`)

Mean Spearman ρ between the explanations of the time and the frequency model for the
same path, compared with two references:

| | GunPoint | ECG200 |
|---|---|---|
| transformed (IG → FFT) | 0.40 [0.34–0.48] | 0.13 [−0.07–0.43] |
| direct (FreqRISE) | 0.16 [0.05–0.35] | 0.27 [0.15–0.36] |
| freq. input (IG) | 0.63 [0.58–0.72] | 0.80 [0.76–0.83] |
| freq. input (Occlusion) | 0.67 [0.60–0.73] | 0.68 [0.61–0.76] |
| *same model, other path* | 0.48 [0.47–0.50] | 0.40 [0.35–0.49] |
| *FreqRISE vs. itself, other seed (time / freq. model)* | 0.50 / 0.48 | 0.86 / 0.73 |

* The paths that **start in time** (IG → FFT, FreqRISE) change much more between the
  models than the paths that start on the spectrum.
* FreqRISE is noisy (GunPoint retest only ≈ 0.5), but its cross-model ρ stays far below
  its own retest value on both datasets, so its domain difference is not just noise.
* Averaged over all paths, the domain effect is **not** larger than the method effect:
  GunPoint 0 of 3 seeds significant, ECG200 2 of 3 seeds in the *other* direction
  (changing the method changes the explanation more than changing the domain).

### 2. Energy coupling is mainly a method property (`seeds_energy_rho.png`, `seeds_low_freq_share.png`)

* IG on the spectrum follows the signal energy on **both** models (ρ with \|X\|²:
  0.85 / 0.86 on the *time* model, 0.67 / 0.91 on the frequency model). A zero-baseline
  method on a spectrum gives relevance ≈ input magnitude, whichever model is behind it.
* Still a real domain effect, **robust**: for IG → FFT the frequency model puts much
  more relevance on bins 0–5 (GunPoint 0.37 vs. 0.08, ECG200 0.31 vs. 0.14, 3/3 seeds,
  *r* ≈ −1) and couples more strongly to the energy (GunPoint 3/3, ECG200 2/3).
* For IG on the spectrum, more low-frequency relevance on the frequency model is robust
  on GunPoint (0.87 vs. 0.65, 3/3) but not on ECG200 (2/3, one seed reversed).
* FreqRISE shows no robust difference in where the relevance sits (0.27 vs. 0.30,
  0.25 vs. 0.29), although its rankings differ (section 1).

### 3. Faithfulness (`seeds_dAUC_zero.png`, `seeds_dAUC_train_mean.png`)

Deleting bins in the order of the signal energy is a strong, model-free reference
(Δ-AUC with fill 0: −0.09 / −0.13 on GunPoint, −0.20 / −0.15 on ECG200 for time /
frequency model).

* **FreqRISE** is the only path that clearly beats the energy order: on the frequency
  model robustly (GunPoint −0.27, ECG200 −0.26, 3/3 seeds each). On the time model it
  is far better on ECG200 on average (−0.41), but Holm-significant in only 1 of 3
  seeds; on GunPoint it equals the energy order.
* **Spectrum methods (IG, Occlusion)** are about as faithful as the energy order. The
  one robust exception is Occlusion on the GunPoint frequency model (3/3, small gap).
* **IG → FFT** is worse than the energy order on most models and seeds. It describes the
  frequency content of the attribution map, not which frequencies the model uses.
* With **training-mean replacement** almost nothing beats the energy order any more;
  only FreqRISE on ECG200 (time model 2/3, frequency model 1/3 seeds). Part of the
  advantage under fill 0 therefore comes from out-of-distribution inputs.

### 4. Bonus metrics (`seeds_sparseness.png`, `seeds_complexity.png`)

Sparseness and complexity mostly separate the **methods**: spectrum methods give
Gini 0.63–0.94, the time-input methods 0.31–0.75. Within a method the frequency model's
explanations are sparser (e.g. IG → FFT 0.42 → 0.75 on GunPoint, IG on spectrum
0.88 → 0.94), FreqRISE barely changes. Because sparse often means "concentrated where
the energy is", a higher score here is not evidence of a better explanation.

### Limitations

* Two datasets, one architecture (FCN), three seeds, 40 test series per seed.
* The frequency models are not equally accurate as the time models (GunPoint lower,
  ECG200 higher), so part of a domain difference can be a difference in model quality.
* Deleting bins creates inputs the models never saw; the train-mean replacement only
  partly addresses this.
* IG and Occlusion use a zero baseline; other baselines (e.g. mean spectrum) were not
  tested.
* Frequency in cycles per series: neither dataset documents a sampling rate.

## Reproduce

```bash
python -m venv .venv            # Python 3.12 or 3.13
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt  # exact versions: requirements-lock.txt
python tests/test_interfaces.py
python run_project.py --conf configs/project1.yaml
python run_project.py --conf configs/project1.yaml --seed 2027
python run_project.py --conf configs/project1.yaml --seed 2028
python aggregate_seeds.py results/project1_time_vs_frequency results/project1_time_vs_frequency_seed2027 results/project1_time_vs_frequency_seed2028
```

All random numbers derive from `seed` in the config. One run takes about 20 minutes
on a laptop CPU (the UCR download is cached in `cache/`). On Windows the DataLoader
workers are limited by `dataloader_workers` in the config.

### XAI4TSC setup, getting started and experiment runner

[`framework_demo/README.md`](framework_demo/README.md) walks through the course
material step by step: the documentation build, the course's `getting_started.py`
and `getting_started.yaml`, the shipped runner examples, and the project rebuilt
with the experiment runner alone (`configs/runner_part1_time.yaml`,
`configs/runner_part2_frequency.yaml`) as a cross-check of `run_project.py`. On
Windows run the runner with `PYTHONUTF8=1`.

## Output

```
results/
  project1_time_vs_frequency[_seed<n>]/
    config_source.yaml, config.yaml   config file / config as actually used
    xai4tsc.log, freqxai.log, run_console.log
    models.csv                  test accuracy / F1 / AUC per dataset and domain
    metrics_per_sample.csv      every score for every test series
    metrics_summary.csv         mean ± std per dataset / model / path
    agreement.csv               pairwise Spearman and top-10 % Jaccard
    domain_vs_method.csv        same path / other domain vs. same model / other path, + retest
    tests.csv                   paired Wilcoxon, Holm, effect size
    figures/metric_summary.png
    <dataset>/
      <domain>/splits/, FCN checkpoint, training curve, ROC, confusion matrix
      <domain>/explanations/<path>/explanation.csv, plots/, exp_values.npy
                                plots/i<index>_c<class>[_freq].png: XAI4TSC relevance plots,
                                renamed to keep paths below the Windows 260-character limit
      figures/research_question_test<i>_class_<c>.png   one series along every path, both models
      figures/domain_vs_method, agreement_matrix, deletion_curves, mean_relevance_per_bin
  seeds_summary/
    accuracy_, metrics_, domain_vs_method_, tests_across_seeds.csv
    seeds_*.png                 the figures used in the slides
```

## Code

| File | Purpose |
|---|---|
| `run_project.py` | CLI entry point (`--conf`, `--seed`) |
| `aggregate_seeds.py` | summary and figures over several seeds |
| `configs/project1.yaml` | datasets, split, model, training, paths, metrics |
| `src/freqxai/transforms.py` | time ↔ frequency, harmonisation to per-bin relevance |
| `src/freqxai/interfaces.py` | wrappers that let each model read the other input space |
| `src/freqxai/pipeline.py` | prepare → train → explain → evaluate → compare |
| `src/freqxai/analysis.py` | agreement, bootstrap, deletion test, paired tests |
| `src/freqxai/plots.py` | figures |
| `tests/test_interfaces.py` | lossless transform, identical wrapper outputs, gradients |

## References

* Wang, Yan, Oates (2017). Time series classification from scratch with deep neural networks: A strong baseline. IJCNN.
* Sundararajan, Taly, Yan (2017). Axiomatic attribution for deep networks. ICML.
* Zeiler, Fergus (2014). Visualizing and understanding convolutional networks. ECCV (occlusion).
* Brüsch et al. (2025). FreqRISE: Explaining time series using frequency masking. NLDL.
* Rezaei, Liu (2024). Explanation Space: A New Perspective into Time Series Interpretability. arXiv:2409.01354.
* Chalasani et al. (2020). Concise explanations of neural networks using adversarial training. ICML (Gini sparseness).
* Hedström et al. (2023). Quantus: An explainable AI toolkit for responsible evaluation of neural network explanations. JMLR.
* Dau et al. (2018). The UCR Time Series Archive. arXiv:1810.07758.
