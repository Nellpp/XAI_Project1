# Project 1 – XAI for Time Series Classification

Mai-Tam Pham (Person 1) and Nell Patou Parvedy (Person 2)

**Research question:** Do explanations in the frequency domain depend on whether the
model was trained on time or on frequency data?

**Answer:** Yes, for some explanation methods. The explanations of a time model and a
frequency model differ more than those of two models of the same domain that only
differ in their initialisation. The gap is large for the paths that start in the time
domain (IG → FFT, FreqRISE) and small for IG and Occlusion on the spectrum. These two
mostly describe the input spectrum rather than the model: they hardly change when the
trained weights are replaced by random ones. FCN with 5 seeds, ResNet with 3 seeds,
GunPoint and ECG200, 40 test series per seed.

Built on the [XAI4TSC](https://github.com/TimeXAIgroup/XAI4TSC) package (datasets,
FCN/ResNet, training, explainers, Quantus metrics), pinned to commit `4495671`.

## Quick start

```bash
python -m venv .venv                       # Python 3.12 or 3.13
.venv\Scripts\activate                     # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt            # exact versions: requirements-lock.txt
python run_project.py --conf tests/smoke.yaml        # 2-minute end-to-end check
python run_project.py --conf configs/project1.yaml   # main run, seed 2026
```

All commands for the full analysis are under [Reproduce](#reproduce).

## Design

### The research-question diagram

| Output in the slide diagram | Implementation (path id) |
|---|---|
| time-domain explanation | Integrated Gradients on the time input (`IG_time`) |
| frequency explanation, time model, **transformed** | IG in time, then rFFT of the relevance: XAI4TSC `Frequency` wrapper (`IG_fft`) |
| frequency explanation, time model, **direct** | FreqRISE on the rFFT bins (`FreqRISE`) |
| frequency explanation, **frequency model** | IG (`IG_spec`) and Occlusion (`Occlusion_spec`) on the spectrum |
| sanity baseline | XAI4TSC `Random_Frequency` (`Random`) |

### Every path runs on both models

If the time model is only explained with `IG_fft`/`FreqRISE` and the frequency model only
with `IG_spec`/`Occlusion_spec`, a difference can come from the model or from the method.
To separate the two, each model can read the other input space through a lossless
wrapper (`src/freqxai/interfaces.py`):

* `TimeInterface`: time series → rFFT → frequency model
* `SpectrumInterface`: spectrum → inverse rFFT → time model

The wrapped model computes exactly the same function (`tests/test_interfaces.py`), so
every path runs on both models and we get two comparisons:

* **domain effect:** same path, time model vs. frequency model
* **method effect:** same model, path A vs. path B

### Group work

As on the "Group Work" slide, each person trains a time model on one dataset and a
frequency model on the other, and the explanations of the same dataset are compared:

|  | Time domain | Frequency domain |
|---|---|---|
| **Person 1** | GunPoint | ECG200 |
| **Person 2** | ECG200 | GunPoint |

The assignment is set in `group:` of the config and shows up in the log
(`[Train] GunPoint: time model (Person 1)`). One run of `run_project.py` trains all four
models.

Person 2's first draft is kept as well: `configs/ecg200_time.yaml` runs the ECG200 time
model (FCN, IG, Sparseness) with the XAI4TSC experiment runner, and
`summarize_results.py` writes `results/ecg200_time/summary.md`. It uses the runner's
80/10/10 split, so its numbers are not comparable with the 60/20/20 runs. The committed
results come from Person 2's environment (torch 2.15, numpy 2.5, a newer XAI4TSC
commit); with `requirements.txt` the same config gives accuracy 0.90 instead of 0.85
and Sparseness 0.62 instead of 0.58. Each environment is deterministic on its own.

```bash
PYTHONUTF8=1 PYTHONPATH=XAI4TSC python -m experiment_runner --conf configs/ecg200_time.yaml
python summarize_results.py results/ecg200_time
```

(needs the XAI4TSC clone described in `framework_demo/README.md`; overwrites
`results/ecg200_time/`)

### Pipeline

`run_project.py` follows the XAI4TSC framework workflow. The log marks every stage.

| Stage | What happens | Output |
|---|---|---|
| Configuration | `configs/project1.yaml` | `config_source.yaml`, `config.yaml` (as used) |
| `[Prepare]` | load UCR data, split once, rFFT of every split | `<dataset>/{time,frequency}/splits/` |
| `[Train]` | the same FCN on each domain | checkpoint, test results, ROC, confusion matrix, training curve |
| `[Explain]` | XAI4TSC explainers, every path on both models | `<dataset>/<domain>/explanations/<path>/` |
| `[Evaluate]` | deletion test, energy coupling, XAI4TSC metrics | `metrics_per_sample.csv`, `metrics_summary.csv` |
| `[Compare]` | domain vs. method, paired tests | `agreement.csv`, `domain_vs_method.csv`, `tests.csv`, figures |

### Setup details

* **Data:** GunPoint (T = 150, F = 76 bins) and ECG200 (T = 96, F = 49), 200 series and
  2 classes each, UCR archive.
* **Split:** 60/20/20, stratified, drawn once per seed with XAI4TSC's `split`. The
  frequency model gets the rFFT of the same series. Like the course's `getting_started`
  example we re-split the 200 series, because the UCR split has no validation set for
  early stopping and only 50 training series for GunPoint. Accuracies are therefore not
  comparable with UCR benchmark tables.
* **Transform:** `X = rfft(x, norm="ortho")`, input channels `[Re X, Im X]`. The round
  trip error (about 1e-7) is logged, so both models get the same information.
* **Model:** the same FCN (Wang et al. 2017) for both domains, Adam, early stopping on
  the validation loss. ResNet from the same paper as a second architecture.
* **One relevance per bin:** every frequency explanation is reduced to one
  non-negative value per rFFT bin: `|·|` for complex relevance, `√(Re² + Im²)` for the
  two Re/Im channels.

## Evaluation

| Measure | Question |
|---|---|
| Spearman ρ between explanations (bootstrap CI) | same path on both models vs. same model with another path |
| Second model per domain, other initialisation (`model_variance.py`) | is the domain effect larger than training noise? |
| FreqRISE retest (other mask seed) | how well does a random-mask method agree with itself? |
| ρ with the power spectrum \|X\|² | does an explanation just mirror the signal energy? |
| Model randomisation (Adebayo et al. 2018) | does the explanation change when the weights are random? |
| Mean baseline for IG/Occlusion (paths `*_mean`) | does the zero baseline cause the energy coupling? |
| Frequency deletion, most relevant first | faithfulness; bins replaced by 0 and by the training-mean spectrum, compared with random order and energy order |
| Sparseness (Gini), Complexity (entropy) | bonus metrics from XAI4TSC/Quantus, compared within one method |
| XAI4TSC Frequency Perturbation | cross-check of our deletion test (≈ 1 − deletion AUC with fill 0) |
| Series both models classify correctly | does the accuracy difference explain the domain effect? |

**Statistics.** Paired Wilcoxon tests over the 40 test series, Holm-corrected per dataset,
with rank-biserial effect size *r* (`tests.csv`). These tests say whether an effect holds
for one pair of trained models. Across seeds we only count: a finding is called
**robust** if it is Holm-significant in the same direction in every seed
(`results/seeds_summary*/tests_across_seeds.csv`). This is a consistency criterion, not a
test: even 5 of 5 seeds in the same direction give only p = 0.0625 in a sign test.

## Results

FCN with seeds 2026–2030 is the main experiment, ResNet with seeds 2026–2028
(`configs/project1_resnet.yaml`) the robustness check. Each seed draws its own split and
trains its own models. Values are means over seeds, FCN ranges over seeds in brackets.
Figures: `results/seeds_summary/seeds_*.png` (FCN), `results/seeds_summary_resnet/`
(ResNet).

Test accuracy:

| Dataset | FCN time | FCN frequency | ResNet time | ResNet frequency |
|---|---|---|---|---|
| GunPoint | 1.000 | 0.980 [0.950–1.000] | 0.992 [0.975–1.000] | 0.983 [0.975–1.000] |
| ECG200 | 0.860 [0.825–0.900] | 0.890 [0.850–0.950] | 0.800 [0.675–0.875] | 0.850 [0.775–0.925] |

### 1. Domain effect (`seeds_domain_vs_method.png`)

Mean Spearman ρ between the explanations of the time and the frequency model
(cross-domain) vs. two models of the same domain with another initialisation. In
brackets: seeds in which the cross-domain ρ is Holm-significantly lower
(`seeds_summary*/model_variance_across_seeds.csv`).

| | FCN GunPoint | FCN ECG200 | ResNet GunPoint | ResNet ECG200 |
|---|---|---|---|---|
| IG → FFT | 0.36 vs. 0.70 (5/5) | 0.10 vs. 0.57 (5/5) | 0.50 vs. 0.64 (2/3) | 0.36 vs. 0.71 (3/3) |
| FreqRISE | 0.17 vs. 0.93 (5/5) | 0.33 vs. 0.75 (5/5) | 0.25 vs. 0.87 (3/3) | 0.35 vs. 0.70 (3/3) |
| IG spectrum | 0.67 vs. 0.86 (5/5) | 0.78 vs. 0.87 (5/5) | 0.83 vs. 0.84 (1/3) | 0.84 vs. 0.88 (3/3) |
| Occlusion spectrum | 0.68 vs. 0.84 (5/5) | 0.68 vs. 0.81 (5/5) | 0.70 vs. 0.76 (1/3) | 0.72 vs. 0.81 (3/3) |

* Two models of the same domain agree clearly more than a time and a frequency model,
  so the domain effect is not just training noise. The gap is largest for the paths
  that start in time. Exception: ResNet on GunPoint, where only FreqRISE shows the
  effect in every seed.
* FreqRISE agrees with itself only at ρ 0.39–0.87 when the masks change. All model
  comparisons therefore use the same masks for both models, and the fair reference is
  the same-domain value above (0.70–0.93).
* Changing the method changes the explanation at least as much as changing the domain
  (same model, other path: ρ 0.40–0.45). Robust for the ResNet (3/3 seeds), in 4/5
  seeds for FCN ECG200, in 1/5 for FCN GunPoint.
* On the series both models classify correctly, the cross-domain ρ changes by less than
  0.02, except FreqRISE on ECG200 (FCN 0.33 → 0.41, ResNet 0.35 → 0.50). The different
  accuracies do not explain the effect.

### 2. Spectrum methods describe the input (`seeds_energy_rho.png`)

* IG on the spectrum follows the signal energy on both models (FCN ρ with \|X\|² 0.71 –
  0.91, ResNet 0.86 – 0.91), Occlusion somewhat less (0.61 – 0.75).
* **Model randomisation:** with random weights, IG and Occlusion on the spectrum give
  nearly the same explanation (ρ trained vs. random: IG 0.63 – 0.83, Occlusion 0.60 –
  0.71). By the sanity check of Adebayo et al. (2018) they mainly reflect the input.
  FreqRISE passes (ρ −0.27 – 0.28), IG → FFT passes on the frequency model and only
  partly on the time model (FCN 0.09 – 0.29, ResNet 0.41 – 0.57).
* **Not the zero baseline:** with the mean training input as reference, the energy
  coupling of IG on the spectrum changes by at most 0.03 (FCN). Our first guess, that
  the zero baseline causes it, is not supported.
* With the FCN, IG → FFT puts more relevance on bins 0–5 for the frequency model
  (GunPoint 0.35 vs. 0.08, ECG200 0.32 vs. 0.14, 5/5 seeds). This does not replicate
  with the ResNet, so it is a property of the FCN, not a general result.

### 3. Faithfulness (`seeds_dAUC_zero.png`, `seeds_dAUC_train_mean.png`)

Deleting bins in order of their energy is a strong reference that needs no model (FCN
Δ-AUC with fill 0: −0.09 / −0.12 on GunPoint, −0.21 / −0.16 on ECG200, time / frequency
model). An explanation that only matches it adds nothing a look at the spectrum would
not give.

* **Fill 0:** FreqRISE beats the energy order on the FCN frequency models (−0.27 on both
  datasets, 5/5 seeds) and on the ResNet GunPoint frequency model (3/3). On the FCN time
  models only on ECG200, and only in 2/5 seeds.
* IG and Occlusion on the spectrum are about as faithful as the energy order. IG → FFT
  is worse than the energy order on ECG200 (FCN 3–4/5 seeds, ResNet frequency model 3/3).
* **Fill = training mean:** most advantages disappear. FreqRISE stays better only on
  ECG200 (FCN time model 4/5 seeds, ResNet frequency model 3/3).
* FreqRISE itself masks with zeros, so the zero-fill test favours it, and spectra full of
  zeros are inputs the models never saw. A faithfulness result only holds together with
  its replacement value.

### 4. Bonus metrics (`seeds_sparseness.png`, `seeds_complexity.png`)

Sparseness and Complexity mainly separate the methods: spectrum methods give Gini
0.63–0.94, the time-input methods 0.30–0.71. With the FCN the frequency model's
explanations are sparser within every method (e.g. IG → FFT 0.42 → 0.71 on GunPoint),
with the ResNet not consistently. Given section 2, a sparser explanation here is often
one that sits where the energy is, not a better one.

### 5. Checks of the implementation

* The XAI4TSC experiment runner, loading our checkpoints, produces identical
  explanations (`framework_demo/runner_checkpoint_check.py`).
* Re-loading every checkpoint reproduces accuracies, bin relevances and deletion AUCs;
  the wrapped models give the same probabilities as the originals (max. difference
  1.1·10⁻⁶; `framework_demo/checkpoint_consistency.py`).
* IG with 64 steps: completeness error below 0.5 % of the output difference (median),
  256 steps give the same ranking (`framework_demo/ig_completeness.py`).
* FreqRISE with 1000 instead of 200 mask batches raises its retest ρ on the GunPoint
  time model only from 0.46 to 0.59 at 6.4× the cost, so 200 are kept
  (`framework_demo/freqrise_convergence.csv`).
* Re-running seed 2026 reproduces checkpoints and CSVs bit for bit in the same
  environment (`requirements-lock.txt`).

### Planned vs. added

The first version (commit `883e5c8`) explained each model with a different method, so
method and domain could not be separated; it was replaced by the design above
(`36981ed`). The mean baseline, model randomisation, both-correct subset, more seeds,
ResNet, the second model per domain and the FreqRISE diagnostics were added after the
first results to test our own explanations. They are checks, not tests planned in
advance. Measures computed but not discussed (spectral centroid, top-k Jaccard) are in
`metrics_summary.csv` and `agreement.csv`.

### Limitations

* Two small binary datasets, 40 test series per seed, 5 (FCN) or 3 (ResNet) seeds.
* Deleting bins creates inputs the models never saw; the training-mean replacement only
  partly addresses this. Only most-relevant-first deletion was tested.
* FreqRISE is noisy on GunPoint (retest about 0.5).
* The frequency model reads Re and Im as channels. A model on magnitude and phase may
  learn a different strategy.
* The series are z-normalised, so bin 0 is close to zero; it is still included in the
  energy measures. Neither dataset documents a sampling rate, so frequencies are in
  cycles per series.
* `IG_time` is exported and plotted but not compared, because the question is about
  frequency explanations.

## Reproduce

```bash
python tests/test_interfaces.py
python tests/test_analysis.py
python run_project.py --conf configs/project1.yaml                  # seed 2026
python run_project.py --conf configs/project1.yaml --seed 2027      # ... up to 2030
python aggregate_seeds.py results/project1_time_vs_frequency results/project1_time_vs_frequency_seed2027 results/project1_time_vs_frequency_seed2028 results/project1_time_vs_frequency_seed2029 results/project1_time_vs_frequency_seed2030 --out results/seeds_summary
python run_project.py --conf configs/project1_resnet.yaml           # ResNet, also --seed 2027 / 2028
python aggregate_seeds.py results/project1_resnet results/project1_resnet_seed2027 results/project1_resnet_seed2028 --out results/seeds_summary_resnet
python model_variance.py results/project1_time_vs_frequency         # + the other runs, ~20 min per FCN run
python model_variance.py <all FCN runs> --summary results/seeds_summary
python model_variance.py <all ResNet runs> --summary results/seeds_summary_resnet
```

All random numbers derive from `seed` in the config. One FCN run takes about 25–50
minutes on a laptop CPU, a ResNet run about 35–50 minutes. Installing XAI4TSC and the
first download of the datasets need internet; the download is cached in `cache/`. On
Windows, `dataloader_workers: 0` in the config avoids a DataLoader error.

The repository already contains everything needed to inspect the results: splits,
trained checkpoints (`*.pt`), per-bin relevances, logs and all CSVs.

[`framework_demo/README.md`](framework_demo/README.md) documents the XAI4TSC setup of
the course, the `getting_started` example and the same experiment built with the
experiment runner only (`configs/runner_part*.yaml`).

## Output

```
results/
  project1_time_vs_frequency[_seed<n>]/       FCN runs
    config_source.yaml, config.yaml
    xai4tsc.log, freqxai.log, run_console.log
    models.csv                  test accuracy / F1 / AUC per dataset and domain
    metrics_per_sample.csv      every score for every test series
    metrics_summary.csv         mean ± std per dataset / model / path
    agreement.csv               pairwise Spearman and top-10 % Jaccard
    domain_vs_method.csv        domain effect, method effect, retest
    tests.csv                   paired Wilcoxon with Holm correction and effect size
    model_variance*.csv         second model per domain (training noise)
    <dataset>/
      <domain>/splits/, checkpoint, training curve, ROC, confusion matrix
      <domain>/explanations/<path>/explanation.csv, exp_values.npy, plots/
      figures/research_question_test<i>_class_<c>.png   one series along every path, both models
  project1_resnet[_seed<n>]/    the same for the ResNet
  seeds_summary/, seeds_summary_resnet/      tables and figures over seeds (used in the slides)
  runner/                       experiment-runner results and the checkpoint cross-check
  ecg200_time/                  Person 2's runner run
```

XAI4TSC plot names are shortened (`i<index>_c<class>[_freq].png`) to stay below the
Windows path limit of 260 characters.

## Code

| File | Purpose |
|---|---|
| `run_project.py` | entry point (`--conf`, `--seed`) |
| `configs/project1.yaml` | datasets, split, model, training, paths, metrics, group split |
| `configs/project1_resnet.yaml` | the same experiment with ResNet |
| `src/freqxai/transforms.py` | time ↔ frequency, one relevance per bin |
| `src/freqxai/interfaces.py` | wrappers that let each model read the other input space |
| `src/freqxai/pipeline.py` | prepare → train → explain → evaluate → compare |
| `src/freqxai/analysis.py` | agreement, bootstrap, deletion test, paired tests |
| `src/freqxai/plots.py` | figures |
| `aggregate_seeds.py` | tables and figures over seeds |
| `model_variance.py` | second model per domain with another initialisation |
| `summarize_results.py`, `configs/ecg200_time.yaml` | Person 2's runner run |
| `configs/runner_part*.yaml` | the experiment with the XAI4TSC runner only |
| `tests/` | unit tests (transform, wrappers, analysis) and a 2-minute smoke config |
| `framework_demo/` | course setup, runner cross-check, FreqRISE diagnostics |

## References

* Wang, Yan, Oates (2017). Time series classification from scratch with deep neural networks: A strong baseline. IJCNN.
* Sundararajan, Taly, Yan (2017). Axiomatic attribution for deep networks. ICML.
* Adebayo, Gilmer, Muelly, Goodfellow, Hardt, Kim (2018). Sanity checks for saliency maps. NeurIPS.
* Zeiler, Fergus (2014). Visualizing and understanding convolutional networks. ECCV (occlusion).
* Brüsch et al. (2025). FreqRISE: Explaining time series using frequency masking. NLDL.
* Rezaei, Liu (2024). Explanation Space: A New Perspective into Time Series Interpretability. arXiv:2409.01354.
* Chalasani et al. (2020). Concise explanations of neural networks using adversarial training. ICML (Gini sparseness).
* Hedström et al. (2023). Quantus: An explainable AI toolkit for responsible evaluation of neural network explanations. JMLR.
* Dau et al. (2018). The UCR Time Series Archive. arXiv:1810.07758.
