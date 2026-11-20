# Project 1 – XAI for Time Series Classification

**Research question:** Do explanations in the frequency domain depend on whether the
model was trained on time or on frequency data?

Built on the [XAI4TSC](https://github.com/TimeXAIgroup/XAI4TSC) package API
(datasets, FCN, training, explainers, Quantus metrics), pinned to commit
`4495671`.

**Short answer (FCN: 5 seeds, ResNet: 3 seeds, 2 datasets, 40 test series each):**
yes, for the explanation paths that start in the time domain, but the choice of the
explanation *method* changes the explanation at least as much as the training domain.
The spectrum-based methods largely describe the input spectrum rather than the model:
they change little when the trained weights are replaced by random ones. The details
and the robustness of each claim are in [Results](#results).

## Design

### The research-question diagram

| Output in the slide diagram | Implementation (path id) |
|---|---|
| time-domain explanation | Integrated Gradients on the time input (`IG_time`) |
| frequency-domain explanation, time model, **transformed** | IG relevance in time, transformed with the rFFT: XAI4TSC `Frequency` wrapper (`IG_fft`) |
| frequency-domain explanation, time model, **direct** | FreqRISE on the rFFT bins (`FreqRISE`) |
| frequency-domain explanation, **frequency-input model** | IG (`IG_spec`) and Occlusion (`Occlusion_spec`) on the spectrum |
| sanity baseline | XAI4TSC `Random_Frequency` (`Random`) |

"Direct" can be read in two ways: a method that perturbs the frequencies of the time
model's input (FreqRISE), or a gradient/occlusion method applied to the time model
through its spectrum (`IG_spec`, `Occlusion_spec` on the wrapped time model, see
below). Both readings are run, so both are covered by the results.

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
  validation loss; ResNet (same paper) as a second architecture for the robustness check.
  Both come from the XAI4TSC model registry, the architecture is a config value.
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
| Model randomisation (Adebayo et al. 2018) | Every path once more on an untrained copy of the model, same classes: does the explanation change? | `randomization_rho` (1 = unchanged) |
| Mean baseline | IG / Occlusion with the mean training input instead of 0 as reference | paths `*_mean`, own Holm family |
| Both models correct | every comparison also on the series both models classify correctly | `agreement_per_sample.csv` |

Paired Wilcoxon tests over the 40 test series, Holm-corrected per dataset (main paths
and baseline variants as separate families), with direction and rank-biserial effect
size *r* (`tests.csv`). A finding is called **robust** below only if it is
Holm-significant in the same direction in every seed
(`results/seeds_summary*/tests_across_seeds.csv`).

## Results

**Main experiment:** FCN, five seeds (2026–2030). **Robustness check:** ResNet, three
seeds (2026–2028, `configs/project1_resnet.yaml`). Each seed draws its own split,
trains its own four models and explains its own 40 test series. Values: mean over the
seeds, range in brackets. Figures: `results/seeds_summary/seeds_*.png` (FCN) and
`results/seeds_summary_resnet/` (ResNet).

| Dataset | FCN time | FCN frequency | ResNet time | ResNet frequency |
|---|---|---|---|---|
| GunPoint | 1.000 | 0.980 [0.950–1.000] | 0.992 | 0.983 |
| ECG200 | 0.860 [0.825–0.900] | 0.890 [0.850–0.950] | 0.800 [0.675–0.875] | 0.850 [0.775–0.925] |

### 1. Domain vs. method (`seeds_domain_vs_method.png`)

Mean Spearman ρ between the explanations of the time and the frequency model for the
same path, compared with two references:

| | FCN GunPoint | FCN ECG200 | ResNet GunPoint | ResNet ECG200 |
|---|---|---|---|---|
| transformed (IG → FFT) | 0.36 [0.14–0.48] | 0.10 [−0.07–0.43] | 0.50 | 0.36 |
| direct (FreqRISE) | 0.17 [0.05–0.35] | 0.33 [0.15–0.46] | 0.25 | 0.35 |
| freq. input (IG) | 0.67 [0.58–0.77] | 0.78 [0.69–0.83] | 0.83 | 0.84 |
| freq. input (Occlusion) | 0.68 [0.60–0.73] | 0.68 [0.61–0.76] | 0.70 | 0.72 |
| *same model, other path* | 0.45 [0.34–0.50] | 0.40 [0.35–0.49] | 0.41 | 0.43 |
| *FreqRISE vs. itself, other mask seed (time / freq. model)* | 0.49 / 0.48 | 0.87 / 0.72 | 0.39 / 0.55 | 0.75 / 0.74 |

* The paths that **start in time** (IG → FFT, FreqRISE) change much more between the
  two models than the paths that start on the spectrum. This holds for both
  architectures.
* FreqRISE is noisy, but its cross-model ρ stays below its own test-retest value
  everywhere, so its domain difference is not just estimator noise.
* **Method before domain:** averaged over all paths, changing the method changes the
  explanation at least as much as changing the training domain. Robust for ResNet on
  both datasets (3/3 seeds); significant in 4/5 seeds for FCN on ECG200 and in only
  1/5 for FCN on GunPoint.
* **Accuracy confound:** restricted to the series both models classify correctly
  (`seeds_summary*/domain_agreement_both_correct.csv`), the cross-domain ρ of every
  path changes by less than 0.02, except FreqRISE on ECG200 (FCN 0.33 → 0.41, ResNet 0.35 → 0.50),
  which is still far below its retest value. The different accuracies of the two
  models do not explain the domain effect.

### 2. Spectrum methods describe the input, not the model (`seeds_energy_rho.png`)

* IG on the spectrum follows the signal energy on **both** models (FCN ρ with \|X\|²:
  0.86 / 0.84 on the *time* model, 0.71 / 0.91 on the frequency model; ResNet 0.86 –
  0.91), Occlusion on the spectrum somewhat less (0.61 – 0.75).
* **Model randomisation:** on an untrained copy of the model the spectrum methods give
  nearly the same explanation (ρ trained vs. random weights: IG 0.63 – 0.83, Occlusion
  0.60 – 0.71, both architectures, zero baseline), and the random-weight explanation
  itself follows the energy (ρ 0.60 – 0.90). By the sanity check of Adebayo et al. (2018) these
  explanations mainly reflect the input spectrum. FreqRISE passes the check
  (ρ −0.27 – 0.28), and so does IG → FFT on the frequency model (≈ 0); IG → FFT on the
  time model only partly (FCN 0.09 – 0.29, ResNet 0.41 – 0.57).
* **Not the zero baseline:** with the mean training input as reference the energy
  coupling of IG on the spectrum barely changes (FCN 0.86 → 0.84, 0.91 → 0.89). Our
  first explanation, that the zero baseline causes the coupling, is therefore not
  supported: even the deviation from the mean spectrum is largest where the energy is.
* **Domain effect in where the relevance sits:** with the FCN, IG → FFT puts much more
  relevance on bins 0–5 for the frequency model (GunPoint 0.35 vs. 0.08, ECG200 0.32
  vs. 0.14; 5/5 seeds, *r* ≈ −1). **This does not replicate with the ResNet** (no
  consistent direction), so it is a property of the FCN, not a general result.

### 3. Faithfulness (`seeds_dAUC_zero.png`, `seeds_dAUC_train_mean.png`)

Deleting bins in the order of the signal energy is a strong, model-free reference
(FCN Δ-AUC with fill 0: −0.09 / −0.12 on GunPoint, −0.21 / −0.16 on ECG200 for time /
frequency model).

* **FreqRISE** is the only path that clearly beats the energy order. Robust on the FCN
  frequency models (GunPoint −0.27, ECG200 −0.27, 5/5 seeds each) and on the ResNet
  GunPoint frequency model (3/3). On the FCN time models it is better on average only
  on ECG200 (−0.39 vs. −0.21, significant in 2/5 seeds); on GunPoint it is as good as
  the energy order (−0.09 vs. −0.09).
* **Spectrum methods (IG, Occlusion)** are about as faithful as the energy order, which
  fits section 2. The one robust exception is Occlusion on the GunPoint FCN frequency
  model (5/5, small gap).
* **IG → FFT** is worse than the energy order on ECG200 (FCN 3–4/5 seeds; ResNet
  frequency model 3/3 with fill 0) and on the ResNet GunPoint frequency model under
  train-mean replacement (3/3). It describes the frequency content of the attribution map, not
  which frequencies the model uses.
* With **training-mean replacement** the advantage mostly disappears. FreqRISE stays
  better only on ECG200: FCN time model (4/5 seeds) and ResNet frequency model (3/3).
  Part of the advantage under fill 0 comes from out-of-distribution inputs.

### 4. Bonus metrics (`seeds_sparseness.png`, `seeds_complexity.png`)

Sparseness and complexity mostly separate the **methods**: spectrum methods give
Gini 0.63–0.94, the time-input methods 0.30–0.71 (the ranges touch, so this is a
tendency, not a clean split). With the FCN the frequency model's explanations are
sparser within every method (e.g. IG → FFT 0.42 → 0.71 on GunPoint); with the ResNet
this is not consistent (e.g. IG → FFT 0.56 → 0.51 on GunPoint). Given section 2, a sparser explanation here is often one that is
concentrated where the energy is, not a better one.

### 5. Checks of the implementation

* **Experiment runner on identical models** (`framework_demo/runner_checkpoint_check.py`):
  the XAI4TSC runner, loading the checkpoints of `run_project.py`, produces identical
  explanations (max. difference 0) and identical Sparseness, Complexity and Frequency
  Perturbation values (the latter under the runner's definition, see
  `framework_demo/README.md`).
* **Saved results vs. saved models** (`framework_demo/checkpoint_consistency.py`, all 8
  runs): re-loading every checkpoint reproduces the test accuracies; the wrapped model
  gives the same probabilities as the original in the other input space (max.
  difference 1.1·10⁻⁶); every path explains the predicted class; bin relevances,
  energy ρ and deletion AUCs are reproduced (max. difference < 10⁻⁸).
* **Fairer deletion reference:** with train-mean replacement, deleting bins in order of
  their deviation from the mean spectrum \|X − X̄\|² instead of \|X\|² lowers the
  reference AUC on ECG200 by 0.01 on average (at most 0.03) and leaves GunPoint
  unchanged. FreqRISE has a lower mean AUC than either reference in the same 15 of 16
  ECG200 model/seed combinations, so the direction of section 3 does not depend on this
  choice (no new significance tests were run for this check).
* **Deterministic:** re-running seed 2026 reproduces the checkpoints and CSVs bit for
  bit, also from a fresh clone with a fresh environment.
* **FreqRISE mask budget** (`framework_demo/freqrise_convergence.csv`, seed 2026 only):
  200 → 1000 mask batches raise the test-retest ρ on the GunPoint time model only from
  0.46 to 0.59 at 6.4× the cost, so 200 are kept. That model hardly reacts to random frequency masks on
  62 % of the test series (`freqrise_mask_sensitivity.csv`), where FreqRISE is least
  stable (retest 0.39 vs. 0.59). On the GunPoint frequency model FreqRISE is also noisy
  (0.48) although the model does react to the masks; the cause is open (possibly the
  coarse 16-cell mask grid).

### Limitations

* Two small binary datasets, 40 test series per seed; FCN with 5 and ResNet with 3
  seeds. One FCN finding (section 2, last point) does not carry over to the ResNet.
* Deleting bins creates inputs the models never saw; the train-mean replacement only
  partly addresses this.
* FreqRISE is noisy on GunPoint (retest ≈ 0.5), which limits how precisely its domain
  difference can be measured there.
* Frequency in cycles per series: neither dataset documents a sampling rate.

## Reproduce

```bash
python -m venv .venv            # Python 3.12 or 3.13
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt  # exact versions: requirements-lock.txt
python tests/test_interfaces.py
python tests/test_analysis.py
python run_project.py --conf tests/smoke.yaml          # 2-minute end-to-end check
python run_project.py --conf configs/project1.yaml     # seed 2026
python run_project.py --conf configs/project1.yaml --seed 2027   # ... up to 2030
python aggregate_seeds.py results/project1_time_vs_frequency results/project1_time_vs_frequency_seed2027 results/project1_time_vs_frequency_seed2028 results/project1_time_vs_frequency_seed2029 results/project1_time_vs_frequency_seed2030 --out results/seeds_summary
python run_project.py --conf configs/project1_resnet.yaml        # ResNet, also --seed 2027 / 2028
```

All random numbers derive from `seed` in the config. One FCN run takes about 25
minutes on a laptop CPU, a ResNet run about 35–50 minutes (the UCR download is cached in `cache/`). On Windows the DataLoader
workers are limited by `dataloader_workers` in the config.

Installing XAI4TSC (from GitHub) and the first download of GunPoint and ECG200 need
internet access. Everything else needed to inspect the results ships with the
repository: the exact splits (`results/*/<dataset>/{time,frequency}/splits/`), the
trained checkpoints (`*.pt`), all explanations' per-bin relevances and all CSVs.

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
    agreement_per_sample.csv    domain agreement per test series, with both_correct flag
    tests.csv                   paired Wilcoxon, Holm (families main / sensitivity), effect size
    freqrise_*.csv              FreqRISE mask budget and mask sensitivity (seed 2026 only)
    figures/metric_summary.png
    <dataset>/
      <domain>/splits/, FCN checkpoint, training curve, ROC, confusion matrix
      <domain>/explanations/<path>/explanation.csv, plots/, exp_values.npy
                                plots/i<index>_c<class>[_freq].png: XAI4TSC relevance plots,
                                renamed to keep paths below the Windows 260-character limit
      figures/research_question_test<i>_class_<c>.png   one series along every path, both models
      figures/domain_vs_method, agreement_matrix, deletion_curves, mean_relevance_per_bin
  project1_resnet[_seed<n>]/    the same for the ResNet
  seeds_summary/, seeds_summary_resnet/
    accuracy_, metrics_, domain_vs_method_, tests_across_seeds.csv
    domain_agreement_both_correct.csv
    seeds_*.png                 the figures used in the slides (seeds_baseline_*: zero vs. mean baseline)
  runner/                       experiment-runner configs' results and the checkpoint cross-check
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
| `configs/project1_resnet.yaml` | the same experiment with ResNet |
| `configs/runner_part*.yaml` | the research-question diagram with the XAI4TSC experiment runner alone |
| `tests/test_interfaces.py` | lossless transform, identical wrapper outputs, gradients |
| `tests/test_analysis.py` | harmonisation, agreement, deletion curve, Holm, paired tests, helpers |
| `tests/smoke.yaml` | two-minute end-to-end run |
| `framework_demo/` | course walkthrough, runner cross-check, FreqRISE diagnostics |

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
