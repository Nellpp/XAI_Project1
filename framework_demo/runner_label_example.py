"""
Which class does the runner's Frequency Perturbation track? One misclassified series.

The explanation explains the class the model predicted. The experiment runner
passes the true test labels to the metric, so for a misclassified series it
follows the probability of a class the explanation is not about. This draws both
curves for the first misclassified ECG200 test series of a run.

    python framework_demo/runner_label_example.py results/project1_time_vs_frequency
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from xai4tsc import FCN
from xai4tsc.evaluation.frequency_evaluate import _perturbation_curve, _zero_replacement
from xai4tsc.utils.fourier_transforms import RFFTransform


def main(run: Path, dataset: str = "ECG200", path: str = "FreqRISE") -> None:
    ds = run / dataset
    x = np.load(ds / "time/splits/test_data.npy").astype(np.float32)
    classes = json.loads((ds / "class_names.json").read_text())
    labels = json.loads((ds / "time/splits/test_labels.json").read_text())
    y_true = np.array([classes.index(d["label"]) for d in labels])
    ckpt = next((ds / "time").glob("FCN_epoch_*.pt"))
    model = FCN(**json.loads(ckpt.with_name(ckpt.stem + "_config.json").read_text())["init_params"])
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()
    exp_dir = ds / "time/explanations" / path
    ev = np.load(exp_dir / "exp_values.npy")
    explained = np.load(exp_dir / "explained_targets.npy")
    i = int(np.flatnonzero(explained != y_true)[0])  # first misclassified series

    def curve(target: int) -> np.ndarray:
        return np.array(_perturbation_curve(model, x[i:i + 1], np.array([target]), ev[i:i + 1], RFFTransform(),
                                            features_in_step=2, perturb_func=_zero_replacement(0.0),
                                            return_aoc=False))[0]

    c_expl, c_true = curve(int(explained[i])), curve(int(y_true[i]))
    steps = np.arange(len(c_expl)) / (len(c_expl) - 1)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(steps, c_expl, color="#2a78d6", lw=2,
            label=f"explained (= predicted) class '{classes[explained[i]]}'  -> run_project.py")
    ax.plot(steps, c_true, color="#d4602a", lw=2, ls="--",
            label=f"true label '{classes[y_true[i]]}'  -> experiment runner")
    ax.set_xlabel("fraction of rFFT bins removed, most relevant first")
    ax.set_ylabel("probability of the tracked class")
    ax.set_ylim(0, 1)
    ax.set_title(f"{dataset} test series {i}, {path}: the model predicts '{classes[explained[i]]}', "
                 f"the label is '{classes[y_true[i]]}'", fontsize=10)
    ax.legend(fontsize=8, loc="center")
    fig.tight_layout()
    out = Path(__file__).with_name("runner_label_example.png")
    fig.savefig(out, dpi=160)
    print(f"series {i}: start p(explained)={c_expl[0]:.3f}, p(true)={c_true[0]:.3f} -> {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
