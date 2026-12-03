"""
Summarize the results of one experiment-runner run as clean tables.

Reads ``models.csv`` (model performance) and ``metrics.csv`` (explanation
scores) from a results folder and produces:

* a readable table printed in the terminal,
* ``summary.md``   - the same tables in Markdown (for the README),
* ``summary.png``  - an image of the tables (for the slides).

Usage (from the root of the group repository)::

    python summarize_results.py results/ecg200_time
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Columns kept from models.csv, and how they are displayed.
MODEL_COLUMNS = {
    "dataset": "Dataset",
    "model": "Model",
    "epoch": "Best epoch",
    "samples": "Test samples",
    "accuracy": "Accuracy",
    "sensitivity": "Sensitivity",
    "specificity": "Specificity",
    "f1": "F1",
    "auc": "AUC",
    "mcc": "MCC",
}

# Columns kept from metrics.csv, and how they are displayed.
METRIC_COLUMNS = {
    "dataset": "Dataset",
    "model": "Model",
    "explainer": "Explainer",
    "metric": "Metric",
    "samples": "Samples",
    "score": "Score (mean)",
}


def to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a Markdown table (no extra dependency needed)."""
    header = "| " + " | ".join(df.columns) + " |"
    separator = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.values]
    return "\n".join([header, separator, *rows])


def load_tables(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and tidy models.csv and metrics.csv from a results folder."""
    models = pd.read_csv(results_dir / "models.csv")
    metrics = pd.read_csv(results_dir / "metrics.csv")

    models = models[list(MODEL_COLUMNS)].rename(columns=MODEL_COLUMNS)

    metrics = metrics[list(METRIC_COLUMNS)].rename(columns=METRIC_COLUMNS)

    # Round the scores so the tables stay readable.
    for col in ["Accuracy", "Sensitivity", "Specificity", "F1", "AUC", "MCC"]:
        models[col] = models[col].round(3)
    metrics["Score (mean)"] = metrics["Score (mean)"].round(3)
    return models, metrics


def save_png(models: pd.DataFrame, metrics: pd.DataFrame, path: Path) -> None:
    """Draw both tables one under the other and save them as a PNG."""
    rows = [len(models) + 1, len(metrics) + 1]  # +1 for the header row
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(12, 0.45 * sum(rows) + 1.2),
        gridspec_kw={"height_ratios": rows},
    )
    for ax, df, title in [
        (axes[0], models, "Model performance (test split)"),
        (axes[1], metrics, "Explanation evaluation"),
    ]:
        ax.axis("off")
        ax.set_title(title, loc="left", fontweight="bold")
        table = ax.table(
            cellText=df.astype(str).values,
            colLabels=df.columns,
            cellLoc="center",
            bbox=[0, 0, 1, 1],  # fill the whole axis: no empty gap
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.auto_set_column_width(list(range(len(df.columns))))
        for (row, _), cell in table.get_celld().items():
            if row == 0:  # header row
                cell.set_facecolor("#e8e8e8")
                cell.set_text_props(fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(results_dir: str) -> None:
    """Print the tables and write summary.md and summary.png."""
    results = Path(results_dir)
    models, metrics = load_tables(results)

    print("\nModel performance (test split)")
    print(models.to_string(index=False))
    print("\nExplanation evaluation")
    print(metrics.to_string(index=False))

    md = (
        "## Model performance (test split)\n\n"
        + to_markdown(models)
        + "\n\n## Explanation evaluation\n\n"
        + to_markdown(metrics)
        + "\n"
    )
    (results / "summary.md").write_text(md, encoding="utf-8")
    save_png(models, metrics, results / "summary.png")
    print(f"\nSaved {results / 'summary.md'} and {results / 'summary.png'}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python summarize_results.py <results folder>")
    main(sys.argv[1])