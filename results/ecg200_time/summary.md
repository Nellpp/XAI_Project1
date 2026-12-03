## Model performance (test split)

| Dataset | Model | Best epoch | Test samples | Accuracy | Sensitivity | Specificity | F1 | AUC | MCC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ECG200 | FCN | 21 | 20 | 0.85 | 1.0 | 0.5 | 0.903 | 0.976 | 0.642 |

## Explanation evaluation

| Dataset | Model | Explainer | Metric | Samples | Score (mean) |
| --- | --- | --- | --- | --- | --- |
| ECG200 | FCN | Integrated_Gradients | Sparseness | 20 | 0.584 |
