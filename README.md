# Breast Cancer Classifier

[![Verification](https://github.com/SSaiSathvik/Breast-Cancer-Classifier/actions/workflows/check.yml/badge.svg)](https://github.com/SSaiSathvik/Breast-Cancer-Classifier/actions/workflows/check.yml) ![Stack](https://img.shields.io/badge/Python-TensorFlow%20%C2%B7%20Keras-494484) [![Validation results](https://img.shields.io/badge/Validation%20results-166564)](#five-fold-cross-validation)

**Keras averaged 97.1% accuracy across five folds** on the 455 development samples. On one separate held-out split, Keras classified **113/114** correctly and logistic regression classified **112/114** correctly.

Both models missed the same malignant sample. One additional false positive accounted for the difference. On a small, well-studied dataset like Wisconsin Diagnostic Breast Cancer (569 samples, 30 numeric features), a one-case difference offers little evidence that the neural network generalizes better.

## Held-out results

| Metric | Keras network | Logistic regression |
|---|---:|---:|
| Accuracy | 99.12% | 98.25% |
| Sensitivity | 97.62% | 97.62% |
| Specificity | 100.00% | 98.61% |
| Precision | 100.00% | 97.62% |
| F1 | 98.80% | 97.62% |
| ROC AUC | 0.9954 | 0.9960 |
| Average precision | 0.9940 | 0.9945 |

Malignant is the positive class. Both models use a fixed 0.5 threshold. The network correctly classified 41 of 42 malignant and 72 of 72 benign cases. Logistic regression had slightly higher ROC AUC across thresholds.

![Test confusion matrix, training and validation loss, ROC and precision-recall curves](results/evaluation.svg)

[Predictions by row](results/predictions.csv) · [Metrics](results/metrics.json) · [Epoch history](results/history.csv) · [Data and attribution](data/README.md)

## Experiment design

- **Data:** 569 rows from the [UCI dataset](https://doi.org/10.24432/C5DW2B), distributed here under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Inputs are measurements derived from digitized samples. The model accepts numeric features only.
- **Split:** Stratified sampling with seed 42 reserves 114 test rows, then separates 364 training and 91 validation rows. Row numbers, split names and labels are excluded from inputs.
- **Preprocessing:** Each model fits its own normalization statistics using the training rows. The neural network includes its normalization layer in the saved model.
- **Network:** 32 ReLU units, 20% dropout, 16 ReLU units and a sigmoid output. Adam uses a learning rate of 0.001 with binary cross-entropy and batches of 32.
- **Selection:** Early stopping restored epoch 36 after ten epochs without lower validation loss. The test set was scored after selection. The baseline uses standardized features and logistic regression with default regularization.

## Reproduce the experiment

Use Python 3.12 in a fresh environment. From the repository root on Windows PowerShell, run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -v
python train.py
python plots.py
python predict.py 73
```

On Linux or macOS, activate the environment with `source .venv/bin/activate`. The [CSV](data/wisconsin.csv) is included. To regenerate it from scikit-learn, run `python dataset.py` before training.

Training writes `results/classifier.keras` locally and replaces the saved metrics, predictions and history. Run the tests again to check the regenerated outputs. CI verifies the published data, held-out row membership, metric calculations, threshold behavior and epoch selection without retraining. Two CPU runs in the same environment produced identical predictions. Different environments may produce slightly different results.

## Five-fold cross-validation

Across five stratified folds, mean accuracy was **97.14%** (range 94.51–100%), mean sensitivity was **95.29%** and mean ROC AUC was **0.9901**. These results measure variation within the 455 development rows. The 114 final test cases remain outside every fold.

Each fold predicts 91 unseen development rows. The other 364 rows are split again for training and early stopping. Normalization uses only the inner training subset. Run `python validate.py` to regenerate [fold scores](results/folds.csv), [out-of-fold predictions](results/out_of_fold.csv) and [permutation importance](results/importance.csv).

### Which measurements influenced the network?

| Feature shuffled | Mean ROC AUC decrease | SD across folds |
|---|---:|---:|
| Worst texture | 0.00450 | 0.00476 |
| Mean texture | 0.00399 | 0.00285 |
| Worst radius | 0.00278 | 0.00230 |
| Worst perimeter | 0.00219 | 0.00157 |

Each feature was shuffled ten times within each outer validation fold. A larger decrease means predictions depended more on that measurement. Correlated measurements can substitute for each other. The fold variation is large enough that the exact ranking is uncertain.

## Inspect the error

The command above scores row 73, the false negative in the saved run. The network assigned a malignant score of 0.0191 to a malignant sample. This illustrates why high accuracy on one small benchmark cannot establish clinical reliability. The scores are uncalibrated and the models have no external clinical validation. This project is for education only.
