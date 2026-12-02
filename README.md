# Breast Cancer Classification using Machine Learning

A reproducible machine-learning classification project using the Breast Cancer Wisconsin (Diagnostic) dataset. It compares four algorithms and evaluates their performance using multiple classification metrics and visualizations.

> **Educational use only.** This project is not a medical device and must not be used to diagnose, screen, or make treatment decisions.

## Overview

| Item | Details |
|---|---|
| Problem type | Binary classification |
| Dataset | Breast Cancer Wisconsin (Diagnostic) |
| Observations | 569 |
| Input features | 30 numeric features |
| Target | Malignant (`0`) / Benign (`1`) |
| Split | 80% training / 20% testing, stratified |
| Models | Logistic Regression, KNN, SVM, Random Forest |
| Evaluation | Accuracy, precision, recall, F1-score, confusion matrix, ROC-AUC |
| Language | Python |

## Repository structure

```text
breast-cancer-detection-ml/
├── data/
│   └── breast_cancer.csv
├── notebooks/
│   └── Breast_Cancer_Detection_Project.ipynb
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Workflow

1. Load the supplied CSV and assign the 30 feature names.
2. Inspect data shape, missing values, duplicates, and target distribution.
3. Perform a stratified train/test split.
4. Train four classification models.
5. Compare models using test-set metrics.
6. Evaluate the top model with a classification report, confusion matrix, and ROC curve.
7. Visualize the top 10 Random Forest feature importances.

Preprocessing for Logistic Regression, KNN, and SVM is performed inside a scikit-learn `Pipeline`. This prevents the scaler from learning from the test set.

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/dnyaneshwar8766/breast-cancer-detection-ml.git
cd breast-cancer-detection-ml
```

### 2. Create and activate a virtual environment

**Windows**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the notebook

```bash
jupyter notebook notebooks/Breast_Cancer_Detection_Project.ipynb
```

Run the notebook cells from top to bottom. The notebook reads the CSV from `data/breast_cancer.csv`.

## Dataset notes

The supplied CSV begins with a metadata line (`569,30,malignant,benign`) rather than a standard 31-column header. The notebook skips that first line, then assigns the 30 feature names from scikit-learn's Breast Cancer Wisconsin dataset and a final `target` column.

Target mapping:
- `0`: Malignant
- `1`: Benign

## Results

The notebook calculates the model metrics when executed. Results are intentionally not hard-coded here because they depend on the exact run and software versions. See the **Model Training & Comparison** and **Evaluate the top model** sections in the notebook.

## Tech stack

- Python
- NumPy and Pandas
- Matplotlib and Seaborn
- scikit-learn
- Jupyter Notebook

## Limitations and responsible use

- This is an educational experiment on a benchmark dataset, not a clinically validated system.
- A single train/test split does not establish generalization to new hospitals or populations.
- Feature importance indicates model-specific predictive contribution, not causation.
- Do not use model outputs for medical decisions.

## Future improvements

- Add repeated stratified cross-validation and confidence intervals.
- Tune hyperparameters using cross-validation.
- Add calibration and threshold analysis.
- Evaluate fairness and performance across relevant subgroups where suitable data is available.
- Package the workflow into a reusable Python module with automated tests.

## License

Released under the MIT License. See [LICENSE](LICENSE).
