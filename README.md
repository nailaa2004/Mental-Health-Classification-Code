# Evaluating Machine Learning Techniques for Mental-Health Risk Classification Among University Students

## Project Overview

This repository contains the Python implementation of a university capstone research project investigating machine-learning techniques for classifying mental-health risk among university students.

The study evaluates individual machine-learning algorithms and ensemble-learning approaches across three experimental settings: a Kaggle benchmark, HMS Comparable, and HMS Expanded.

The HMS experiments classify student mental-health risk into three categories: **Low, Medium, and High**. These categories are research-defined classifications and are not intended to provide clinical diagnoses.

## Repository Structure

The repository is organised into three folders, each containing the Python implementation and a separate README explaining its experimental workflow.

| Folder | Description |
|---|---|
| [`kaggle/`](./kaggle/) | Initial benchmark experiment using the Kaggle Student Mental Health dataset. |
| [`hms_comparable/`](./hms_comparable/) | HMS experiment using 37 predictors, including model development, final evaluation, bootstrap analysis and supplementary feature importance. |
| [`hms_expanded/`](./hms_expanded/) | HMS experiment using 74 predictors, including model development, ensemble construction, checkpoint verification and final evaluation. |

## Experimental Settings

### 1. Kaggle Benchmark

The initial experiment uses the Kaggle Student Mental Health dataset, containing 101 records and seven predictors.

The implementation includes data preparation, model development, cross-validation, final evaluation and additional sensitivity analyses.

The full workflow is documented in [`kaggle/README.md`](./kaggle/README.md).

### 2. HMS Comparable

The HMS Comparable experiment uses 37 predictors from the Healthy Minds Study dataset.

The implementation includes preprocessing, model development, ensemble preparation, independent-test evaluation, paired bootstrap comparisons and supplementary feature-importance analyses.

The full workflow is documented in [`hms_comparable/README.md`](./hms_comparable/README.md).

### 3. HMS Expanded

The HMS Expanded experiment uses 74 predictors from the Healthy Minds Study dataset.

This setting includes additional student-related variables while maintaining the same eligible population and development–test split as HMS Comparable.

The implementation includes predictor verification, preprocessing, machine-learning model selection, ensemble construction, model checkpoint verification and independent-test evaluation.

The development and evaluation stages are provided as separate Python files.

The full workflow is documented in [`hms_expanded/README.md`](./hms_expanded/README.md).

## Machine-Learning Approaches

The research evaluates eight classification approaches:

1. Decision Tree
2. Support Vector Machine (SVM)
3. Gaussian Naïve Bayes
4. Random Forest
5. K-Nearest Neighbors (KNN)
6. Logistic Regression
7. Soft Voting
8. Stacking

Macro F1 is used as the primary performance metric. Supporting evaluation measures include accuracy, precision, recall, and other classification metrics where applicable.

The experiments use stratified development–test splits and five-fold cross-validation for model development.

## Development Environment

The experiments were developed using Python in Google Colab.

The main Python libraries include:

- NumPy
- pandas
- scikit-learn
- imbalanced-learn
- Matplotlib
- joblib

The scripts reflect the original experimental workflows and are not packaged as a standalone application. Some stages require specific execution sequences, private supporting files and previously generated checkpoints.

## Data Availability and Privacy

The original datasets are not included in this repository.

In particular, the HMS respondent-level dataset and private research artifacts are excluded.

The repository does not provide:

- Raw respondent-level datasets
- Individual student predictions or probabilities
- Private model checkpoints
- Private intermediate arrays
- Generated experimental result files

Access to the HMS dataset is subject to the applicable data-use conditions.

## Reproducibility and Limitations

This repository documents the code used during the research, but the complete experiments cannot be reproduced directly from the repository alone without the required authorised datasets and supporting files.

Some historical provenance checks, particularly those relating to HMS Expanded checkpoint recovery and original training execution, were not fully established. These limitations are documented in the relevant experiment code and README.

The Kaggle and HMS settings use different datasets and experimental conditions. Their results should therefore be interpreted within their respective evaluation contexts rather than treated as directly comparable measures of model superiority.

The HMS Comparable and HMS Expanded experiments use matched population and split definitions, supporting comparison between the two predictor settings.

The machine-learning classifications are intended for academic research into mental-health risk identification. They are not clinical diagnoses, treatment recommendations or substitutes for professional assessment.

## Project Documentation

Each experiment folder contains a dedicated README describing its Python files, implementation stages, requirements and relevant limitations.

Further methodological explanations, experimental findings and interpretations are provided in the accompanying capstone research report.
