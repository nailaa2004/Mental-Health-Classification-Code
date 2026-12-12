# Mental Health Classification Using Machine Learning

## Project Overview

This repository contains Python code developed for the capstone project **Machine Learning Techniques for the Early Detection of Mental Health Issues among University Students**.

The project evaluates machine-learning models for classifying student mental-health risk into three categories: Low, Medium, and High.

## HMS Comparable Experiment

The HMS Comparable setting uses 37 predictors and evaluates eight machine-learning approaches:

- Decision Tree
- Support Vector Machine (SVM)
- Gaussian Naïve Bayes
- Random Forest
- K-Nearest Neighbors (KNN)
- Logistic Regression
- Soft Voting
- Stacking

Macro F1 is the primary evaluation metric. The experiment uses a 70:30 development–test split, with five-fold cross-validation for model development and selection.

## Code Structure

The Python files cover:

1. Data cleaning and preprocessing.
2. Preparation of the HMS Comparable dataset.
3. Rebuilding previously selected models without retuning.
4. Ensemble preparation and validation.
5. Final independent-test evaluation.
6. Paired stratified bootstrap analysis.
7. Supplementary feature-importance analysis.

Supplementary analyses are separate from the official frozen model evaluations.

## Data Availability

The raw Healthy Minds Study (HMS) dataset is **not included** in this repository.

Individual student records, private predictions, trained model files, and generated analysis outputs are also excluded.

The scripts were developed for use in a private Google Colab environment. Some scripts require private in-memory data objects and locally generated reference files, so they cannot be run directly from this repository alone.

Access to HMS data is subject to the relevant data-use conditions.

## Notes

The repository documents the experiment's implementation and methodological steps. The completed official evaluations are retained as final results and are not intended for further retuning or test-based model selection.

The classification outputs are intended for research into mental-health risk screening, not clinical diagnosis.
