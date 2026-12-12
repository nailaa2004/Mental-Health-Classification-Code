# HMS Expanded — Mental Health Risk Classification

## Python Files

### 1. `hms_expanded_development.py`

This file contains the main development workflow for the HMS Expanded experiment, including data preparation, model development, ensemble construction and pre-evaluation verification.

The code covers:

- **Dataset preparation:** Reconstructing the eligible study population and verifying the original development–test split.
- **Predictor selection:** Preparing the 74 predictors and checking their coding, missingness and suitability.
- **Preprocessing:** Applying imputation, scaling and categorical encoding through machine-learning pipelines.
- **Model development:** Using five-fold stratified cross-validation and predetermined hyperparameter search configurations.
- **Class imbalance:** Applying class weighting or training-fold oversampling according to the model.
- **Ensemble construction:** Preparing Soft Voting and Stacking using Logistic Regression, Random Forest and SVM.
- **Model checkpoints:** Saving and verifying fitted models and out-of-fold predictions in private Google Drive storage.
- **Pre-evaluation checks:** Checking frozen model files, experimental configurations, class ordering and evaluation requirements before independent testing.

The first part of the file creates preliminary helper scripts and a configuration template. These are separate from the final staged modelling workflow.

The file also retains preparation, diagnostic and recovery steps from the original development process. Some original step numbers are omitted because preliminary and diagnostic cells were excluded. The remaining step numbers follow the original notebook.

The file ends at Step 25A.2 and does not perform the final independent-test evaluation.

### 2. `HMS_Expanded_One_Run_Final_Evaluation_FIXED.py`

This file contains the final independent-test evaluation of the eight frozen machine-learning approaches.

The script:

- Reconstructs and verifies the original study population and test partition.
- Restores the required predictor preprocessing.
- Loads previously trained models from private checkpoints.
- Checks model file integrity and recorded configurations.
- Generates predictions using the frozen models.
- Evaluates Decision Tree, SVM, Gaussian Naïve Bayes, Random Forest, KNN, Logistic Regression, Soft Voting and Stacking.
- Calculates evaluation metrics, including accuracy, precision, recall, Macro F1, weighted F1, ROC-AUC, specificity and Matthews correlation coefficient.
- Generates model-comparison tables, per-class performance measures and confusion matrices.

The final evaluation uses previously selected models without additional hyperparameter tuning or model refitting.

Generated results are saved in the author's private Google Drive environment and are not included in this repository.

## Experiment Workflow

The two scripts represent consecutive stages of the HMS Expanded experiment:

**Development Script → Frozen Model Checkpoints → Final Evaluation Script → Aggregate Performance Results**

The development script prepares the dataset, performs model development and establishes the evaluation configuration.

The final-evaluation script reconstructs the required data preparation, loads the saved models and evaluates them on the independent test partition.

## Data Availability and Reproducibility

The original Healthy Minds Study (HMS) respondent-level dataset is not included in this repository.

The scripts were developed in Google Colab and require private supporting files, including:

- HMS 2024–2025 dataset CSV
- HMS Expanded predictor register CSV (82 entries)
- Historical HMS Expanded feature-audit JSON
- HMS 2024–2025 codebook PDF
- Generated configuration and evaluation manifests
- Private Google Drive model checkpoints

These supporting files are not provided in this repository.

Therefore, the complete experiment cannot be reproduced directly from the published code alone.

This repository documents the implementation and evaluation procedures used in the research.

## Research Limitations

The classification categories are research-defined indicators of mental-health risk, not clinical diagnoses.

Model performance should be interpreted within the context of the study population, selected predictors and evaluation methodology. The results do not establish clinical effectiveness or causal relationships.

Some historical provenance checks remain incomplete. Although the code verifies saved model files, configurations and class ordering, the connection between every checkpoint and its original training execution has not been fully established.

The KNN numeric-to-label mapping is verified, but its original training linkage is not independently established. The final-evaluation script was reconstructed from earlier development steps, and exact equivalence with every part of the historical execution has not been independently verified.

These limitations are documented in the development code and should be considered when interpreting reproducibility.
