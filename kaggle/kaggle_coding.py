# -*- coding: utf-8 -*-
# ================================================================
# KAGGLE STUDENT MENTAL HEALTH - CLEANING + TARGET CREATION
# ================================================================

import pandas as pd
import numpy as np
from google.colab import files

# ------------------------------------------------
# 1. Upload the original Kaggle CSV
# ------------------------------------------------
uploaded = files.upload()
filename = next(iter(uploaded))
df_raw = pd.read_csv(filename)
df = df_raw.copy()

print("Original shape:", df.shape)

# ------------------------------------------------
# 2. Rename columns
# ------------------------------------------------
df = df.rename(columns={
    "Timestamp": "Timestamp",
    "Choose your gender": "Gender",
    "Age": "Age",
    "What is your course?": "Course",
    "Your current year of Study": "Year_of_Study",
    "What is your CGPA?": "CGPA",
    "Marital status": "Marital_Status",
    "Do you have Depression?": "Depression",
    "Do you have Anxiety?": "Anxiety",
    "Do you have Panic attack?": "Panic_Attack",
    "Did you seek any specialist for a treatment?": "Specialist_Treatment",
})

# ------------------------------------------------
# 3. Strip whitespace from all text columns
# ------------------------------------------------
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

# ------------------------------------------------
# 4. Standardise simple categories
# ------------------------------------------------
df["Gender"] = df["Gender"].str.title()

for col in [
    "Marital_Status",
    "Depression",
    "Anxiety",
    "Panic_Attack",
    "Specialist_Treatment",
]:
    df[col] = df[col].str.title()

# ------------------------------------------------
# 5. Clean Course conservatively
#    Only clear case/whitespace variants are merged.
# ------------------------------------------------
course_case_map = {
    "islamic education": "Islamic Education",
    "pendidikan islam": "Pendidikan Islam",
    "psychology": "Psychology",
    "koe": "KOE",
    "kirkhs": "KIRKHS",
    "benl": "BENL",
}

def clean_course(value):
    if pd.isna(value):
        return value
    cleaned = str(value).strip()
    return course_case_map.get(cleaned.casefold(), cleaned)

df["Course"] = df["Course"].apply(clean_course)

# ------------------------------------------------
# 6. Standardise Year of Study
# ------------------------------------------------
year_num = df["Year_of_Study"].astype(str).str.extract(r"(\d+)")[0]
df["Year_of_Study"] = "Year " + year_num
df.loc[year_num.isna(), "Year_of_Study"] = np.nan

# ------------------------------------------------
# 7. Clean CGPA ranges
# ------------------------------------------------
df["CGPA"] = (
    df["CGPA"]
    .astype(str)
    .str.strip()
    .str.replace(r"\s*-\s*", " - ", regex=True)
)

# ------------------------------------------------
# 8. Ensure Age is numeric
#    DO NOT fill missing Age yet.
# ------------------------------------------------
df["Age"] = pd.to_numeric(df["Age"], errors="coerce")

# ------------------------------------------------
# 9. Construct Low / Medium / High risk target
# ------------------------------------------------
target_source_cols = ["Depression", "Anxiety", "Panic_Attack"]

risk_score = sum(
    df[col].map({"Yes": 1, "No": 0})
    for col in target_source_cols
)

df["Risk_Score"] = risk_score.astype(int)
df["Mental_Health_Risk"] = df["Risk_Score"].map({
    0: "Low",
    1: "Medium",
    2: "High",
    3: "High",
})

# ------------------------------------------------
# 10. Save cleaned audit version
# ------------------------------------------------
df.to_csv("kaggle_cleaned_audit.csv", index=False)

# ------------------------------------------------
# 11. Create model-ready dataset
# ------------------------------------------------
model_df = df[[
    "Gender",
    "Age",
    "Course",
    "Year_of_Study",
    "CGPA",
    "Marital_Status",
    "Specialist_Treatment",
    "Mental_Health_Risk",
]].copy()

model_df.to_csv("student_mental_health_model_ready.csv", index=False)

# ------------------------------------------------
# 12. Inspect cleaned/model-ready data
# ------------------------------------------------
print("\nMODEL-READY SHAPE")
print(model_df.shape)

print("\nMISSING VALUES")
print(model_df.isna().sum())

print("\nTARGET DISTRIBUTION")
print(model_df["Mental_Health_Risk"].value_counts())

print("\nCLASS RATIO (largest / smallest)")
class_counts = model_df["Mental_Health_Risk"].value_counts()
print(class_counts.max() / class_counts.min())

# Optional downloads
files.download("kaggle_cleaned_audit.csv")
files.download("student_mental_health_model_ready.csv")

# ============================================================
# STRATIFIED 70/30 TRAIN-TEST SPLIT
# random_state = 42
# ============================================================

import pandas as pd
from sklearn.model_selection import train_test_split

# Load the model-ready dataset
df = pd.read_csv("student_mental_health_model_ready.csv")

X = df.drop(columns=["Mental_Health_Risk"])
y = df["Mental_Health_Risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

print("\nIMPORTANT:")
print("The 30% test set stays untouched until final model evaluation.")

# ============================================================
# SHARED PREPROCESSING + 5-FOLD CV + SCORING
# Run once before the individual algorithms.
# ============================================================

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import make_scorer, recall_score, matthews_corrcoef

# ------------------------------------------------------------
# 1. FEATURE GROUPS
# ------------------------------------------------------------
numeric_features = ["Age"]

nominal_features = [
    "Gender",
    "Course",
    "Marital_Status",
    "Specialist_Treatment"
]

ordinal_features = [
    "Year_of_Study",
    "CGPA"
]

# ------------------------------------------------------------
# 2. NUMERIC PREPROCESSING
# ------------------------------------------------------------
# The missing Age value is imputed INSIDE the pipeline,
# so the median is learned from training data only.

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# ------------------------------------------------------------
# 3. NOMINAL CATEGORICAL PREPROCESSING
# ------------------------------------------------------------

nominal_pipeline = Pipeline([
    (
        "encoder",
        OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )
    )
])

# ------------------------------------------------------------
# 4. ORDINAL PREPROCESSING
# ------------------------------------------------------------

ordinal_pipeline = Pipeline([
    (
        "encoder",
        OrdinalEncoder(
            categories=[
                ["Year 1", "Year 2", "Year 3", "Year 4"],
                [
                    "0 - 1.99",
                    "2.00 - 2.49",
                    "2.50 - 2.99",
                    "3.00 - 3.49",
                    "3.50 - 4.00"
                ]
            ],
            handle_unknown="use_encoded_value",
            unknown_value=-1
        )
    ),
    ("scaler", StandardScaler())
])

# ------------------------------------------------------------
# 5. COMBINE PREPROCESSING
# ------------------------------------------------------------

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("nominal", nominal_pipeline, nominal_features),
    ("ordinal", ordinal_pipeline, ordinal_features)
])

# ------------------------------------------------------------
# 6. STRATIFIED 5-FOLD CROSS-VALIDATION
# ------------------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# ------------------------------------------------------------
# 7. HIGH-RISK RECALL SCORER
# ------------------------------------------------------------

def high_risk_recall(y_true, y_pred):
    return recall_score(
        y_true,
        y_pred,
        labels=["High"],
        average="macro",
        zero_division=0
    )

high_recall_scorer = make_scorer(high_risk_recall)
mcc_scorer = make_scorer(matthews_corrcoef)

# ------------------------------------------------------------
# 8. SHARED SCORING DICTIONARY
# ------------------------------------------------------------
# IMPORTANT: built-in "f1_macro" is used because the original
# custom Macro-F1 scorer returned NaN during Decision Tree CV.

scoring_fixed = {
    "macro_f1": "f1_macro",
    "high_recall": high_recall_scorer,
    "mcc": mcc_scorer,
    "accuracy": "accuracy"
}

print("Shared preprocessing, CV and scoring objects are ready.")

# ============================================================
# DECISION TREE - 5-FOLD CROSS-VALIDATION
# Uses the existing 70% TRAINING SET ONLY
# ============================================================

from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
import pandas as pd

# ------------------------------------------------------------
# 1. CREATE DECISION TREE PIPELINE
# ------------------------------------------------------------

decision_tree_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", DecisionTreeClassifier(random_state=42))
])

# ------------------------------------------------------------
# 2. CP1 DECISION TREE HYPERPARAMETER GRID
# ------------------------------------------------------------

decision_tree_params = {
    "model__max_depth": [None, 3, 5, 10],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4]
}

# ------------------------------------------------------------
# 3. RUN GRID SEARCH
# ------------------------------------------------------------

decision_tree_search = GridSearchCV(
    estimator=decision_tree_pipeline,
    param_grid=decision_tree_params,
    scoring=scoring_fixed,
    refit="macro_f1",
    cv=cv,
    n_jobs=-1,
    error_score="raise",
    return_train_score=False
)

decision_tree_search.fit(X_train, y_train)

# ------------------------------------------------------------
# 4. EXTRACT BEST RESULT
# ------------------------------------------------------------

best_index = decision_tree_search.best_index_
results = decision_tree_search.cv_results_

print("========================================")
print("DECISION TREE - VALIDATED CV RESULTS")
print("========================================")

print("\nBest hyperparameters:")
print(decision_tree_search.best_params_)

print("\nMean 5-Fold CV Macro F1:")
print(round(results["mean_test_macro_f1"][best_index], 4))

print("\nMacro F1 standard deviation:")
print(round(results["std_test_macro_f1"][best_index], 4))

print("\nMean High-Risk Recall:")
print(round(results["mean_test_high_recall"][best_index], 4))

print("\nMean MCC:")
print(round(results["mean_test_mcc"][best_index], 4))

print("\nMean Accuracy:")
print(round(results["mean_test_accuracy"][best_index], 4))

# ------------------------------------------------------------
# 5. SAVE CV RESULTS + BEST MODEL
# ------------------------------------------------------------

decision_tree_results_df = pd.DataFrame(
    decision_tree_search.cv_results_
)

decision_tree_results_df.to_csv(
    "decision_tree_cv_results.csv",
    index=False
)

best_decision_tree = decision_tree_search.best_estimator_

print("\nDecision Tree CV results saved as:")
print("decision_tree_cv_results.csv")

print("\nBest Decision Tree has been stored as:")
print("best_decision_tree")

print("\n30% TEST SET USED? NO")
print("Decision Tree selected using training-set CV only.")

# ============================================================
# SVM - 5-FOLD CROSS-VALIDATION
# Uses the existing 70% TRAINING SET ONLY
# ============================================================

from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
import pandas as pd

# ------------------------------------------------------------
# 1. CREATE SVM PIPELINE
# ------------------------------------------------------------
# probability=True is needed later for soft Voting / Stacking.

svm_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    (
        "model",
        SVC(
            probability=True,
            random_state=42
        )
    )
])

# ------------------------------------------------------------
# 2. CP1 SVM HYPERPARAMETER SEARCH SPACE
# ------------------------------------------------------------

svm_params = {
    "model__kernel": ["linear", "rbf"],
    "model__C": [0.1, 1, 10],
    "model__gamma": ["scale", "auto"]
}

# ------------------------------------------------------------
# 3. RUN GRID SEARCH
# ------------------------------------------------------------

svm_search = GridSearchCV(
    estimator=svm_pipeline,
    param_grid=svm_params,
    scoring=scoring_fixed,
    refit="macro_f1",
    cv=cv,
    n_jobs=-1,
    error_score="raise",
    return_train_score=False
)

svm_search.fit(X_train, y_train)

# ------------------------------------------------------------
# 4. EXTRACT BEST SVM RESULTS
# ------------------------------------------------------------

best_index = svm_search.best_index_
results = svm_search.cv_results_

print("========================================")
print("SVM - VALIDATED CV RESULTS")
print("========================================")

print("\nBest hyperparameters:")
print(svm_search.best_params_)

print("\nMean 5-Fold CV Macro F1:")
print(round(results["mean_test_macro_f1"][best_index], 4))

print("\nMacro F1 standard deviation:")
print(round(results["std_test_macro_f1"][best_index], 4))

print("\nMean High-Risk Recall:")
print(round(results["mean_test_high_recall"][best_index], 4))

print("\nMean MCC:")
print(round(results["mean_test_mcc"][best_index], 4))

print("\nMean Accuracy:")
print(round(results["mean_test_accuracy"][best_index], 4))

# ------------------------------------------------------------
# 5. SAVE + STORE
# ------------------------------------------------------------

svm_results_df = pd.DataFrame(svm_search.cv_results_)
svm_results_df.to_csv("svm_cv_results.csv", index=False)

best_svm = svm_search.best_estimator_

print("\nSVM CV results saved as:")
print("svm_cv_results.csv")

print("\nBest SVM stored as:")
print("best_svm")

print("\n30% TEST SET USED? NO")
print("SVM selected using training-set CV only.")

# ============================================================
# GAUSSIAN NAIVE BAYES - 5-FOLD CROSS-VALIDATION
# Uses existing 70% TRAINING SET ONLY
# ============================================================

from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
import pandas as pd

# ------------------------------------------------------------
# 1. CREATE GAUSSIAN NB PIPELINE
# ------------------------------------------------------------

gnb_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", GaussianNB())
])

# ------------------------------------------------------------
# 2. CP1 HYPERPARAMETER SEARCH SPACE
# ------------------------------------------------------------

gnb_params = {
    "model__var_smoothing": [
        1e-11,
        1e-9,
        1e-7
    ]
}

# ------------------------------------------------------------
# 3. RUN 5-FOLD GRID SEARCH
# ------------------------------------------------------------

gnb_search = GridSearchCV(
    estimator=gnb_pipeline,
    param_grid=gnb_params,
    scoring=scoring_fixed,
    refit="macro_f1",
    cv=cv,
    n_jobs=-1,
    error_score="raise",
    return_train_score=False
)

gnb_search.fit(X_train, y_train)

# ------------------------------------------------------------
# 4. EXTRACT BEST RESULTS
# ------------------------------------------------------------

best_index = gnb_search.best_index_
results = gnb_search.cv_results_

print("========================================")
print("GAUSSIAN NB - VALIDATED CV RESULTS")
print("========================================")

print("\nBest hyperparameters:")
print(gnb_search.best_params_)

print("\nMean 5-Fold CV Macro F1:")
print(round(results["mean_test_macro_f1"][best_index], 4))

print("\nMacro F1 standard deviation:")
print(round(results["std_test_macro_f1"][best_index], 4))

print("\nMean High-Risk Recall:")
print(round(results["mean_test_high_recall"][best_index], 4))

print("\nMean MCC:")
print(round(results["mean_test_mcc"][best_index], 4))

print("\nMean Accuracy:")
print(round(results["mean_test_accuracy"][best_index], 4))

# ------------------------------------------------------------
# 5. SAVE + STORE
# ------------------------------------------------------------

gnb_results_df = pd.DataFrame(gnb_search.cv_results_)
gnb_results_df.to_csv("gaussian_nb_cv_results.csv", index=False)

best_gnb = gnb_search.best_estimator_

print("\nGaussian NB CV results saved as:")
print("gaussian_nb_cv_results.csv")

print("\nBest Gaussian NB stored as:")
print("best_gnb")

print("\n30% TEST SET USED? NO")
print("Gaussian NB selected using training-set CV only.")

# ============================================================
# RANDOM FOREST - 5-FOLD CROSS-VALIDATION
# Uses existing 70% TRAINING SET ONLY
# ============================================================

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
import pandas as pd

# ------------------------------------------------------------
# 1. CREATE RANDOM FOREST PIPELINE
# ------------------------------------------------------------

rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    (
        "model",
        RandomForestClassifier(
            random_state=42
        )
    )
])

# ------------------------------------------------------------
# 2. CP1 RANDOM FOREST SEARCH SPACE
# ------------------------------------------------------------

rf_params = {
    "model__n_estimators": [100, 300, 500],
    "model__max_depth": [None, 10, 20],
    "model__min_samples_split": [2, 5]
}

# ------------------------------------------------------------
# 3. RUN GRID SEARCH
# ------------------------------------------------------------

rf_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=rf_params,
    scoring=scoring_fixed,
    refit="macro_f1",
    cv=cv,
    n_jobs=-1,
    error_score="raise",
    return_train_score=False
)

rf_search.fit(X_train, y_train)

# ------------------------------------------------------------
# 4. EXTRACT BEST RESULTS
# ------------------------------------------------------------

best_index = rf_search.best_index_
results = rf_search.cv_results_

print("========================================")
print("RANDOM FOREST - VALIDATED CV RESULTS")
print("========================================")

print("\nBest hyperparameters:")
print(rf_search.best_params_)

print("\nMean 5-Fold CV Macro F1:")
print(round(results["mean_test_macro_f1"][best_index], 4))

print("\nMacro F1 standard deviation:")
print(round(results["std_test_macro_f1"][best_index], 4))

print("\nMean High-Risk Recall:")
print(round(results["mean_test_high_recall"][best_index], 4))

print("\nMean MCC:")
print(round(results["mean_test_mcc"][best_index], 4))

print("\nMean Accuracy:")
print(round(results["mean_test_accuracy"][best_index], 4))

# ------------------------------------------------------------
# 5. SAVE + STORE
# ------------------------------------------------------------

rf_results_df = pd.DataFrame(rf_search.cv_results_)
rf_results_df.to_csv("random_forest_cv_results.csv", index=False)

best_rf = rf_search.best_estimator_

print("\nRandom Forest CV results saved as:")
print("random_forest_cv_results.csv")

print("\nBest Random Forest stored as:")
print("best_rf")

print("\n30% TEST SET USED? NO")
print("Random Forest selected using training-set CV only.")

# ============================================================
# KNN - 5-FOLD CROSS-VALIDATION
# Uses existing preprocessing + 70% TRAINING SET ONLY
# ============================================================

from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer, recall_score, matthews_corrcoef
import pandas as pd

# ------------------------------------------------------------
# 1. ENCODE TARGET LABELS FOR KNN
# ------------------------------------------------------------
# This workaround was required because the Colab/scikit-learn
# KNN implementation raised an error with string class labels.

risk_to_number = {
    "Low": 0,
    "Medium": 1,
    "High": 2
}

number_to_risk = {
    0: "Low",
    1: "Medium",
    2: "High"
}

y_train_knn = y_train.map(risk_to_number)

print("Encoded training labels:")
print(y_train_knn.value_counts().sort_index())

# ------------------------------------------------------------
# 2. KNN-SPECIFIC HIGH-RISK RECALL
# ------------------------------------------------------------
# High Risk = 2

def knn_high_risk_recall(y_true, y_pred):
    return recall_score(
        y_true,
        y_pred,
        labels=[2],
        average="macro",
        zero_division=0
    )

knn_scoring = {
    "macro_f1": "f1_macro",
    "high_recall": make_scorer(knn_high_risk_recall),
    "mcc": make_scorer(matthews_corrcoef),
    "accuracy": "accuracy"
}

# ------------------------------------------------------------
# 3. CREATE KNN PIPELINE
# ------------------------------------------------------------

knn_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", KNeighborsClassifier())
])

# ------------------------------------------------------------
# 4. CP1 KNN SEARCH SPACE
# ------------------------------------------------------------

knn_params = {
    "model__n_neighbors": [3, 5, 7, 11],
    "model__weights": ["uniform", "distance"],
    "model__metric": ["euclidean", "manhattan"]
}

# ------------------------------------------------------------
# 5. RUN 5-FOLD CROSS-VALIDATION
# ------------------------------------------------------------

knn_search = GridSearchCV(
    estimator=knn_pipeline,
    param_grid=knn_params,
    scoring=knn_scoring,
    refit="macro_f1",
    cv=cv,
    n_jobs=-1,
    error_score="raise",
    return_train_score=False
)

knn_search.fit(X_train, y_train_knn)

# ------------------------------------------------------------
# 6. EXTRACT BEST RESULT
# ------------------------------------------------------------

best_index = knn_search.best_index_
results = knn_search.cv_results_

print("========================================")
print("KNN - VALIDATED CV RESULTS")
print("========================================")

print("\nBest hyperparameters:")
print(knn_search.best_params_)

print("\nMean 5-Fold CV Macro F1:")
print(round(results["mean_test_macro_f1"][best_index], 4))

print("\nMacro F1 standard deviation:")
print(round(results["std_test_macro_f1"][best_index], 4))

print("\nMean High-Risk Recall:")
print(round(results["mean_test_high_recall"][best_index], 4))

print("\nMean MCC:")
print(round(results["mean_test_mcc"][best_index], 4))

print("\nMean Accuracy:")
print(round(results["mean_test_accuracy"][best_index], 4))

# ------------------------------------------------------------
# 7. SAVE + STORE
# ------------------------------------------------------------

knn_results_df = pd.DataFrame(knn_search.cv_results_)
knn_results_df.to_csv("knn_cv_results.csv", index=False)

best_knn = knn_search.best_estimator_

print("\nKNN CV results saved as:")
print("knn_cv_results.csv")

print("\nBest KNN stored as:")
print("best_knn")

print("\nTarget encoding used:")
print("Low = 0 | Medium = 1 | High = 2")

print("\n30% TEST SET USED? NO")
print("KNN selected using training-set CV only.")

# ============================================================
# LOGISTIC REGRESSION - 5-FOLD CROSS-VALIDATION
# Uses existing 70% TRAINING SET ONLY
# ============================================================

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
import pandas as pd

# ------------------------------------------------------------
# 1. CREATE LOGISTIC REGRESSION PIPELINE
# ------------------------------------------------------------

lr_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    (
        "model",
        LogisticRegression(
            solver="lbfgs",
            max_iter=1000,
            random_state=42
        )
    )
])

# ------------------------------------------------------------
# 2. CP1 LOGISTIC REGRESSION SEARCH SPACE
# ------------------------------------------------------------

lr_params = {
    "model__C": [0.1, 1, 10]
}

# ------------------------------------------------------------
# 3. RUN GRID SEARCH
# ------------------------------------------------------------

lr_search = GridSearchCV(
    estimator=lr_pipeline,
    param_grid=lr_params,
    scoring=scoring_fixed,
    refit="macro_f1",
    cv=cv,
    n_jobs=-1,
    error_score="raise",
    return_train_score=False
)

lr_search.fit(X_train, y_train)

# ------------------------------------------------------------
# 4. EXTRACT BEST RESULTS
# ------------------------------------------------------------

best_index = lr_search.best_index_
results = lr_search.cv_results_

print("========================================")
print("LOGISTIC REGRESSION - VALIDATED CV RESULTS")
print("========================================")

print("\nBest hyperparameters:")
print(lr_search.best_params_)

print("\nMean 5-Fold CV Macro F1:")
print(round(results["mean_test_macro_f1"][best_index], 4))

print("\nMacro F1 standard deviation:")
print(round(results["std_test_macro_f1"][best_index], 4))

print("\nMean High-Risk Recall:")
print(round(results["mean_test_high_recall"][best_index], 4))

print("\nMean MCC:")
print(round(results["mean_test_mcc"][best_index], 4))

print("\nMean Accuracy:")
print(round(results["mean_test_accuracy"][best_index], 4))

# ------------------------------------------------------------
# 5. SAVE + STORE
# ------------------------------------------------------------

lr_results_df = pd.DataFrame(lr_search.cv_results_)
lr_results_df.to_csv("logistic_regression_cv_results.csv", index=False)

best_lr = lr_search.best_estimator_

print("\nLogistic Regression CV results saved as:")
print("logistic_regression_cv_results.csv")

print("\nBest Logistic Regression stored as:")
print("best_lr")

print("\n30% TEST SET USED? NO")
print("Logistic Regression selected using training-set CV only.")

# ============================================================
# SOFT VOTING ENSEMBLE - 5-FOLD CV
# Logistic Regression + Random Forest + SVM
# Uses existing 70% TRAINING SET ONLY
# ============================================================

from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.model_selection import cross_validate
import numpy as np

# ------------------------------------------------------------
# 1. RECREATE THREE BASE MODELS USING THEIR
#    ALREADY-SELECTED CV HYPERPARAMETERS
# ------------------------------------------------------------

voting_lr = Pipeline([
    ("preprocessor", clone(preprocessor)),
    (
        "model",
        LogisticRegression(
            C=1,
            solver="lbfgs",
            max_iter=1000,
            random_state=42
        )
    )
])

voting_rf = Pipeline([
    ("preprocessor", clone(preprocessor)),
    (
        "model",
        RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            random_state=42
        )
    )
])

voting_svm = Pipeline([
    ("preprocessor", clone(preprocessor)),
    (
        "model",
        SVC(
            C=1,
            kernel="linear",
            gamma="scale",
            probability=True,
            random_state=42
        )
    )
])

# ------------------------------------------------------------
# 2. CREATE SOFT VOTING ENSEMBLE
# ------------------------------------------------------------
# Equal weights, as specified in CP1.

voting_model = VotingClassifier(
    estimators=[
        ("lr", voting_lr),
        ("rf", voting_rf),
        ("svm", voting_svm)
    ],
    voting="soft",
    weights=[1, 1, 1]
)

# ------------------------------------------------------------
# 3. 5-FOLD CV ON TRAINING DATA
# ------------------------------------------------------------

voting_cv = cross_validate(
    voting_model,
    X_train,
    y_train,
    cv=cv,
    scoring=scoring_fixed,
    n_jobs=-1,
    error_score="raise",
    return_train_score=False
)

# ------------------------------------------------------------
# 4. DISPLAY CV RESULTS
# ------------------------------------------------------------

print("========================================")
print("SOFT VOTING - VALIDATED CV RESULTS")
print("========================================")

print("\nBase learners:")
print("Logistic Regression + Random Forest + SVM")

print("\nVoting method:")
print("Soft voting with equal weights")

print("\nMean 5-Fold CV Macro F1:")
print(round(np.mean(voting_cv["test_macro_f1"]), 4))

print("\nMacro F1 standard deviation:")
print(round(np.std(voting_cv["test_macro_f1"]), 4))

print("\nMean High-Risk Recall:")
print(round(np.mean(voting_cv["test_high_recall"]), 4))

print("\nMean MCC:")
print(round(np.mean(voting_cv["test_mcc"]), 4))

print("\nMean Accuracy:")
print(round(np.mean(voting_cv["test_accuracy"]), 4))

# ------------------------------------------------------------
# 5. FIT FINAL VOTING ENSEMBLE ON ALL 70 TRAINING STUDENTS
# ------------------------------------------------------------
# Still NOT evaluating on the test set.

best_voting = clone(voting_model)
best_voting.fit(X_train, y_train)

print("\nVoting ensemble fitted on full 70% training set.")
print("\n30% TEST SET USED? NO")
print("Voting ensemble has not been evaluated on the test set.")

# ============================================================
# STACKING ENSEMBLE - 5-FOLD CV
# Uses existing 70% TRAINING SET ONLY
# ============================================================

from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone
from sklearn.model_selection import cross_validate
import numpy as np

# ------------------------------------------------------------
# 1. USE THE ALREADY-TUNED BASE LEARNERS
# ------------------------------------------------------------

stacking_base_estimators = [
    ("lr", clone(best_lr)),
    ("rf", clone(best_rf)),
    ("svm", clone(best_svm))
]

# ------------------------------------------------------------
# 2. LOGISTIC REGRESSION META-LEARNER
# ------------------------------------------------------------

stacking_meta_learner = LogisticRegression(
    solver="lbfgs",
    max_iter=1000,
    random_state=42
)

# ------------------------------------------------------------
# 3. CREATE STACKING CLASSIFIER
# ------------------------------------------------------------
# stack_method="predict_proba": base models provide class
# probabilities to the meta-learner.
#
# passthrough=False: original predictors are NOT passed directly
# to the meta-learner.
#
# cv=cv: stratified 5-fold out-of-fold predictions are generated
# inside the training data.

stacking_model = StackingClassifier(
    estimators=stacking_base_estimators,
    final_estimator=stacking_meta_learner,
    stack_method="predict_proba",
    cv=cv,
    passthrough=False,
    n_jobs=-1
)

# ------------------------------------------------------------
# 4. EVALUATE STACKING USING 5-FOLD CV
# ------------------------------------------------------------

stacking_cv = cross_validate(
    stacking_model,
    X_train,
    y_train,
    cv=cv,
    scoring=scoring_fixed,
    n_jobs=-1,
    error_score="raise",
    return_train_score=False
)

# ------------------------------------------------------------
# 5. DISPLAY RESULTS
# ------------------------------------------------------------

print("========================================")
print("STACKING - VALIDATED CV RESULTS")
print("========================================")

print("\nBase learners:")
print("Logistic Regression + Random Forest + SVM")

print("\nMeta-learner:")
print("Logistic Regression")

print("\nStacking input:")
print("5-fold out-of-fold class probabilities")

print("\nOriginal predictors passed to meta-learner?")
print("NO")

print("\nMean 5-Fold CV Macro F1:")
print(round(np.mean(stacking_cv["test_macro_f1"]), 4))

print("\nMacro F1 standard deviation:")
print(round(np.std(stacking_cv["test_macro_f1"]), 4))

print("\nMean High-Risk Recall:")
print(round(np.mean(stacking_cv["test_high_recall"]), 4))

print("\nMean MCC:")
print(round(np.mean(stacking_cv["test_mcc"]), 4))

print("\nMean Accuracy:")
print(round(np.mean(stacking_cv["test_accuracy"]), 4))

# ------------------------------------------------------------
# 6. FIT FINAL STACKING MODEL ON ALL 70 TRAINING STUDENTS
# ------------------------------------------------------------

best_stacking = clone(stacking_model)
best_stacking.fit(X_train, y_train)

print("\nStacking ensemble fitted on full 70% training set.")
print("\n30% TEST SET USED? NO")
print("Stacking has not been evaluated on the test set.")

# ================================================================
# KAGGLE BENCHMARK — PRE-TEST FREEZE / PREFLIGHT AUDIT
# ================================================================
#
# This cell:
#   - verifies the live 70/31 split
#   - verifies the six CV-selected individual-model configurations
#   - checks the KNN label mapping
#   - checks probability support
#   - reads Voting and Stacking directly from the fitted objects
#   - saves a timestamped freeze record
#
# IMPORTANT:
#   This cell DOES NOT call predict() or predict_proba() on X_test.
#   Therefore it does NOT evaluate the locked 31-student holdout.
# ================================================================

import json
from datetime import datetime

from sklearn.pipeline import Pipeline
from sklearn.ensemble import VotingClassifier, StackingClassifier


print("=" * 78)
print("KAGGLE BENCHMARK — PRE-TEST FREEZE / PREFLIGHT AUDIT")
print("This cell does NOT call predict() or predict_proba() on X_test.")
print("=" * 78)


# ----------------------------------------------------------------
# 1. CHECK THAT ALL REQUIRED LIVE OBJECTS STILL EXIST
# ----------------------------------------------------------------

required_names = [
    "X_train",
    "X_test",
    "y_train",
    "y_test",

    "best_decision_tree",
    "best_svm",
    "best_gnb",
    "best_rf",
    "best_knn",
    "best_lr",

    "best_voting",
    "best_stacking",

    "risk_to_number",
    "number_to_risk"
]


missing = [
    name
    for name in required_names
    if name not in globals()
]


assert not missing, (
    f"Missing required runtime objects: {missing}"
)


print("\n[1] Required runtime objects: PASS")


# ----------------------------------------------------------------
# 2. VERIFY THE 70 / 31 SPLIT
# ----------------------------------------------------------------
# We verify sizes.
#
# We deliberately do NOT generate predictions for X_test here.
# The 31 students remain unevaluated.
# ----------------------------------------------------------------

assert len(X_train) == 70, (
    f"Expected 70 development students, found {len(X_train)}"
)

assert len(X_test) == 31, (
    f"Expected 31 locked test students, found {len(X_test)}"
)

assert len(y_train) == 70, (
    f"Expected 70 development labels, found {len(y_train)}"
)

assert len(y_test) == 31, (
    f"Expected 31 locked test labels, found {len(y_test)}"
)


# Expected class distribution from the original
# random_state=42 stratified split

expected_train_counts = {
    "Low": 26,
    "Medium": 25,
    "High": 19
}


actual_train_counts = y_train.value_counts().to_dict()


assert actual_train_counts == expected_train_counts, (
    "\nUnexpected development-class distribution.\n"
    f"Expected: {expected_train_counts}\n"
    f"Found:    {actual_train_counts}"
)


print("[2] 70/31 split and 70-student class counts: PASS")
print("    Development counts:", actual_train_counts)
print(
    "    X_test/y_test length confirmed as 31; "
    "no test predictions inspected."
)


# ----------------------------------------------------------------
# HELPER:
# Extract the final estimator from our standard sklearn Pipeline.
#
# Example:
#
# Pipeline(
#     preprocessing...
#     model = DecisionTreeClassifier(...)
# )
#
# becomes:
#
# DecisionTreeClassifier(...)
# ----------------------------------------------------------------

def unwrap_model(obj):

    if isinstance(obj, Pipeline):

        assert "model" in obj.named_steps, (
            "A Pipeline object was found but it does not contain "
            "a step named 'model'."
        )

        return obj.named_steps["model"]

    return obj


dt_model = unwrap_model(best_decision_tree)
svm_model = unwrap_model(best_svm)
gnb_model = unwrap_model(best_gnb)
rf_model = unwrap_model(best_rf)
knn_model = unwrap_model(best_knn)
lr_model = unwrap_model(best_lr)

voting_model = unwrap_model(best_voting)
stacking_model = unwrap_model(best_stacking)


# ----------------------------------------------------------------
# 3. VERIFY THE SIX CV-SELECTED MODEL CONFIGURATIONS
# ----------------------------------------------------------------
# We check them BEFORE test evaluation so that an accidental rerun,
# overwrite, or configuration change cannot silently enter the
# final evaluation.
# ----------------------------------------------------------------

checks = [

    # Decision Tree
    (
        "Decision Tree max_depth",
        dt_model.get_params().get("max_depth"),
        5
    ),

    (
        "Decision Tree min_samples_leaf",
        dt_model.get_params().get("min_samples_leaf"),
        4
    ),

    (
        "Decision Tree min_samples_split",
        dt_model.get_params().get("min_samples_split"),
        10
    ),


    # SVM
    (
        "SVM C",
        svm_model.get_params().get("C"),
        1
    ),

    (
        "SVM kernel",
        svm_model.get_params().get("kernel"),
        "linear"
    ),


    # Gaussian Naive Bayes
    (
        "Gaussian NB var_smoothing",
        gnb_model.get_params().get("var_smoothing"),
        1e-7
    ),


    # Random Forest
    (
        "Random Forest max_depth",
        rf_model.get_params().get("max_depth"),
        10
    ),

    (
        "Random Forest min_samples_split",
        rf_model.get_params().get("min_samples_split"),
        5
    ),

    (
        "Random Forest n_estimators",
        rf_model.get_params().get("n_estimators"),
        100
    ),


    # KNN
    (
        "KNN n_neighbors",
        knn_model.get_params().get("n_neighbors"),
        5
    ),

    (
        "KNN weights",
        knn_model.get_params().get("weights"),
        "uniform"
    ),

    (
        "KNN metric",
        knn_model.get_params().get("metric"),
        "manhattan"
    ),


    # Logistic Regression
    (
        "Logistic Regression C",
        lr_model.get_params().get("C"),
        1
    )
]


for label, actual, expected in checks:

    assert actual == expected, (
        f"{label}: expected {expected!r}, "
        f"but found {actual!r}"
    )


print("[3] Six selected CV configurations: PASS")


# ----------------------------------------------------------------
# 4. VERIFY KNN LABEL ENCODING
# ----------------------------------------------------------------
#
# KNN was trained using:
#
# Low    -> 0
# Medium -> 1
# High   -> 2
#
# We do NOT assume the order.
# We read model.classes_ and map them back explicitly.
# ----------------------------------------------------------------

assert hasattr(knn_model, "classes_"), (
    "KNN does not contain classes_. "
    "The fitted KNN object may have been lost or overwritten."
)


knn_classes = list(knn_model.classes_)


assert set(knn_classes) == {0, 1, 2}, (
    "Expected fitted KNN classes {0, 1, 2}, "
    f"but found {knn_classes}"
)


# Every fitted numeric class must exist in the reverse mapping

for c in knn_classes:

    assert c in number_to_risk, (
        f"KNN class {c!r} is missing from number_to_risk."
    )


mapped_knn_labels = [
    number_to_risk[c]
    for c in knn_classes
]


assert set(mapped_knn_labels) == {
    "Low",
    "Medium",
    "High"
}, (
    "KNN numeric labels do not map correctly to "
    f"Low/Medium/High: {mapped_knn_labels}"
)


# Confirm that both mapping dictionaries are true inverses

for label in [
    "Low",
    "Medium",
    "High"
]:

    assert label in risk_to_number, (
        f"{label} is missing from risk_to_number."
    )

    code = risk_to_number[label]

    assert number_to_risk.get(code) == label, (
        "risk_to_number and number_to_risk are "
        f"not inverse mappings for {label}."
    )


print("[4] KNN numeric/string label mapping: PASS")
print("    KNN classes_:", knn_classes)
print("    Mapped labels:", mapped_knn_labels)


# ----------------------------------------------------------------
# 5. VERIFY PREDICT_PROBA SUPPORT
# ----------------------------------------------------------------
#
# We only check whether the method exists.
#
# WE DO NOT CALL predict_proba(X_test).
# ----------------------------------------------------------------

all_models = {

    "Decision Tree":
        best_decision_tree,

    "SVM":
        best_svm,

    "Gaussian NB":
        best_gnb,

    "Random Forest":
        best_rf,

    "KNN":
        best_knn,

    "Logistic Regression":
        best_lr,

    "Soft Voting":
        best_voting,

    "Stacking":
        best_stacking
}


missing_proba = [

    name

    for name, model in all_models.items()

    if not hasattr(
        model,
        "predict_proba"
    )
]


assert not missing_proba, (
    "These fitted objects do not expose predict_proba: "
    f"{missing_proba}"
)


print(
    "[5] predict_proba availability for all eight models: PASS"
)


# ----------------------------------------------------------------
# 6. INSPECT THE LIVE VOTING CLASSIFIER
# ----------------------------------------------------------------
#
# "LR + RF + SVM"
#
# Instead we read the configuration directly from best_voting.
# ----------------------------------------------------------------

assert isinstance(
    voting_model,
    VotingClassifier
), (
    "Expected VotingClassifier but found "
    f"{type(voting_model).__name__}"
)


assert hasattr(
    voting_model,
    "estimators_"
), (
    "VotingClassifier is not fitted: "
    "estimators_ does not exist."
)


assert voting_model.voting == "soft", (
    "Final VotingClassifier must use soft voting, "
    f"but voting={voting_model.voting!r}"
)


voting_estimators = [

    {
        "name": name,

        "type":
            type(estimator).__name__,

        "params":
            estimator.get_params(
                deep=True
            )
    }

    for name, estimator
    in voting_model.estimators
]


print("[6] VotingClassifier: PASS")

print(
    "    voting =",
    voting_model.voting
)

print(
    "    weights =",
    voting_model.weights
)

print(
    "    configured estimators =",
    [
        (
            item["name"],
            item["type"]
        )

        for item
        in voting_estimators
    ]
)


# ----------------------------------------------------------------
# 7. INSPECT THE LIVE STACKING CLASSIFIER
# ----------------------------------------------------------------

assert isinstance(
    stacking_model,
    StackingClassifier
), (
    "Expected StackingClassifier but found "
    f"{type(stacking_model).__name__}"
)


assert hasattr(
    stacking_model,
    "estimators_"
), (
    "StackingClassifier is not fitted: "
    "estimators_ does not exist."
)


assert hasattr(
    stacking_model,
    "final_estimator_"
), (
    "StackingClassifier does not contain "
    "a fitted final_estimator_."
)


stacking_estimators = [

    {
        "name": name,

        "type":
            type(estimator).__name__,

        "params":
            estimator.get_params(
                deep=True
            )
    }

    for name, estimator
    in stacking_model.estimators
]


stacking_final = {

    "type":
        type(
            stacking_model.final_estimator_
        ).__name__,

    "params":
        stacking_model
        .final_estimator_
        .get_params(
            deep=True
        )
}


print("[7] StackingClassifier: PASS")

print(
    "    configured estimators =",
    [
        (
            item["name"],
            item["type"]
        )

        for item
        in stacking_estimators
    ]
)

print(
    "    final estimator =",
    stacking_final["type"]
)

print(
    "    configured stack_method =",
    stacking_model.stack_method
)

print(
    "    resolved stack_method_ =",
    getattr(
        stacking_model,
        "stack_method_",
        None
    )
)

print(
    "    cv =",
    stacking_model.cv
)

print(
    "    passthrough =",
    stacking_model.passthrough
)


# ----------------------------------------------------------------
# 8. CREATE THE TRUE PRE-TEST FREEZE RECORD
# ----------------------------------------------------------------
#
# This records the configuration of the LIVE fitted objects.
#
# Nothing is manually claimed about Voting or Stacking.
# ----------------------------------------------------------------

freeze_record = {

    "frozen_at":
        datetime
        .now()
        .astimezone()
        .isoformat(),

    "purpose": (
        "Configuration freeze created before the first "
        "final evaluation on the locked 31-student holdout."
    ),

    "development_n":
        len(X_train),

    "locked_test_n":
        len(X_test),

    "development_class_counts":
        actual_train_counts,


    # ------------------------------------------------------------
    # SIX INDIVIDUAL MODELS
    # ------------------------------------------------------------

    "individual_models": {

        "decision_tree":
            dt_model.get_params(
                deep=True
            ),

        "svm":
            svm_model.get_params(
                deep=True
            ),

        "gaussian_nb":
            gnb_model.get_params(
                deep=True
            ),

        "random_forest":
            rf_model.get_params(
                deep=True
            ),

        "knn":
            knn_model.get_params(
                deep=True
            ),

        "logistic_regression":
            lr_model.get_params(
                deep=True
            )
    },


    # ------------------------------------------------------------
    # KNN CLASS MAPPING
    # ------------------------------------------------------------

    "knn_label_mapping": {

        "risk_to_number":
            risk_to_number,

        "number_to_risk":
            number_to_risk,

        "fitted_classes":
            knn_classes,

        "fitted_classes_as_risk_labels":
            mapped_knn_labels
    },


    # ------------------------------------------------------------
    # VOTING
    # ------------------------------------------------------------

    "voting": {

        "type":
            type(
                voting_model
            ).__name__,

        "voting":
            voting_model.voting,

        "weights":
            voting_model.weights,

        "estimators":
            voting_estimators,

        "fitted_estimator_types": [

            type(
                estimator
            ).__name__

            for estimator
            in voting_model.estimators_
        ]
    },


    # ------------------------------------------------------------
    # STACKING
    # ------------------------------------------------------------

    "stacking": {

        "type":
            type(
                stacking_model
            ).__name__,

        "estimators":
            stacking_estimators,

        "fitted_estimator_types": [

            type(
                estimator
            ).__name__

            for estimator
            in stacking_model.estimators_
        ],

        "final_estimator":
            stacking_final,

        "configured_stack_method":
            stacking_model.stack_method,

        "resolved_stack_method":
            getattr(
                stacking_model,
                "stack_method_",
                None
            ),

        "cv":
            stacking_model.cv,

        "passthrough":
            stacking_model.passthrough
    }
}


# ----------------------------------------------------------------
# 9. SAVE FREEZE RECORD
# ----------------------------------------------------------------

with open(
    "kaggle_pretest_freeze.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        freeze_record,
        file,
        indent=2,
        default=str
    )


print("\n" + "=" * 78)

print("PREFLIGHT AUDIT PASSED")

print(
    "Saved: kaggle_pretest_freeze.json"
)

print(
    "NO predict() / predict_proba() call was made "
    "on the 31-student test set."
)

print(
    "The final holdout remains unevaluated by this cell."
)

print("=" * 78)

# Find likely fitted-model object names in the current Colab runtime
keywords = [
    "tree", "dt",
    "svm",
    "gnb", "naive", "nb",
    "forest", "rf",
    "knn",
    "logistic", "lr",
    "voting",
    "stack"
]

for name in sorted(globals()):
    low = name.lower()

    if any(k in low for k in keywords):
        obj = globals()[name]

        # Only show likely sklearn/model-related objects
        if hasattr(obj, "fit") or hasattr(obj, "best_estimator_") or hasattr(obj, "predict"):
            print(f"{name:35s} -> {type(obj).__name__}")

names_to_check = [
    "best_decision_tree",
    "best_dt",
    "best_svm",
    "best_gnb",
    "best_rf",
    "best_knn",
    "best_lr",
    "best_voting",
    "best_stacking"
]

for name in names_to_check:
    if name in globals():
        print(f"FOUND   {name:25s} -> {type(globals()[name]).__name__}")
    else:
        print(f"MISSING {name}")

from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV

print("=" * 70)
print("SEARCHING RUNTIME FOR FITTED DECISION TREE")
print("=" * 70)

found_objects = []

for name, obj in list(globals().items()):
    candidate = None

    # Direct DecisionTreeClassifier
    if isinstance(obj, DecisionTreeClassifier):
        candidate = obj

    # Pipeline containing DecisionTreeClassifier
    elif isinstance(obj, Pipeline):
        for step in obj.named_steps.values():
            if isinstance(step, DecisionTreeClassifier):
                candidate = obj
                break

    # GridSearchCV with a fitted best estimator
    elif isinstance(obj, GridSearchCV) and hasattr(obj, "best_estimator_"):
        best = obj.best_estimator_

        if isinstance(best, DecisionTreeClassifier):
            candidate = best

        elif isinstance(best, Pipeline):
            for step in best.named_steps.values():
                if isinstance(step, DecisionTreeClassifier):
                    candidate = best
                    break

    if candidate is not None:
        if isinstance(candidate, Pipeline):
            dt = next(
                step
                for step in candidate.named_steps.values()
                if isinstance(step, DecisionTreeClassifier)
            )
        else:
            dt = candidate

        # Only report fitted trees
        if hasattr(dt, "tree_"):
            found_objects.append(name)

            print(f"\nFOUND FITTED OBJECT: {name}")
            print("Original object type:", type(obj).__name__)

            print(
                "Selected parameters:",
                {
                    "max_depth": dt.get_params().get("max_depth"),
                    "min_samples_leaf": dt.get_params().get("min_samples_leaf"),
                    "min_samples_split": dt.get_params().get("min_samples_split")
                }
            )

if not found_objects:
    print("\nNO FITTED DECISION TREE FOUND.")

else:
    print("\n" + "=" * 70)
    print("FITTED DECISION TREE OBJECT NAME(S):")

    for name in found_objects:
        print(" -", name)

print("=" * 70)

print("best_decision_tree" in globals())

if "best_decision_tree" in globals():
    print(type(best_decision_tree))
    print({
        "max_depth": best_decision_tree.named_steps["model"].max_depth,
        "min_samples_leaf": best_decision_tree.named_steps["model"].min_samples_leaf,
        "min_samples_split": best_decision_tree.named_steps["model"].min_samples_split
    })

# ================================================================
# KAGGLE BENCHMARK — PRE-TEST FREEZE / PREFLIGHT AUDIT
# ================================================================
#
# This cell:
#   - verifies the live 70/31 split
#   - verifies the six CV-selected individual-model configurations
#   - checks the KNN label mapping
#   - checks probability support
#   - reads Voting and Stacking directly from the fitted objects
#   - saves a timestamped freeze record
#
# IMPORTANT:
#   This cell DOES NOT call predict() or predict_proba() on X_test.
#   Therefore it does NOT evaluate the locked 31-student holdout.
# ================================================================

import json
from datetime import datetime

from sklearn.pipeline import Pipeline
from sklearn.ensemble import VotingClassifier, StackingClassifier


print("=" * 78)
print("KAGGLE BENCHMARK — PRE-TEST FREEZE / PREFLIGHT AUDIT")
print("This cell does NOT call predict() or predict_proba() on X_test.")
print("=" * 78)


# ----------------------------------------------------------------
# 1. CHECK THAT ALL REQUIRED LIVE OBJECTS STILL EXIST
# ----------------------------------------------------------------

required_names = [
    "X_train",
    "X_test",
    "y_train",
    "y_test",

    "best_decision_tree",
    "best_svm",
    "best_gnb",
    "best_rf",
    "best_knn",
    "best_lr",

    "best_voting",
    "best_stacking",

    "risk_to_number",
    "number_to_risk"
]


missing = [
    name
    for name in required_names
    if name not in globals()
]


assert not missing, (
    f"Missing required runtime objects: {missing}"
)


print("\n[1] Required runtime objects: PASS")


# ----------------------------------------------------------------
# 2. VERIFY THE 70 / 31 SPLIT
# ----------------------------------------------------------------
# We verify sizes.
#
# We deliberately do NOT generate predictions for X_test here.
# The 31 students remain unevaluated.
# ----------------------------------------------------------------

assert len(X_train) == 70, (
    f"Expected 70 development students, found {len(X_train)}"
)

assert len(X_test) == 31, (
    f"Expected 31 locked test students, found {len(X_test)}"
)

assert len(y_train) == 70, (
    f"Expected 70 development labels, found {len(y_train)}"
)

assert len(y_test) == 31, (
    f"Expected 31 locked test labels, found {len(y_test)}"
)


# Expected class distribution from the original
# random_state=42 stratified split

expected_train_counts = {
    "Low": 26,
    "Medium": 25,
    "High": 19
}


actual_train_counts = y_train.value_counts().to_dict()


assert actual_train_counts == expected_train_counts, (
    "\nUnexpected development-class distribution.\n"
    f"Expected: {expected_train_counts}\n"
    f"Found:    {actual_train_counts}"
)


print("[2] 70/31 split and 70-student class counts: PASS")
print("    Development counts:", actual_train_counts)
print(
    "    X_test/y_test length confirmed as 31; "
    "no test predictions inspected."
)


# ----------------------------------------------------------------
# HELPER:
# Extract the final estimator from our standard sklearn Pipeline.
#
# Example:
#
# Pipeline(
#     preprocessing...
#     model = DecisionTreeClassifier(...)
# )
#
# becomes:
#
# DecisionTreeClassifier(...)
# ----------------------------------------------------------------

def unwrap_model(obj):

    if isinstance(obj, Pipeline):

        assert "model" in obj.named_steps, (
            "A Pipeline object was found but it does not contain "
            "a step named 'model'."
        )

        return obj.named_steps["model"]

    return obj


dt_model = unwrap_model(best_decision_tree)
svm_model = unwrap_model(best_svm)
gnb_model = unwrap_model(best_gnb)
rf_model = unwrap_model(best_rf)
knn_model = unwrap_model(best_knn)
lr_model = unwrap_model(best_lr)

voting_model = unwrap_model(best_voting)
stacking_model = unwrap_model(best_stacking)


# ----------------------------------------------------------------
# 3. VERIFY THE SIX CV-SELECTED MODEL CONFIGURATIONS
# ----------------------------------------------------------------
#
# We check them BEFORE test evaluation so that an accidental rerun,
# overwrite, or configuration change cannot silently enter the
# final evaluation.
# ----------------------------------------------------------------

checks = [

    # Decision Tree
    (
        "Decision Tree max_depth",
        dt_model.get_params().get("max_depth"),
        5
    ),

    (
        "Decision Tree min_samples_leaf",
        dt_model.get_params().get("min_samples_leaf"),
        4
    ),

    (
        "Decision Tree min_samples_split",
        dt_model.get_params().get("min_samples_split"),
        10
    ),


    # SVM
    (
        "SVM C",
        svm_model.get_params().get("C"),
        1
    ),

    (
        "SVM kernel",
        svm_model.get_params().get("kernel"),
        "linear"
    ),


    # Gaussian Naive Bayes
    (
        "Gaussian NB var_smoothing",
        gnb_model.get_params().get("var_smoothing"),
        1e-7
    ),


    # Random Forest
    (
        "Random Forest max_depth",
        rf_model.get_params().get("max_depth"),
        10
    ),

    (
        "Random Forest min_samples_split",
        rf_model.get_params().get("min_samples_split"),
        5
    ),

    (
        "Random Forest n_estimators",
        rf_model.get_params().get("n_estimators"),
        100
    ),


    # KNN
    (
        "KNN n_neighbors",
        knn_model.get_params().get("n_neighbors"),
        5
    ),

    (
        "KNN weights",
        knn_model.get_params().get("weights"),
        "uniform"
    ),

    (
        "KNN metric",
        knn_model.get_params().get("metric"),
        "manhattan"
    ),


    # Logistic Regression
    (
        "Logistic Regression C",
        lr_model.get_params().get("C"),
        1
    )
]


for label, actual, expected in checks:

    assert actual == expected, (
        f"{label}: expected {expected!r}, "
        f"but found {actual!r}"
    )


print("[3] Six selected CV configurations: PASS")


# ----------------------------------------------------------------
# 4. VERIFY KNN LABEL ENCODING
# ----------------------------------------------------------------
#
# KNN was trained using:
#
# Low    -> 0
# Medium -> 1
# High   -> 2
#
# We do NOT assume the order.
# We read model.classes_ and map them back explicitly.
# ----------------------------------------------------------------

assert hasattr(knn_model, "classes_"), (
    "KNN does not contain classes_. "
    "The fitted KNN object may have been lost or overwritten."
)


knn_classes = list(knn_model.classes_)


assert set(knn_classes) == {0, 1, 2}, (
    "Expected fitted KNN classes {0, 1, 2}, "
    f"but found {knn_classes}"
)


# Every fitted numeric class must exist in the reverse mapping

for c in knn_classes:

    assert c in number_to_risk, (
        f"KNN class {c!r} is missing from number_to_risk."
    )


mapped_knn_labels = [
    number_to_risk[c]
    for c in knn_classes
]


assert set(mapped_knn_labels) == {
    "Low",
    "Medium",
    "High"
}, (
    "KNN numeric labels do not map correctly to "
    f"Low/Medium/High: {mapped_knn_labels}"
)


# Confirm that both mapping dictionaries are true inverses

for label in [
    "Low",
    "Medium",
    "High"
]:

    assert label in risk_to_number, (
        f"{label} is missing from risk_to_number."
    )

    code = risk_to_number[label]

    assert number_to_risk.get(code) == label, (
        "risk_to_number and number_to_risk are "
        f"not inverse mappings for {label}."
    )


print("[4] KNN numeric/string label mapping: PASS")
print("    KNN classes_:", knn_classes)
print("    Mapped labels:", mapped_knn_labels)


# ----------------------------------------------------------------
# 5. VERIFY PREDICT_PROBA SUPPORT
# ----------------------------------------------------------------
#
# We only check whether the method exists.
#
# WE DO NOT CALL predict_proba(X_test).
# ----------------------------------------------------------------

all_models = {

    "Decision Tree":
        best_decision_tree,

    "SVM":
        best_svm,

    "Gaussian NB":
        best_gnb,

    "Random Forest":
        best_rf,

    "KNN":
        best_knn,

    "Logistic Regression":
        best_lr,

    "Soft Voting":
        best_voting,

    "Stacking":
        best_stacking
}


missing_proba = [

    name

    for name, model in all_models.items()

    if not hasattr(
        model,
        "predict_proba"
    )
]


assert not missing_proba, (
    "These fitted objects do not expose predict_proba: "
    f"{missing_proba}"
)


print(
    "[5] predict_proba availability for all eight models: PASS"
)


# ----------------------------------------------------------------
# 6. INSPECT THE LIVE VOTING CLASSIFIER
# ----------------------------------------------------------------
#
# "LR + RF + SVM"
#
# Instead we read the configuration directly from best_voting.
# ----------------------------------------------------------------

assert isinstance(
    voting_model,
    VotingClassifier
), (
    "Expected VotingClassifier but found "
    f"{type(voting_model).__name__}"
)


assert hasattr(
    voting_model,
    "estimators_"
), (
    "VotingClassifier is not fitted: "
    "estimators_ does not exist."
)


assert voting_model.voting == "soft", (
    "Final VotingClassifier must use soft voting, "
    f"but voting={voting_model.voting!r}"
)


voting_estimators = [

    {
        "name": name,

        "type":
            type(estimator).__name__,

        "params":
            estimator.get_params(
                deep=True
            )
    }

    for name, estimator
    in voting_model.estimators
]


print("[6] VotingClassifier: PASS")

print(
    "    voting =",
    voting_model.voting
)

print(
    "    weights =",
    voting_model.weights
)

print(
    "    configured estimators =",
    [
        (
            item["name"],
            item["type"]
        )

        for item
        in voting_estimators
    ]
)


# ----------------------------------------------------------------
# 7. INSPECT THE LIVE STACKING CLASSIFIER
# ----------------------------------------------------------------

assert isinstance(
    stacking_model,
    StackingClassifier
), (
    "Expected StackingClassifier but found "
    f"{type(stacking_model).__name__}"
)


assert hasattr(
    stacking_model,
    "estimators_"
), (
    "StackingClassifier is not fitted: "
    "estimators_ does not exist."
)


assert hasattr(
    stacking_model,
    "final_estimator_"
), (
    "StackingClassifier does not contain "
    "a fitted final_estimator_."
)


stacking_estimators = [

    {
        "name": name,

        "type":
            type(estimator).__name__,

        "params":
            estimator.get_params(
                deep=True
            )
    }

    for name, estimator
    in stacking_model.estimators
]


stacking_final = {

    "type":
        type(
            stacking_model.final_estimator_
        ).__name__,

    "params":
        stacking_model
        .final_estimator_
        .get_params(
            deep=True
        )
}


print("[7] StackingClassifier: PASS")

print(
    "    configured estimators =",
    [
        (
            item["name"],
            item["type"]
        )

        for item
        in stacking_estimators
    ]
)

print(
    "    final estimator =",
    stacking_final["type"]
)

print(
    "    configured stack_method =",
    stacking_model.stack_method
)

print(
    "    resolved stack_method_ =",
    getattr(
        stacking_model,
        "stack_method_",
        None
    )
)

print(
    "    cv =",
    stacking_model.cv
)

print(
    "    passthrough =",
    stacking_model.passthrough
)


# ----------------------------------------------------------------
# 8. CREATE THE TRUE PRE-TEST FREEZE RECORD
# ----------------------------------------------------------------
#
# This records the configuration of the LIVE fitted objects.
#
# Nothing is manually claimed about Voting or Stacking.
# ----------------------------------------------------------------

freeze_record = {

    "frozen_at":
        datetime
        .now()
        .astimezone()
        .isoformat(),

    "purpose": (
        "Configuration freeze created before the first "
        "final evaluation on the locked 31-student holdout."
    ),

    "development_n":
        len(X_train),

    "locked_test_n":
        len(X_test),

    "development_class_counts":
        actual_train_counts,


    # ------------------------------------------------------------
    # SIX INDIVIDUAL MODELS
    # ------------------------------------------------------------

    "individual_models": {

        "decision_tree":
            dt_model.get_params(
                deep=True
            ),

        "svm":
            svm_model.get_params(
                deep=True
            ),

        "gaussian_nb":
            gnb_model.get_params(
                deep=True
            ),

        "random_forest":
            rf_model.get_params(
                deep=True
            ),

        "knn":
            knn_model.get_params(
                deep=True
            ),

        "logistic_regression":
            lr_model.get_params(
                deep=True
            )
    },


    # ------------------------------------------------------------
    # KNN CLASS MAPPING
    # ------------------------------------------------------------

    "knn_label_mapping": {

        "risk_to_number":
            risk_to_number,

        "number_to_risk":
            number_to_risk,

        "fitted_classes":
            knn_classes,

        "fitted_classes_as_risk_labels":
            mapped_knn_labels
    },


    # ------------------------------------------------------------
    # VOTING
    # ------------------------------------------------------------

    "voting": {

        "type":
            type(
                voting_model
            ).__name__,

        "voting":
            voting_model.voting,

        "weights":
            voting_model.weights,

        "estimators":
            voting_estimators,

        "fitted_estimator_types": [

            type(
                estimator
            ).__name__

            for estimator
            in voting_model.estimators_
        ]
    },


    # ------------------------------------------------------------
    # STACKING
    # ------------------------------------------------------------

    "stacking": {

        "type":
            type(
                stacking_model
            ).__name__,

        "estimators":
            stacking_estimators,

        "fitted_estimator_types": [

            type(
                estimator
            ).__name__

            for estimator
            in stacking_model.estimators_
        ],

        "final_estimator":
            stacking_final,

        "configured_stack_method":
            stacking_model.stack_method,

        "resolved_stack_method":
            getattr(
                stacking_model,
                "stack_method_",
                None
            ),

        "cv":
            stacking_model.cv,

        "passthrough":
            stacking_model.passthrough
    }
}


# ----------------------------------------------------------------
# 9. SAVE FREEZE RECORD
# ----------------------------------------------------------------

with open(
    "kaggle_pretest_freeze.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        freeze_record,
        file,
        indent=2,
        default=str
    )


print("\n" + "=" * 78)

print("PREFLIGHT AUDIT PASSED")

print(
    "Saved: kaggle_pretest_freeze.json"
)

print(
    "NO predict() / predict_proba() call was made "
    "on the 31-student test set."
)

print(
    "The final holdout remains unevaluated by this cell."
)

print("=" * 78)

import hashlib
from pathlib import Path

FREEZE_FILE = Path("kaggle_pretest_freeze.json")
HASH_FILE = Path("kaggle_pretest_freeze.sha256")

assert FREEZE_FILE.exists(), "Freeze JSON not found."

freeze_hash = hashlib.sha256(
    FREEZE_FILE.read_bytes()
).hexdigest()

HASH_FILE.write_text(
    freeze_hash,
    encoding="utf-8"
)

print("Pre-test freeze SHA-256 recorded:")
print(freeze_hash)
print("Saved as:", HASH_FILE)
print("31-student test set has NOT been evaluated.")

import json
import numpy as np
import pandas as pd
import sklearn

from datetime import datetime
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
    roc_auc_score,
    confusion_matrix
)

# ================================================================
# FINAL INDEPENDENT TEST EVALUATION
# 31 STUDENTS — RUN ONCE
# ================================================================

CLASS_ORDER = ["High", "Low", "Medium"]


# ------------------------------------------------------------
# 1. FINAL SPLIT CHECK
# ------------------------------------------------------------

assert len(X_train) == 70
assert len(y_train) == 70

assert len(X_test) == 31
assert len(y_test) == 31


expected_test_counts = {
    "Low": 11,
    "Medium": 11,
    "High": 9
}

actual_test_counts = y_test.value_counts().to_dict()

assert actual_test_counts == expected_test_counts, (
    f"Unexpected test distribution: {actual_test_counts}"
)


print("scikit-learn version:", sklearn.__version__)
print("Test distribution:", actual_test_counts)


# ------------------------------------------------------------
# 2. REFERENCE BASELINES
# ------------------------------------------------------------

dummy_stratified = DummyClassifier(
    strategy="stratified",
    random_state=42
)

dummy_stratified.fit(
    X_train,
    y_train
)


dummy_most_frequent = DummyClassifier(
    strategy="most_frequent"
)

dummy_most_frequent.fit(
    X_train,
    y_train
)


# ------------------------------------------------------------
# 3. FROZEN MODELS
# ------------------------------------------------------------

models = {

    "Decision Tree": (
        best_decision_tree,
        False,
        "Model"
    ),

    "SVM": (
        best_svm,
        False,
        "Model"
    ),

    "Gaussian NB": (
        best_gnb,
        False,
        "Model"
    ),

    "Random Forest": (
        best_rf,
        False,
        "Model"
    ),

    "KNN": (
        best_knn,
        True,
        "Model"
    ),

    "Logistic Regression": (
        best_lr,
        False,
        "Model"
    ),

    "Soft Voting": (
        best_voting,
        False,
        "Model"
    ),

    "Stacking": (
        best_stacking,
        False,
        "Model"
    ),

    "Dummy (stratified)": (
        dummy_stratified,
        False,
        "Baseline"
    ),

    "Dummy (most frequent)": (
        dummy_most_frequent,
        False,
        "Baseline"
    )
}


# ------------------------------------------------------------
# 4. SPECIFICITY HELPER
# ------------------------------------------------------------

def macro_specificity(y_true, y_pred, labels):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    specificities = []

    total = cm.sum()

    for i in range(len(labels)):

        tp = cm[i, i]

        fn = (
            cm[i, :].sum()
            - tp
        )

        fp = (
            cm[:, i].sum()
            - tp
        )

        tn = (
            total
            - tp
            - fn
            - fp
        )

        if (tn + fp) > 0:
            specificity = tn / (tn + fp)
        else:
            specificity = np.nan

        specificities.append(
            specificity
        )

    return float(
        np.nanmean(
            specificities
        )
    )


# ------------------------------------------------------------
# 5. STORAGE
# ------------------------------------------------------------

y_true = (
    y_test
    .reset_index(drop=True)
    .astype(str)
)


summary_rows = []

per_class_rows = []

predictions = {
    "Actual": y_true
}


# ================================================================
# 6. OFFICIAL FINAL TEST EVALUATION
# ================================================================

print("\n" + "=" * 80)

print(
    "FINAL TEST EVALUATION STARTING"
)

print(
    "31 PREVIOUSLY LOCKED STUDENTS"
)

print("=" * 80)


for name, (
    model,
    is_knn,
    entry_type
) in models.items():

    print(
        f"\nEvaluating: {name}"
    )


    # --------------------------------------------------------
    # KNN
    # --------------------------------------------------------

    if is_knn:

        numeric_predictions = model.predict(
            X_test
        )


        mapped_predictions = (
            pd.Series(
                numeric_predictions
            )
            .map(
                number_to_risk
            )
        )


        if mapped_predictions.isna().any():

            raise ValueError(
                f"{name}: unmapped numeric "
                "prediction detected."
            )


        y_pred = (
            mapped_predictions
            .to_numpy()
        )


        probability_raw = model.predict_proba(
            X_test
        )


        probability_columns = [

            number_to_risk[c]

            for c
            in model.classes_
        ]


        probability_df = pd.DataFrame(

            probability_raw,

            columns=
                probability_columns
        )


        probability_df = (
            probability_df[
                CLASS_ORDER
            ]
        )


    # --------------------------------------------------------
    # ALL OTHER MODELS
    # --------------------------------------------------------

    else:

        y_pred = model.predict(
            X_test
        )


        probability_raw = (
            model.predict_proba(
                X_test
            )
        )


        model_classes = list(
            model.classes_
        )


        if set(model_classes) != set(
            CLASS_ORDER
        ):

            raise ValueError(
                f"{name}: unexpected "
                f"classes_ = {model_classes}"
            )


        probability_df = pd.DataFrame(

            probability_raw,

            columns=
                model_classes
        )


        probability_df = (
            probability_df[
                CLASS_ORDER
            ]
        )


    # --------------------------------------------------------
    # PROBABILITY CHECK
    # --------------------------------------------------------

    if not np.allclose(

        probability_df
        .sum(axis=1)
        .to_numpy(),

        1.0,

        atol=1e-6
    ):

        raise ValueError(
            f"{name}: probabilities "
            "do not sum to 1."
        )


    print(
        "    Probability alignment/sum check: PASS"
    )


    predictions[
        name
    ] = y_pred


    # --------------------------------------------------------
    # HEADLINE METRICS
    # --------------------------------------------------------

    macro_f1 = f1_score(

        y_true,
        y_pred,

        average="macro",

        zero_division=0
    )


    accuracy = accuracy_score(

        y_true,
        y_pred
    )


    macro_precision = precision_score(

        y_true,
        y_pred,

        average="macro",

        zero_division=0
    )


    macro_recall = recall_score(

        y_true,
        y_pred,

        average="macro",

        zero_division=0
    )


    high_risk_recall = recall_score(

        y_true,
        y_pred,

        labels=["High"],

        average="macro",

        zero_division=0
    )


    mcc = matthews_corrcoef(

        y_true,
        y_pred
    )


    specificity = macro_specificity(

        y_true,
        y_pred,

        CLASS_ORDER
    )


    # --------------------------------------------------------
    # MULTICLASS AUC
    # --------------------------------------------------------

    try:

        macro_auc = roc_auc_score(

            y_true,

            probability_df.values,

            labels=CLASS_ORDER,

            multi_class="ovr",

            average="macro"
        )

    except ValueError:

        macro_auc = np.nan


    summary_rows.append({

        "Entry":
            name,

        "Type":
            entry_type,

        "Test Macro F1":
            macro_f1,

        "Test Accuracy":
            accuracy,

        "Test Macro Precision":
            macro_precision,

        "Test Macro Recall":
            macro_recall,

        "Test High-Risk Recall":
            high_risk_recall,

        "Test MCC":
            mcc,

        "Test Macro Specificity":
            specificity,

        "Test Macro AUC (OvR)":
            macro_auc
    })


    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    cm = confusion_matrix(

        y_true,
        y_pred,

        labels=
            CLASS_ORDER
    )


    # --------------------------------------------------------
    # PER-CLASS METRICS
    # --------------------------------------------------------

    for i, class_name in enumerate(
        CLASS_ORDER
    ):

        tp = cm[i, i]

        fn = (
            cm[i, :].sum()
            - tp
        )

        fp = (
            cm[:, i].sum()
            - tp
        )

        tn = (
            cm.sum()
            - tp
            - fn
            - fp
        )


        if (tn + fp) > 0:

            class_specificity = (
                tn / (tn + fp)
            )

        else:

            class_specificity = np.nan


        binary_true = (

            y_true
            == class_name

        ).astype(int)


        try:

            class_auc = roc_auc_score(

                binary_true,

                probability_df[
                    class_name
                ].values
            )

        except ValueError:

            class_auc = np.nan


        per_class_rows.append({

            "Entry":
                name,

            "Type":
                entry_type,

            "Class":
                class_name,

            "Precision":
                precision_score(
                    y_true,
                    y_pred,
                    labels=[class_name],
                    average="macro",
                    zero_division=0
                ),

            "Recall":
                recall_score(
                    y_true,
                    y_pred,
                    labels=[class_name],
                    average="macro",
                    zero_division=0
                ),

            "F1":
                f1_score(
                    y_true,
                    y_pred,
                    labels=[class_name],
                    average="macro",
                    zero_division=0
                ),

            "Specificity":
                class_specificity,

            "AUC (OvR)":
                class_auc,

            "Support":
                int(
                    (
                        y_true
                        == class_name
                    ).sum()
                )
        })


    # --------------------------------------------------------
    # SAVE PROBABILITIES
    # --------------------------------------------------------

    safe_name = (

        name
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
    )


    probability_df.to_csv(

        f"kaggle_test_probabilities_"
        f"{safe_name}.csv",

        index=False
    )


    # --------------------------------------------------------
    # SAVE CONFUSION MATRIX
    # --------------------------------------------------------

    pd.DataFrame(

        cm,

        index=[
            f"True_{c}"
            for c
            in CLASS_ORDER
        ],

        columns=[
            f"Pred_{c}"
            for c
            in CLASS_ORDER
        ]

    ).to_csv(

        f"kaggle_test_confusion_"
        f"{safe_name}.csv"
    )


# ================================================================
# 7. CREATE FINAL SUMMARY
# ================================================================

summary_df = pd.DataFrame(
    summary_rows
)


models_only = (

    summary_df[
        summary_df["Type"]
        == "Model"
    ]

    .copy()
)


models_only[
    "Official Model Rank"
] = (

    models_only[
        "Test Macro F1"
    ]

    .rank(
        method="min",
        ascending=False
    )

    .astype(int)
)


summary_df = summary_df.merge(

    models_only[[
        "Entry",
        "Official Model Rank"
    ]],

    on="Entry",

    how="left"
)


# ================================================================
# 8. SAVE ALL OUTPUTS
# ================================================================

predictions_df = pd.DataFrame(
    predictions
)


per_class_df = pd.DataFrame(
    per_class_rows
)


summary_df.to_csv(

    "kaggle_final_test_summary.csv",

    index=False
)


predictions_df.to_csv(

    "kaggle_test_predictions_all_models.csv",

    index=False
)


per_class_df.to_csv(

    "kaggle_test_per_class_metrics.csv",

    index=False
)


# ================================================================
# 9. SAVE ENVIRONMENT / RUN METADATA
# ================================================================

metadata = {

    "evaluation_timestamp":
        datetime
        .now()
        .astimezone()
        .isoformat(),

    "scikit_learn_version":
        sklearn.__version__,

    "numpy_version":
        np.__version__,

    "pandas_version":
        pd.__version__,

    "development_n":
        len(X_train),

    "test_n":
        len(X_test),

    "test_class_counts":
        actual_test_counts,

    "principal_metric":
        "Macro F1",

    "class_order":
        CLASS_ORDER,

    "note":
        (
            "First official evaluation "
            "of the frozen models on "
            "the locked 31-student "
            "test set."
        )
}


with open(

    "kaggle_final_test_run_metadata.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        metadata,

        file,

        indent=2
    )


# ================================================================
# 10. DISPLAY RESULTS
# ================================================================

display_columns = [

    "Official Model Rank",

    "Entry",

    "Type",

    "Test Macro F1",

    "Test Accuracy",

    "Test Macro Precision",

    "Test Macro Recall",

    "Test High-Risk Recall",

    "Test MCC",

    "Test Macro Specificity",

    "Test Macro AUC (OvR)"
]


print(
    "\n"
    + "=" * 80
)


print(
    "FINAL INDEPENDENT TEST RESULTS — "
    "31 STUDENTS"
)


print(
    "=" * 80
)


print(

    summary_df[
        display_columns
    ]

    .round(4)

    .to_string(
        index=False
    )
)


print("\nSaved:")

print(
    " - kaggle_final_test_summary.csv"
)

print(
    " - kaggle_test_predictions_all_models.csv"
)

print(
    " - kaggle_test_per_class_metrics.csv"
)

print(
    " - kaggle_test_probabilities_<model>.csv"
)

print(
    " - kaggle_test_confusion_<model>.csv"
)

print(
    " - kaggle_final_test_run_metadata.json"
)


print(
    "\nIMPORTANT: "
    "the 31-student holdout has now been used."
)


print(
    "Do not retune the frozen models "
    "using these results."
)

# ================================================================
# KAGGLE SECONDARY ROBUSTNESS ANALYSES — SHARED SETUP
# ================================================================

import json
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import (
    RandomForestClassifier,
    VotingClassifier,
    StackingClassifier
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    f1_score,
    recall_score,
    matthews_corrcoef,
    accuracy_score,
    make_scorer
)


# ------------------------------------------------------------
# 1. CHECK THAT THE ORIGINAL KAGGLE SETUP IS IN MEMORY
# ------------------------------------------------------------

required_objects = [
    "X_train",
    "X_test",
    "y_train",
    "y_test",
    "preprocessor"
]

missing = [
    name
    for name in required_objects
    if name not in globals()
]

assert not missing, (
    "Missing required objects: "
    f"{missing}\n"
    "Rerun the original Kaggle setup/preprocessing cells first."
)


# ------------------------------------------------------------
# 2. RECONSTRUCT THE FULL 101-STUDENT MODEL-READY DATASET
# ------------------------------------------------------------
#
# We use the existing official train/test objects so that this
# secondary analysis uses exactly the same cleaned data that
# produced the official result.
# ------------------------------------------------------------

X_ALL = pd.concat(
    [X_train, X_test],
    axis=0
).sort_index()

Y_ALL = pd.concat(
    [y_train, y_test],
    axis=0
).sort_index()


assert len(X_ALL) == 101
assert len(Y_ALL) == 101

assert "Specialist_Treatment" in X_ALL.columns

assert set(Y_ALL.unique()) == {
    "Low",
    "Medium",
    "High"
}


print("Full dataset reconstructed:", X_ALL.shape)

print(
    "Target counts:",
    Y_ALL.value_counts().to_dict()
)


# ------------------------------------------------------------
# 3. SAVE THE EXACT ORIGINAL PREPROCESSOR
# ------------------------------------------------------------

BASE_PREPROCESSOR = clone(
    preprocessor
)


# ------------------------------------------------------------
# 4. LABEL MAPPING FOR KNN
# ------------------------------------------------------------

RISK_TO_NUMBER = {
    "Low": 0,
    "Medium": 1,
    "High": 2
}

NUMBER_TO_RISK = {
    0: "Low",
    1: "Medium",
    2: "High"
}


# ------------------------------------------------------------
# 5. SCORING FUNCTIONS
# ------------------------------------------------------------

def high_risk_recall_string(
    y_true,
    y_pred
):
    return recall_score(
        y_true,
        y_pred,
        labels=["High"],
        average="macro",
        zero_division=0
    )


def high_risk_recall_numeric(
    y_true,
    y_pred
):
    return recall_score(
        y_true,
        y_pred,
        labels=[2],
        average="macro",
        zero_division=0
    )


SCORING_STRING = {
    "macro_f1": "f1_macro",
    "high_recall":
        make_scorer(
            high_risk_recall_string
        ),
    "mcc":
        make_scorer(
            matthews_corrcoef
        ),
    "accuracy": "accuracy"
}


SCORING_KNN = {
    "macro_f1": "f1_macro",
    "high_recall":
        make_scorer(
            high_risk_recall_numeric
        ),
    "mcc":
        make_scorer(
            matthews_corrcoef
        ),
    "accuracy": "accuracy"
}


# ------------------------------------------------------------
# 6. EXACT ORIGINAL HYPERPARAMETER GRIDS
# ------------------------------------------------------------

MODEL_DEFINITIONS = {

    "Decision Tree": {
        "estimator":
            DecisionTreeClassifier(
                random_state=42
            ),

        "grid": {
            "model__max_depth":
                [None, 3, 5, 10],

            "model__min_samples_leaf":
                [1, 2, 4],

            "model__min_samples_split":
                [2, 5, 10]
        },

        "knn_style": False
    },


    "SVM": {
        "estimator":
            SVC(
                probability=True,
                random_state=42
            ),

        "grid": {
            "model__C":
                [0.1, 1, 10],

            "model__gamma":
                ["scale", "auto"],

            "model__kernel":
                ["linear", "rbf"]
        },

        "knn_style": False
    },


    "Gaussian NB": {
        "estimator":
            GaussianNB(),

        "grid": {
            "model__var_smoothing":
                [1e-11, 1e-9, 1e-7]
        },

        "knn_style": False
    },


    "Random Forest": {
        "estimator":
            RandomForestClassifier(
                random_state=42
            ),

        "grid": {
            "model__n_estimators":
                [100, 300, 500],

            "model__max_depth":
                [None, 10, 20],

            "model__min_samples_split":
                [2, 5]
        },

        "knn_style": False
    },


    "KNN": {
        "estimator":
            KNeighborsClassifier(),

        "grid": {
            "model__n_neighbors":
                [3, 5, 7, 11],

            "model__weights":
                ["uniform", "distance"],

            "model__metric":
                ["euclidean", "manhattan"]
        },

        "knn_style": True
    },


    "Logistic Regression": {
        "estimator":
            LogisticRegression(
                solver="lbfgs",
                max_iter=1000,
                random_state=42
            ),

        "grid": {
            "model__C":
                [0.1, 1, 10]
        },

        "knn_style": False
    }
}


# ------------------------------------------------------------
# 7. FUNCTION: TUNE THE SIX INDIVIDUAL MODELS
# ------------------------------------------------------------

def tune_six_models(
    X_training,
    y_training,
    preprocessor_to_use
):

    # Keep internal CV fixed.
    # The multi-seed experiment therefore tests sensitivity
    # specifically to the OUTER 70/30 split.
    cv_local = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    best_models = {}
    selected_params = {}


    for model_name, config in MODEL_DEFINITIONS.items():

        pipeline = Pipeline([
            (
                "preprocessor",
                clone(
                    preprocessor_to_use
                )
            ),
            (
                "model",
                clone(
                    config["estimator"]
                )
            )
        ])


        search = GridSearchCV(
            estimator=pipeline,
            param_grid=config["grid"],

            scoring=(
                SCORING_KNN
                if config["knn_style"]
                else SCORING_STRING
            ),

            refit="macro_f1",

            cv=cv_local,

            n_jobs=-1,

            error_score="raise",

            return_train_score=False
        )


        if config["knn_style"]:

            y_for_fit = (
                y_training
                .map(
                    RISK_TO_NUMBER
                )
            )

        else:

            y_for_fit = y_training


        search.fit(
            X_training,
            y_for_fit
        )


        best_models[
            model_name
        ] = search.best_estimator_


        selected_params[
            model_name
        ] = search.best_params_


    return (
        best_models,
        selected_params,
        cv_local
    )


# ------------------------------------------------------------
# 8. FUNCTION: BUILD THE TWO ENSEMBLES
# ------------------------------------------------------------

def add_ensemble_models(
    best_models,
    X_training,
    y_training,
    cv_local
):

    # -------------------------------
    # SOFT VOTING
    # -------------------------------

    voting = VotingClassifier(

        estimators=[
            (
                "lr",
                clone(
                    best_models[
                        "Logistic Regression"
                    ]
                )
            ),

            (
                "rf",
                clone(
                    best_models[
                        "Random Forest"
                    ]
                )
            ),

            (
                "svm",
                clone(
                    best_models[
                        "SVM"
                    ]
                )
            )
        ],

        voting="soft",

        weights=[1, 1, 1]
    )


    voting.fit(
        X_training,
        y_training
    )


    # -------------------------------
    # STACKING
    # -------------------------------

    stacking = StackingClassifier(

        estimators=[
            (
                "lr",
                clone(
                    best_models[
                        "Logistic Regression"
                    ]
                )
            ),

            (
                "rf",
                clone(
                    best_models[
                        "Random Forest"
                    ]
                )
            ),

            (
                "svm",
                clone(
                    best_models[
                        "SVM"
                    ]
                )
            )
        ],

        final_estimator=
            LogisticRegression(
                solver="lbfgs",
                max_iter=1000,
                random_state=42
            ),

        stack_method=
            "predict_proba",

        cv=cv_local,

        passthrough=False,

        n_jobs=-1
    )


    stacking.fit(
        X_training,
        y_training
    )


    best_models[
        "Soft Voting"
    ] = voting

    best_models[
        "Stacking"
    ] = stacking


    return best_models


# ------------------------------------------------------------
# 9. FUNCTION: EVALUATE THE EIGHT MODELS
# ------------------------------------------------------------

def evaluate_eight_models(
    models,
    X_testing,
    y_testing,
    seed_value
):

    rows = []


    for model_name, model in models.items():

        if model_name == "KNN":

            numeric_prediction = (
                model.predict(
                    X_testing
                )
            )

            y_prediction = (
                pd.Series(
                    numeric_prediction
                )
                .map(
                    NUMBER_TO_RISK
                )
                .to_numpy()
            )


            assert not pd.isna(
                y_prediction
            ).any()


        else:

            y_prediction = (
                model.predict(
                    X_testing
                )
            )


        rows.append({

            "Seed":
                seed_value,

            "Model":
                model_name,

            "Macro_F1":
                f1_score(
                    y_testing,
                    y_prediction,
                    average="macro",
                    zero_division=0
                ),

            "High_Risk_Recall":
                high_risk_recall_string(
                    y_testing,
                    y_prediction
                ),

            "MCC":
                matthews_corrcoef(
                    y_testing,
                    y_prediction
                ),

            "Accuracy":
                accuracy_score(
                    y_testing,
                    y_prediction
                )
        })


    return pd.DataFrame(
        rows
    )


# ------------------------------------------------------------
# 10. FUNCTION: RUN ONE COMPLETE SPLIT
# ------------------------------------------------------------

def run_one_split(
    split_seed,
    preprocessor_to_use,
    X_source=X_ALL,
    y_source=Y_ALL
):

    X_tr, X_te, y_tr, y_te = (
        train_test_split(

            X_source,
            y_source,

            test_size=0.30,

            random_state=
                split_seed,

            stratify=
                y_source
        )
    )


    best_models, selected_params, cv_local = (
        tune_six_models(

            X_tr,
            y_tr,

            preprocessor_to_use
        )
    )


    best_models = (
        add_ensemble_models(

            best_models,

            X_tr,
            y_tr,

            cv_local
        )
    )


    metrics = (
        evaluate_eight_models(

            best_models,

            X_te,
            y_te,

            split_seed
        )
    )


    return (
        metrics,
        selected_params,
        X_tr,
        X_te,
        y_tr,
        y_te
    )


print("\nSHARED ROBUSTNESS SETUP READY.")
print("No secondary analysis has been run yet.")

# ================================================================
# KAGGLE SECONDARY ANALYSIS 1
# 100-SEED TRAIN/TEST SPLIT SENSITIVITY
# ================================================================
#
# PURPOSE:
# Check whether model performance/ranking changes substantially
# when different students fall into the 70% development and
# 30% test partitions.
#
# IMPORTANT:
# - Seed 42 remains the OFFICIAL experiment.
# - This analysis does NOT replace the official result.
# - Hyperparameter tuning is repeated inside each training split.
# - Only the OUTER split seed changes.
# ================================================================


# ------------------------------------------------------------
# 1. OFFICIAL SEED-42 RESULTS
# Used only to verify that this script reproduces the original
# pipeline before running the remaining seeds.
# ------------------------------------------------------------

OFFICIAL_42 = {

    "Decision Tree": {
        "Macro_F1": 0.4161,
        "High_Risk_Recall": 0.6667
    },

    "SVM": {
        "Macro_F1": 0.4365,
        "High_Risk_Recall": 0.5556
    },

    "Gaussian NB": {
        "Macro_F1": 0.3859,
        "High_Risk_Recall": 0.8889
    },

    "Random Forest": {
        "Macro_F1": 0.4463,
        "High_Risk_Recall": 0.5556
    },

    "KNN": {
        "Macro_F1": 0.3982,
        "High_Risk_Recall": 0.1111
    },

    "Logistic Regression": {
        "Macro_F1": 0.5221,
        "High_Risk_Recall": 0.4444
    },

    "Soft Voting": {
        "Macro_F1": 0.4878,
        "High_Risk_Recall": 0.5556
    },

    "Stacking": {
        "Macro_F1": 0.5099,
        "High_Risk_Recall": 0.5556
    }
}


# ------------------------------------------------------------
# 2. FIRST REPRODUCE SEED 42
# ------------------------------------------------------------

print("=" * 75)
print("VALIDATING MULTI-SEED PIPELINE AGAINST OFFICIAL SEED 42")
print("=" * 75)


seed42_metrics, seed42_params, _, _, _, _ = (
    run_one_split(

        42,

        BASE_PREPROCESSOR
    )
)


print(
    seed42_metrics[
        [
            "Model",
            "Macro_F1",
            "High_Risk_Recall",
            "MCC",
            "Accuracy"
        ]
    ].round(4).to_string(
        index=False
    )
)


# ------------------------------------------------------------
# 3. HARD VALIDATION
# ------------------------------------------------------------

for _, row in seed42_metrics.iterrows():

    model_name = row["Model"]

    expected = (
        OFFICIAL_42[
            model_name
        ]
    )


    assert np.isclose(

        row["Macro_F1"],

        expected["Macro_F1"],

        atol=0.001

    ), (
        f"\nSeed-42 Macro F1 mismatch for {model_name}.\n"
        f"Expected approximately: {expected['Macro_F1']}\n"
        f"Found: {row['Macro_F1']}\n\n"
        "STOP. Do not continue the multi-seed analysis "
        "until the pipeline mismatch is checked."
    )


    assert np.isclose(

        row["High_Risk_Recall"],

        expected["High_Risk_Recall"],

        atol=0.001

    ), (
        f"\nSeed-42 High-Risk Recall mismatch for {model_name}.\n"
        f"Expected approximately: "
        f"{expected['High_Risk_Recall']}\n"
        f"Found: {row['High_Risk_Recall']}"
    )


print("\nSEED-42 REPRODUCTION: PASS")
print("The robustness pipeline matches the official experiment.")


# ------------------------------------------------------------
# 4. SAVE SEED-42 RESULT FIRST
# ------------------------------------------------------------

all_seed_results = [
    seed42_metrics
]


parameter_records = []


for model_name, params in seed42_params.items():

    parameter_records.append({

        "Seed": 42,

        "Model":
            model_name,

        "Selected_Params":
            json.dumps(
                params,
                default=str,
                sort_keys=True
            )
    })


# ------------------------------------------------------------
# 5. RUN THE OTHER 99 SPLITS
# ------------------------------------------------------------

SEEDS = list(
    range(100)
)


remaining_seeds = [

    seed

    for seed in SEEDS

    if seed != 42
]


print("\n" + "=" * 75)
print("RUNNING 100-SEED SENSITIVITY ANALYSIS")
print("Seed 42 is the official result.")
print("=" * 75)


for counter, seed in enumerate(
    remaining_seeds,
    start=1
):

    metrics, params, _, _, _, _ = (
        run_one_split(

            seed,

            BASE_PREPROCESSOR
        )
    )


    all_seed_results.append(
        metrics
    )


    for model_name, selected in params.items():

        parameter_records.append({

            "Seed":
                seed,

            "Model":
                model_name,

            "Selected_Params":
                json.dumps(
                    selected,
                    default=str,
                    sort_keys=True
                )
        })


    # Save a checkpoint after every seed.
    # This does not alter the experiment.

    checkpoint_df = pd.concat(
        all_seed_results,
        ignore_index=True
    )


    checkpoint_df.to_csv(

        "kaggle_multiseed_checkpoint.csv",

        index=False
    )


    if (
        counter % 10 == 0
        or counter == len(
            remaining_seeds
        )
    ):

        print(
            f"Completed "
            f"{counter + 1}/100 seeds"
        )


# ------------------------------------------------------------
# 6. COMBINE ALL RESULTS
# ------------------------------------------------------------

multiseed_df = pd.concat(

    all_seed_results,

    ignore_index=True
)


params_df = pd.DataFrame(
    parameter_records
)


# ------------------------------------------------------------
# 7. CALCULATE RANK WITHIN EACH SEED
# ------------------------------------------------------------

multiseed_df[
    "Macro_F1_Rank"
] = (

    multiseed_df
    .groupby("Seed")[
        "Macro_F1"
    ]

    .rank(
        method="min",
        ascending=False
    )
)


multiseed_df[
    "Winner_or_Tie"
] = (

    multiseed_df[
        "Macro_F1_Rank"
    ]
    == 1
)


# ------------------------------------------------------------
# 8. MODEL-LEVEL SUMMARY
# ------------------------------------------------------------

summary = (

    multiseed_df

    .groupby(
        "Model"
    )

    .agg(

        Mean_Macro_F1=
            (
                "Macro_F1",
                "mean"
            ),

        SD_Macro_F1=
            (
                "Macro_F1",
                "std"
            ),

        Median_Macro_F1=
            (
                "Macro_F1",
                "median"
            ),

        Min_Macro_F1=
            (
                "Macro_F1",
                "min"
            ),

        Max_Macro_F1=
            (
                "Macro_F1",
                "max"
            ),

        Mean_High_Risk_Recall=
            (
                "High_Risk_Recall",
                "mean"
            ),

        Mean_MCC=
            (
                "MCC",
                "mean"
            ),

        Mean_Accuracy=
            (
                "Accuracy",
                "mean"
            ),

        Mean_Rank=
            (
                "Macro_F1_Rank",
                "mean"
            ),

        Win_or_Tie_Count=
            (
                "Winner_or_Tie",
                "sum"
            )
    )

    .reset_index()
)


summary[
    "Win_or_Tie_Percent"
] = (

    summary[
        "Win_or_Tie_Count"
    ]

    / len(SEEDS)

    * 100
)


summary = (

    summary

    .sort_values(
        "Mean_Macro_F1",
        ascending=False
    )

    .reset_index(
        drop=True
    )
)


# ------------------------------------------------------------
# 9. SAVE EVERYTHING
# ------------------------------------------------------------

multiseed_df.to_csv(

    "kaggle_multiseed_all_results.csv",

    index=False
)


summary.to_csv(

    "kaggle_multiseed_summary.csv",

    index=False
)


params_df.to_csv(

    "kaggle_multiseed_selected_params.csv",

    index=False
)


# ------------------------------------------------------------
# 10. DISPLAY SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 90)
print("100-SEED SENSITIVITY SUMMARY")
print("=" * 90)


print(

    summary.round(4)
    .to_string(
        index=False
    )
)


print("\nOfficial seed 42 remains unchanged.")
print(
    "This is a SECONDARY split-sensitivity analysis, "
    "not a replacement for the official result."
)


print("\nSaved:")
print(" - kaggle_multiseed_all_results.csv")
print(" - kaggle_multiseed_summary.csv")
print(" - kaggle_multiseed_selected_params.csv")
print(" - kaggle_multiseed_checkpoint.csv")

# ================================================================
# KAGGLE SECONDARY ANALYSIS 2
# SPECIALIST_TREATMENT PREDICTOR ABLATION
# ================================================================
#
# PURPOSE:
# Test whether the rare Specialist_Treatment predictor is
# disproportionately influencing benchmark performance.
#
# IMPORTANT:
# - The official model still INCLUDES Specialist_Treatment.
# - This is a POST-HOC SECONDARY sensitivity analysis.
# - It does NOT replace the official benchmark.
# ================================================================


FEATURE_TO_REMOVE = (
    "Specialist_Treatment"
)


assert (
    FEATURE_TO_REMOVE
    in X_ALL.columns
)


print("=" * 75)
print("SPECIALIST_TREATMENT ABLATION ANALYSIS")
print("=" * 75)


print(
    "\nOriginal Specialist_Treatment distribution:"
)

print(
    X_ALL[
        FEATURE_TO_REMOVE
    ].value_counts(
        dropna=False
    )
)


print(
    "\nRisk distribution among "
    "Specialist_Treatment = Yes:"
)

print(

    Y_ALL[
        X_ALL[
            FEATURE_TO_REMOVE
        ] == "Yes"
    ]

    .value_counts()
)


# ------------------------------------------------------------
# 1. REMOVE THE FEATURE FROM X
# ------------------------------------------------------------

X_ABLATION = (
    X_ALL.drop(
        columns=[
            FEATURE_TO_REMOVE
        ]
    )
)


# ------------------------------------------------------------
# 2. CREATE A VERSION OF THE ORIGINAL PREPROCESSOR
#    WITH THE FEATURE REMOVED FROM ANY EXPLICIT COLUMN LIST
# ------------------------------------------------------------

def remove_feature_from_preprocessor(
    original_preprocessor,
    feature_name
):

    new_preprocessor = clone(
        original_preprocessor
    )


    revised_transformers = []


    for (
        transformer_name,
        transformer_object,
        selected_columns
    ) in new_preprocessor.transformers:


        # -----------------------------------
        # Single string selector
        # -----------------------------------

        if isinstance(
            selected_columns,
            str
        ):

            if (
                selected_columns
                == feature_name
            ):

                continue

            revised_columns = (
                selected_columns
            )


        # -----------------------------------
        # Normal list-like selector
        # -----------------------------------

        elif isinstance(
            selected_columns,
            (
                list,
                tuple,
                np.ndarray,
                pd.Index
            )
        ):

            revised_columns = [

                column

                for column
                in list(
                    selected_columns
                )

                if column
                != feature_name
            ]


            if len(
                revised_columns
            ) == 0:

                continue


        # -----------------------------------
        # Unexpected selector
        # -----------------------------------

        else:

            raise TypeError(

                "The preprocessor uses a column selector "
                "that this automatic ablation helper "
                "cannot safely modify.\n\n"
                f"Transformer: {transformer_name}\n"
                f"Selector type: "
                f"{type(selected_columns)}"
            )


        revised_transformers.append(

            (
                transformer_name,
                transformer_object,
                revised_columns
            )
        )


    new_preprocessor.transformers = (
        revised_transformers
    )


    return new_preprocessor


ABLATION_PREPROCESSOR = (
    remove_feature_from_preprocessor(

        BASE_PREPROCESSOR,

        FEATURE_TO_REMOVE
    )
)


print(
    "\nAdjusted preprocessing configuration:"
)

print(
    ABLATION_PREPROCESSOR
)


# ------------------------------------------------------------
# 3. RECREATE THE SAME OFFICIAL SEED-42 SPLIT
# ------------------------------------------------------------

X_ab_train, X_ab_test, y_ab_train, y_ab_test = (
    train_test_split(

        X_ABLATION,

        Y_ALL,

        test_size=0.30,

        random_state=42,

        stratify=Y_ALL
    )
)


# Confirm the SAME STUDENTS are in train/test
# as the official benchmark.

assert set(
    X_ab_train.index
) == set(
    X_train.index
)


assert set(
    X_ab_test.index
) == set(
    X_test.index
)


print(
    "\nSame official 70/31 student split: PASS"
)


print(
    "Training counts:",
    y_ab_train.value_counts().to_dict()
)

print(
    "Test counts:",
    y_ab_test.value_counts().to_dict()
)


# ------------------------------------------------------------
# 4. RETUNE THE SIX MODELS USING THE SAME SEARCH GRIDS
# ------------------------------------------------------------

ablation_models, ablation_params, ablation_cv = (
    tune_six_models(

        X_ab_train,

        y_ab_train,

        ABLATION_PREPROCESSOR
    )
)


# ------------------------------------------------------------
# 5. REBUILD VOTING + STACKING
# ------------------------------------------------------------

ablation_models = (
    add_ensemble_models(

        ablation_models,

        X_ab_train,

        y_ab_train,

        ablation_cv
    )
)


# ------------------------------------------------------------
# 6. EVALUATE ON SAME SEED-42 TEST STUDENTS
# ------------------------------------------------------------

ablation_results = (
    evaluate_eight_models(

        ablation_models,

        X_ab_test,

        y_ab_test,

        seed_value=42
    )
)


# ------------------------------------------------------------
# 7. OFFICIAL RESULTS WITH Specialist_Treatment INCLUDED
# ------------------------------------------------------------

official_results = pd.DataFrame([

    {
        "Model": "Decision Tree",
        "Official_Macro_F1": 0.4161,
        "Official_High_Risk_Recall": 0.6667,
        "Official_MCC": 0.1651,
        "Official_Accuracy": 0.4194
    },

    {
        "Model": "SVM",
        "Official_Macro_F1": 0.4365,
        "Official_High_Risk_Recall": 0.5556,
        "Official_MCC": 0.1812,
        "Official_Accuracy": 0.4516
    },

    {
        "Model": "Gaussian NB",
        "Official_Macro_F1": 0.3859,
        "Official_High_Risk_Recall": 0.8889,
        "Official_MCC": 0.2494,
        "Official_Accuracy": 0.4194
    },

    {
        "Model": "Random Forest",
        "Official_Macro_F1": 0.4463,
        "Official_High_Risk_Recall": 0.5556,
        "Official_MCC": 0.2453,
        "Official_Accuracy": 0.4839
    },

    {
        "Model": "KNN",
        "Official_Macro_F1": 0.3982,
        "Official_High_Risk_Recall": 0.1111,
        "Official_MCC": 0.1706,
        "Official_Accuracy": 0.4516
    },

    {
        "Model": "Logistic Regression",
        "Official_Macro_F1": 0.5221,
        "Official_High_Risk_Recall": 0.4444,
        "Official_MCC": 0.2699,
        "Official_Accuracy": 0.5161
    },

    {
        "Model": "Soft Voting",
        "Official_Macro_F1": 0.4878,
        "Official_High_Risk_Recall": 0.5556,
        "Official_MCC": 0.2219,
        "Official_Accuracy": 0.4839
    },

    {
        "Model": "Stacking",
        "Official_Macro_F1": 0.5099,
        "Official_High_Risk_Recall": 0.5556,
        "Official_MCC": 0.2848,
        "Official_Accuracy": 0.5161
    }
])


# ------------------------------------------------------------
# 8. PREPARE ABLATION RESULTS
# ------------------------------------------------------------

ablation_for_comparison = (
    ablation_results[
        [
            "Model",
            "Macro_F1",
            "High_Risk_Recall",
            "MCC",
            "Accuracy"
        ]
    ]

    .rename(
        columns={

            "Macro_F1":
                "Without_ST_Macro_F1",

            "High_Risk_Recall":
                "Without_ST_High_Risk_Recall",

            "MCC":
                "Without_ST_MCC",

            "Accuracy":
                "Without_ST_Accuracy"
        }
    )
)


comparison = official_results.merge(

    ablation_for_comparison,

    on="Model",

    how="inner"
)


# ------------------------------------------------------------
# 9. CALCULATE DIFFERENCES
# ------------------------------------------------------------

comparison[
    "Delta_Macro_F1"
] = (

    comparison[
        "Without_ST_Macro_F1"
    ]

    - comparison[
        "Official_Macro_F1"
    ]
)


comparison[
    "Delta_High_Risk_Recall"
] = (

    comparison[
        "Without_ST_High_Risk_Recall"
    ]

    - comparison[
        "Official_High_Risk_Recall"
    ]
)


comparison[
    "Delta_MCC"
] = (

    comparison[
        "Without_ST_MCC"
    ]

    - comparison[
        "Official_MCC"
    ]
)


comparison[
    "Delta_Accuracy"
] = (

    comparison[
        "Without_ST_Accuracy"
    ]

    - comparison[
        "Official_Accuracy"
    ]
)


# ------------------------------------------------------------
# 10. SAVE SELECTED HYPERPARAMETERS
# ------------------------------------------------------------

ablation_params_df = pd.DataFrame([

    {
        "Model":
            model_name,

        "Selected_Params_Without_Specialist_Treatment":
            json.dumps(
                params,
                default=str,
                sort_keys=True
            )
    }

    for model_name, params
    in ablation_params.items()
])


# ------------------------------------------------------------
# 11. SAVE FILES
# ------------------------------------------------------------

ablation_results.to_csv(

    "kaggle_specialist_treatment_ablation_results.csv",

    index=False
)


comparison.to_csv(

    "kaggle_specialist_treatment_comparison.csv",

    index=False
)


ablation_params_df.to_csv(

    "kaggle_specialist_treatment_selected_params.csv",

    index=False
)


# ------------------------------------------------------------
# 12. DISPLAY RESULTS
# ------------------------------------------------------------

print("\n" + "=" * 100)

print(
    "SPECIALIST_TREATMENT ABLATION — "
    "OFFICIAL VS WITHOUT PREDICTOR"
)

print("=" * 100)


display_columns = [

    "Model",

    "Official_Macro_F1",

    "Without_ST_Macro_F1",

    "Delta_Macro_F1",

    "Official_High_Risk_Recall",

    "Without_ST_High_Risk_Recall",

    "Delta_High_Risk_Recall",

    "Official_MCC",

    "Without_ST_MCC",

    "Delta_MCC"
]


print(

    comparison[
        display_columns
    ]

    .round(4)

    .sort_values(
        "Without_ST_Macro_F1",
        ascending=False
    )

    .to_string(
        index=False
    )
)


print("\nSaved:")

print(
    " - kaggle_specialist_treatment_ablation_results.csv"
)

print(
    " - kaggle_specialist_treatment_comparison.csv"
)

print(
    " - kaggle_specialist_treatment_selected_params.csv"
)


print(
    "\nIMPORTANT: This is a secondary post-hoc "
    "sensitivity analysis."
)

print(
    "It does NOT replace the official Kaggle "
    "seed-42 result with Specialist_Treatment included."
)

# ================================================================
# DIAGNOSTIC — VERIFY SPECIALIST_TREATMENT WAS REALLY REMOVED
# ================================================================

print("=" * 70)
print("1. RAW ABLATION INPUT COLUMNS")
print("=" * 70)

print(list(X_ab_train.columns))

assert "Specialist_Treatment" not in X_ab_train.columns
assert "Specialist_Treatment" not in X_ab_test.columns

print("\nPASS: Specialist_Treatment absent from raw train/test data.")


# ------------------------------------------------------------
# 2. CHECK TRANSFORMED FEATURE NAMES
# ------------------------------------------------------------

fitted_preprocessor = (
    ablation_models["Logistic Regression"]
    .named_steps["preprocessor"]
)

feature_names = (
    fitted_preprocessor
    .get_feature_names_out()
)

print("\n" + "=" * 70)
print("2. TRANSFORMED FEATURES")
print("=" * 70)

for name in feature_names:
    print(name)

assert not any(
    "Specialist_Treatment" in str(name)
    for name in feature_names
)

print(
    "\nPASS: Specialist_Treatment absent "
    "from transformed model features."
)


# ------------------------------------------------------------
# 3. VERIFY DT AND GNB RECEIVED SAME ABLATED FEATURE SET
# ------------------------------------------------------------

dt_preprocessor = (
    ablation_models["Decision Tree"]
    .named_steps["preprocessor"]
)

gnb_preprocessor = (
    ablation_models["Gaussian NB"]
    .named_steps["preprocessor"]
)

dt_features = (
    dt_preprocessor
    .get_feature_names_out()
)

gnb_features = (
    gnb_preprocessor
    .get_feature_names_out()
)

assert list(dt_features) == list(feature_names)
assert list(gnb_features) == list(feature_names)

print("\n" + "=" * 70)
print("3. DT / GNB FEATURE PIPELINE")
print("=" * 70)

print("Decision Tree transformed feature count:", len(dt_features))
print("Gaussian NB transformed feature count:", len(gnb_features))

print(
    "\nPASS: Decision Tree and Gaussian NB "
    "received the same ablated features."
)


# ------------------------------------------------------------
# 4. INSPECT WHICH FEATURES DECISION TREE ACTUALLY USED
# ------------------------------------------------------------

dt_model = (
    ablation_models["Decision Tree"]
    .named_steps["model"]
)

used_indices = sorted(
    set(
        i
        for i in dt_model.tree_.feature
        if i >= 0
    )
)

used_features = [
    dt_features[i]
    for i in used_indices
]

print("\n" + "=" * 70)
print("4. DECISION TREE FEATURES ACTUALLY USED")
print("=" * 70)

for name in used_features:
    print(name)

print(
    "\nIf Specialist_Treatment is absent above, "
    "the ablated Decision Tree definitely could not use it."
)


# ------------------------------------------------------------
# 5. GNB RETUNING CHECK
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("5. GNB RETUNING CHECK")
print("=" * 70)

print(
    "Ablated GNB selected parameters:",
    ablation_params["Gaussian NB"]
)

print(
    "\nOfficial GNB var_smoothing = 1e-7"
)

print(
    "Ablated GNB var_smoothing =",
    ablation_params[
        "Gaussian NB"
    ]["model__var_smoothing"]
)

print("\nDIAGNOSTIC COMPLETE.")

# Commented out IPython magic to ensure Python compatibility.
# ================================================================
# KAGGLE BENCHMARK
# PAIRED CLASS-STRATIFIED BOOTSTRAP — FINAL REPRODUCIBLE VERSION
# ================================================================
#
# Purpose:
# Quantify uncertainty in the differences between the official
# seed-42 Logistic Regression result and the other leading models.
#
# This does NOT retrain or retune any model.
# It only resamples the 31 SAVED independent-test predictions.
#
# Design:
# - 20,000 bootstrap resamples
# - sampling WITH replacement
# - stratified by true risk class
# - preserves original test composition:
#       Low = 11
#       Medium = 11
#       High = 9
# - paired: the SAME resampled students are used for both models
#   in every comparison
# - fixed bootstrap random seed = 42
#
# Principal metric:
# - Macro F1
#
# Secondary class-specific metric:
# - High-Risk Recall
# ================================================================


import os
import json
import numpy as np
import pandas as pd

from sklearn.metrics import (
    f1_score,
    recall_score
)


# ------------------------------------------------------------
# 1. LOAD OFFICIAL SAVED TEST PREDICTIONS
# ------------------------------------------------------------

FILE_NAME = "kaggle_test_predictions_all_models.csv"


# If file is not already present in Colab, upload it.
if not os.path.exists(FILE_NAME):

    from google.colab import files

    print(
        f"{FILE_NAME} was not found in the current runtime."
    )

    print(
        "Please upload the official saved predictions file."
    )

    uploaded = files.upload()

    assert FILE_NAME in uploaded, (
        f"\nExpected file named exactly:\n"
        f"{FILE_NAME}"
    )


predictions = pd.read_csv(
    FILE_NAME
)


print("=" * 78)
print("PAIRED STRATIFIED BOOTSTRAP — INPUT VALIDATION")
print("=" * 78)


print(
    "\nLoaded:",
    FILE_NAME
)

print(
    "Shape:",
    predictions.shape
)

print(
    "\nColumns:"
)

print(
    predictions.columns.tolist()
)


# ------------------------------------------------------------
# 2. VALIDATE THE OFFICIAL PREDICTIONS FILE
# ------------------------------------------------------------

required_columns = [

    "Actual",

    "Logistic Regression",

    "Stacking",

    "Soft Voting",

    "Random Forest"
]


missing_columns = [

    column

    for column
    in required_columns

    if column
    not in predictions.columns
]


assert not missing_columns, (
    f"Missing required columns: {missing_columns}"
)


assert len(predictions) == 31, (
    f"Expected 31 official test students, "
    f"found {len(predictions)}."
)


actual_counts = (
    predictions["Actual"]
    .value_counts()
    .to_dict()
)


expected_counts = {

    "Low": 11,

    "Medium": 11,

    "High": 9
}


assert actual_counts == expected_counts, (
    f"\nUnexpected class distribution.\n"
    f"Expected: {expected_counts}\n"
    f"Found:    {actual_counts}"
)


print(
    "\nOfficial test class counts:",
    actual_counts
)


print(
    "\nINPUT VALIDATION: PASS"
)


# ------------------------------------------------------------
# 3. SETTINGS
# ------------------------------------------------------------

N_BOOTSTRAPS = 20_000

BOOTSTRAP_SEED = 42


COMPARATORS = [

    "Stacking",

    "Soft Voting",

    "Random Forest"
]


REFERENCE_MODEL = (
    "Logistic Regression"
)


RISK_CLASSES = [

    "Low",

    "Medium",

    "High"
]


rng = np.random.default_rng(
    BOOTSTRAP_SEED
)


# ------------------------------------------------------------
# 4. METRIC HELPERS
# ------------------------------------------------------------

def macro_f1(
    y_true,
    y_pred
):

    return f1_score(

        y_true,

        y_pred,

        average="macro",

        zero_division=0
    )


def high_risk_recall(
    y_true,
    y_pred
):

    return recall_score(

        y_true,

        y_pred,

        labels=["High"],

        average="macro",

        zero_division=0
    )


# ------------------------------------------------------------
# 5. VERIFY OBSERVED OFFICIAL METRICS
# ------------------------------------------------------------

print(
    "\n" + "=" * 78
)

print(
    "OFFICIAL OBSERVED TEST METRICS"
)

print(
    "=" * 78
)


observed_rows = []


for model in [

    REFERENCE_MODEL,

    *COMPARATORS
]:

    observed_macro = macro_f1(

        predictions["Actual"],

        predictions[model]
    )


    observed_high = high_risk_recall(

        predictions["Actual"],

        predictions[model]
    )


    observed_rows.append({

        "Model":
            model,

        "Observed_Macro_F1":
            observed_macro,

        "Observed_High_Risk_Recall":
            observed_high
    })


observed_df = pd.DataFrame(
    observed_rows
)


print(

    observed_df
    .round(4)
    .to_string(
        index=False
    )
)


# ------------------------------------------------------------
# 6. CREATE INDEX GROUPS FOR STRATIFIED RESAMPLING
# ------------------------------------------------------------

class_indices = {}


for risk_class in RISK_CLASSES:

    class_indices[
        risk_class
    ] = (

        predictions.index[
            predictions["Actual"]
            == risk_class
        ]
        .to_numpy()
    )


# Confirm original class sizes

assert (
    len(
        class_indices["Low"]
    )
    == 11
)

assert (
    len(
        class_indices["Medium"]
    )
    == 11
)

assert (
    len(
        class_indices["High"]
    )
    == 9
)


# ------------------------------------------------------------
# 7. STORAGE FOR BOOTSTRAP DRAWS
# ------------------------------------------------------------

bootstrap_records = []


# ------------------------------------------------------------
# 8. RUN 20,000 PAIRED STRATIFIED BOOTSTRAP RESAMPLES
# ------------------------------------------------------------

print(
    "\n" + "=" * 78
)

print(
    f"RUNNING {N_BOOTSTRAPS:,} "
    "PAIRED STRATIFIED BOOTSTRAP RESAMPLES"
)

print(
    "=" * 78
)


for bootstrap_id in range(
    N_BOOTSTRAPS
):


    # --------------------------------------------------------
    # Sample WITH REPLACEMENT inside each class.
    #
    # This preserves:
    # Low = 11
    # Medium = 11
    # High = 9
    # --------------------------------------------------------

    sampled_indices = np.concatenate([

        rng.choice(

            class_indices[
                risk_class
            ],

            size=len(
                class_indices[
                    risk_class
                ]
            ),

            replace=True
        )

        for risk_class
        in RISK_CLASSES
    ])


    sampled = (
        predictions
        .loc[
            sampled_indices
        ]
        .reset_index(
            drop=True
        )
    )


    y_true_boot = (
        sampled[
            "Actual"
        ]
    )


    # --------------------------------------------------------
    # REFERENCE MODEL — LOGISTIC REGRESSION
    # --------------------------------------------------------

    lr_macro = macro_f1(

        y_true_boot,

        sampled[
            REFERENCE_MODEL
        ]
    )


    lr_high = high_risk_recall(

        y_true_boot,

        sampled[
            REFERENCE_MODEL
        ]
    )


    row = {

        "Bootstrap":
            bootstrap_id,

        "LR_Macro_F1":
            lr_macro,

        "LR_High_Risk_Recall":
            lr_high
    }


    # --------------------------------------------------------
    # SAME sampled students are used for every comparator.
    # This is what makes the bootstrap PAIRED.
    # --------------------------------------------------------

    for comparator in COMPARATORS:


        comparator_macro = macro_f1(

            y_true_boot,

            sampled[
                comparator
            ]
        )


        comparator_high = high_risk_recall(

            y_true_boot,

            sampled[
                comparator
            ]
        )


        safe_name = (
            comparator
            .replace(
                " ",
                "_"
            )
        )


        row[
            f"{safe_name}_Macro_F1"
        ] = comparator_macro


        row[
            f"{safe_name}_High_Risk_Recall"
        ] = comparator_high


        row[
            f"Delta_Macro_F1_LR_minus_{safe_name}"
        ] = (

            lr_macro
            - comparator_macro
        )


        row[
            f"Delta_High_Recall_LR_minus_{safe_name}"
        ] = (

            lr_high
            - comparator_high
        )


    bootstrap_records.append(
        row
    )


    if (
        (bootstrap_id + 1)
#         % 5000
        == 0
    ):

        print(
            f"Completed "
            f"{bootstrap_id + 1:,}"
            f"/{N_BOOTSTRAPS:,}"
        )


bootstrap_df = pd.DataFrame(
    bootstrap_records
)


# ------------------------------------------------------------
# 9. PAIRWISE SUMMARY
# ------------------------------------------------------------

pairwise_rows = []


for comparator in COMPARATORS:


    safe_name = (
        comparator
        .replace(
            " ",
            "_"
        )
    )


    macro_delta_column = (
        f"Delta_Macro_F1_"
        f"LR_minus_{safe_name}"
    )


    high_delta_column = (
        f"Delta_High_Recall_"
        f"LR_minus_{safe_name}"
    )


    # --------------------------------------------------------
    # OBSERVED differences from original 31-student test set
    # --------------------------------------------------------

    observed_lr_macro = macro_f1(

        predictions["Actual"],

        predictions[
            REFERENCE_MODEL
        ]
    )


    observed_comp_macro = macro_f1(

        predictions["Actual"],

        predictions[
            comparator
        ]
    )


    observed_lr_high = high_risk_recall(

        predictions["Actual"],

        predictions[
            REFERENCE_MODEL
        ]
    )


    observed_comp_high = high_risk_recall(

        predictions["Actual"],

        predictions[
            comparator
        ]
    )


    observed_macro_delta = (

        observed_lr_macro
        - observed_comp_macro
    )


    observed_high_delta = (

        observed_lr_high
        - observed_comp_high
    )


    # --------------------------------------------------------
    # BOOTSTRAP DISTRIBUTIONS
    # --------------------------------------------------------

    macro_deltas = (
        bootstrap_df[
            macro_delta_column
        ]
        .to_numpy()
    )


    high_deltas = (
        bootstrap_df[
            high_delta_column
        ]
        .to_numpy()
    )


    macro_ci_low, macro_ci_high = (
        np.percentile(

            macro_deltas,

            [2.5, 97.5]
        )
    )


    high_ci_low, high_ci_high = (
        np.percentile(

            high_deltas,

            [2.5, 97.5]
        )
    )


    # --------------------------------------------------------
    # HOW OFTEN LR BEATS / TIES / LOSES TO COMPARATOR
    # --------------------------------------------------------

    lr_macro_win_percent = (

        np.mean(
            macro_deltas > 0
        )

        * 100
    )


    macro_tie_percent = (

        np.mean(
            np.isclose(
                macro_deltas,
                0
            )
        )

        * 100
    )


    lr_macro_loss_percent = (

        np.mean(
            macro_deltas < 0
        )

        * 100
    )


    lr_high_win_percent = (

        np.mean(
            high_deltas > 0
        )

        * 100
    )


    high_tie_percent = (

        np.mean(
            np.isclose(
                high_deltas,
                0
            )
        )

        * 100
    )


    lr_high_loss_percent = (

        np.mean(
            high_deltas < 0
        )

        * 100
    )


    pairwise_rows.append({

        "Reference_Model":
            REFERENCE_MODEL,

        "Comparator":
            comparator,

        "Observed_Delta_Macro_F1":
            observed_macro_delta,

        "Macro_F1_CI_Lower_95":
            macro_ci_low,

        "Macro_F1_CI_Upper_95":
            macro_ci_high,

        "LR_Higher_Macro_F1_Percent":
            lr_macro_win_percent,

        "Macro_F1_Tie_Percent":
            macro_tie_percent,

        "LR_Lower_Macro_F1_Percent":
            lr_macro_loss_percent,

        "Observed_Delta_High_Risk_Recall":
            observed_high_delta,

        "High_Recall_CI_Lower_95":
            high_ci_low,

        "High_Recall_CI_Upper_95":
            high_ci_high,

        "LR_Higher_High_Recall_Percent":
            lr_high_win_percent,

        "High_Recall_Tie_Percent":
            high_tie_percent,

        "LR_Lower_High_Recall_Percent":
            lr_high_loss_percent
    })


pairwise_df = pd.DataFrame(
    pairwise_rows
)


# ------------------------------------------------------------
# 10. INDIVIDUAL MODEL MACRO-F1 BOOTSTRAP INTERVALS
# ------------------------------------------------------------

model_interval_rows = []


model_bootstrap_columns = {

    "Logistic Regression":
        "LR_Macro_F1",

    "Stacking":
        "Stacking_Macro_F1",

    "Soft Voting":
        "Soft_Voting_Macro_F1",

    "Random Forest":
        "Random_Forest_Macro_F1"
}


for model_name, column in (
    model_bootstrap_columns.items()
):


    values = (
        bootstrap_df[
            column
        ]
        .to_numpy()
    )


    lower, upper = np.percentile(

        values,

        [2.5, 97.5]
    )


    observed_value = macro_f1(

        predictions["Actual"],

        predictions[
            model_name
        ]
    )


    model_interval_rows.append({

        "Model":
            model_name,

        "Observed_Macro_F1":
            observed_value,

        "Bootstrap_Mean_Macro_F1":
            np.mean(
                values
            ),

        "Bootstrap_SD_Macro_F1":
            np.std(
                values,
                ddof=1
            ),

        "Macro_F1_CI_Lower_95":
            lower,

        "Macro_F1_CI_Upper_95":
            upper
    })


model_intervals_df = pd.DataFrame(
    model_interval_rows
)


# ------------------------------------------------------------
# 11. SAVE ALL OUTPUTS
# ------------------------------------------------------------

bootstrap_df.to_csv(

    "kaggle_bootstrap_20000_raw_draws.csv",

    index=False
)


pairwise_df.to_csv(

    "kaggle_bootstrap_pairwise_summary.csv",

    index=False
)


model_intervals_df.to_csv(

    "kaggle_bootstrap_model_intervals.csv",

    index=False
)


metadata = {

    "input_file":
        FILE_NAME,

    "n_test_students":
        int(
            len(predictions)
        ),

    "class_counts":
        actual_counts,

    "n_bootstrap_resamples":
        N_BOOTSTRAPS,

    "bootstrap_seed":
        BOOTSTRAP_SEED,

    "sampling":
        (
            "paired class-stratified "
            "sampling with replacement"
        ),

    "reference_model":
        REFERENCE_MODEL,

    "comparators":
        COMPARATORS,

    "principal_metric":
        "Macro F1",

    "secondary_metric":
        "High-Risk Recall"
}


with open(

    "kaggle_bootstrap_metadata.json",

    "w"

) as file:

    json.dump(

        metadata,

        file,

        indent=2
    )


# ------------------------------------------------------------
# 12. PRINT FINAL RESULTS
# ------------------------------------------------------------

print(
    "\n" + "=" * 110
)

print(
    "FINAL PAIRED STRATIFIED BOOTSTRAP RESULTS"
)

print(
    "=" * 110
)


print(

    pairwise_df
    .round(4)
    .to_string(
        index=False
    )
)


print(
    "\n" + "=" * 110
)

print(
    "INDIVIDUAL MODEL MACRO-F1 BOOTSTRAP INTERVALS"
)

print(
    "=" * 110
)


print(

    model_intervals_df
    .round(4)
    .to_string(
        index=False
    )
)


print(
    "\nBOOTSTRAP COMPLETE."
)


print(
    "\nSaved:"
)

print(
    " - kaggle_bootstrap_pairwise_summary.csv"
)

print(
    " - kaggle_bootstrap_model_intervals.csv"
)

print(
    " - kaggle_bootstrap_20000_raw_draws.csv"
)

print(
    " - kaggle_bootstrap_metadata.json"
)


print(
    "\nThese files should be kept as the "
    "official secondary bootstrap evidence."
)
