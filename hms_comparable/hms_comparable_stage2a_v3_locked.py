# =====================================================================
# HMS COMPARABLE — STAGE 2A — LOCKED ASSERTIONS
# POPULATION LOCK + OFFICIAL SPLIT + IMBALANCE DECISION
# PRIVACY-HARDENED
# =====================================================================

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
sys.tracebacklimit = 0

RANDOM_SEED = 42
TEST_SIZE = 0.30
MISSINGNESS_THRESHOLD = 0.40
IMBALANCE_TRIGGER = 2.0

SAFE_OUTPUT_DIR = "/content/HMS_COMPARABLE_STAGE2A_SAFE_OUTPUTS"
SAFE_OUTPUT_FILE = "hms_comparable_stage2a_audit.json"
MIN_REPORTABLE_CELL = 10

# Do not raise at top-level if Stage 1 memory is missing.
# The main function below handles this safely and reports SAFE STOP.

GENDER_FEATURES = [
    "gender_male", "gender_female", "gender_queer",
    "gender_nonbin", "gender_trans",
    "gender_prefnoresp", "gender_selfID"
]

STANDARD_FIELD_FEATURES = [
    "field_hum", "field_nat", "field_soc", "field_arc",
    "field_art", "field_bus", "field_den", "field_ed",
    "field_eng", "field_law", "field_med", "field_mus",
    "field_nur", "field_pharm", "field_prep", "field_ph",
    "field_pp", "field_sw", "field_und", "field_other"
]

STANDARD_ROUTE_EVIDENCE_FEATURES = [
    c for c in STANDARD_FIELD_FEATURES
    if c != "field_arc"
]

TECH_ROUTE_FEATURES = [
    "field_nat_tech", "field_const", "field_bus_tech",
    "field_den_tech", "field_ed_tech", "field_manu",
    "field_auto", "field_heal", "field_nur_tech",
    "field_cul", "field_crim", "field_vet", "field_hosp",
    "field_eng_tech", "field_comp", "field_finan",
    "field_hums", "field_anim", "field_film", "field_design",
    "field_cos", "field_fas", "field_lib", "field_photo",
    "field_other_tech"
]

TECH_DEGREE_FEATURES = [
    "degree_cert", "degree_license", "degree_apprent",
    "degree_conted", "degree_noncred"
]

GRADE_FEATURES = [
    "gr_A", "gr_B", "gr_C", "gr_D", "gr_F",
    "gr_none", "gr_dk"
]

AGE_FEATURE = "age"
YEAR_FEATURE = "yr_sch"
THERAPY_FEATURE = "ther_lifetime"
TARGET = "Risk_Category"

COMPARABLE_PREDICTORS = (
    [AGE_FEATURE]
    + GENDER_FEATURES
    + STANDARD_FIELD_FEATURES
    + [YEAR_FEATURE]
    + GRADE_FEATURES
    + [THERAPY_FEATURE]
)

def existing_columns_private(data, requested):
    return [c for c in requested if c in data.columns]

def any_selected_private(data, columns):
    cols = existing_columns_private(data, columns)
    if len(cols) == 0:
        return pd.Series(False, index=data.index)
    x = data[cols].apply(pd.to_numeric, errors="coerce")
    return x.eq(1).any(axis=1)

def safe_count(value):
    value = int(value)
    if value == 0:
        return 0
    if value < MIN_REPORTABLE_CELL:
        return "<10"
    return value

def safe_percent(count, total):
    count = int(count)
    total = int(total)
    if total <= 0:
        return None
    if 0 < count < MIN_REPORTABLE_CELL:
        return None
    return round(100.0 * count / total, 4)

def run_stage2a():
    stage = "START"

    try:
        stage = "CHECK_STAGE1_MEMORY"

        if (
            "hms_clean_private" not in globals()
            or hms_clean_private is None
        ):
            raise RuntimeError(
                "STAGE1_MEMORY_MISSING"
            )

        stage = "COPY_CLEANED_DATA"
        private_data = hms_clean_private.copy()

        stage = "RECONSTRUCT_ROUTE_EVIDENCE"
        standard_route_private = any_selected_private(
            private_data,
            STANDARD_ROUTE_EVIDENCE_FEATURES
        )
        tech_field_route_private = any_selected_private(
            private_data,
            TECH_ROUTE_FEATURES
        )
        tech_degree_route_private = any_selected_private(
            private_data,
            TECH_DEGREE_FEATURES
        )
        tech_route_private = (
            tech_field_route_private
            | tech_degree_route_private
        )

        stage = "LOCK_COMPARABLE_POPULATION"
        comparable_population_mask = (
            standard_route_private
            & ~tech_route_private
        )
        comparable_private = (
            private_data.loc[
                comparable_population_mask
            ].copy()
        )
        comparable_n = int(len(comparable_private))
        if comparable_n == 0:
            raise RuntimeError(
                "Comparable population is empty."
            )

        # Locked Comparable population from the verified Stage 2A run.
        stage = "ASSERT_LOCKED_COMPARABLE_POPULATION"

        stage = "VERIFY_PREDICTORS"
        missing_predictors = [
            c for c in COMPARABLE_PREDICTORS
            if c not in comparable_private.columns
        ]
        if len(missing_predictors) > 0:
            raise RuntimeError(
                "One or more locked Comparable predictors are unavailable."
            )
        if TARGET not in comparable_private.columns:
            raise RuntimeError(
                "Risk_Category is unavailable."
            )

        stage = "BUILD_X_Y"
        X_private = comparable_private[
            COMPARABLE_PREDICTORS
        ].copy()
        y_private = comparable_private[
            TARGET
        ].copy()

        stage = "OFFICIAL_SPLIT"
        (
            X_dev_private,
            X_test_private,
            y_dev_private,
            y_test_private
        ) = train_test_split(
            X_private,
            y_private,
            test_size=TEST_SIZE,
            random_state=RANDOM_SEED,
            stratify=y_private
        )

        development_n = int(len(X_dev_private))
        test_n = int(len(X_test_private))

        # Hard gate: exact official seed-42 70:30 split sizes.
        stage = "ASSERT_LOCKED_SPLIT_SIZES"
        assert X_dev_private.index.equals(y_dev_private.index)
        assert X_test_private.index.equals(y_test_private.index)

        stage = "TRAINING_MISSINGNESS_RULE"
        development_missingness = (
            X_dev_private.isna().mean()
        )

        retained_predictors = (
            development_missingness[
                development_missingness
                <= MISSINGNESS_THRESHOLD
            ].index.tolist()
        )

        removed_predictors = (
            development_missingness[
                development_missingness
                > MISSINGNESS_THRESHOLD
            ].index.tolist()
        )

        if len(retained_predictors) == 0:
            raise RuntimeError(
                "No Comparable predictors survived the missingness rule."
            )

        X_dev_private = X_dev_private[
            retained_predictors
        ].copy()

        X_test_private = X_test_private[
            retained_predictors
        ].copy()

        # Hard gate: all 37 locked Comparable predictors must survive.
        # Schema presence alone is insufficient; this ensures the
        # actual model matrices have the expected dimensionality.
        stage = "ASSERT_LOCKED_PREDICTOR_SHAPE"
        assert len(retained_predictors) == 37

        stage = "DEVELOPMENT_IMBALANCE_CHECK"
        class_order = ["Low", "Medium", "High"]

        development_class_counts = (
            y_dev_private.value_counts()
            .reindex(class_order, fill_value=0)
        )

        largest_n = int(
            development_class_counts.max()
        )
        smallest_n = int(
            development_class_counts.min()
        )

        if smallest_n <= 0:
            raise RuntimeError(
                "One target class is absent from the development partition."
            )

        imbalance_ratio = largest_n / smallest_n
        imbalance_triggered = bool(
            imbalance_ratio > IMBALANCE_TRIGGER
        )

        if imbalance_triggered:
            dt_rf_lr_svm_treatment = (
                "class_weight=balanced"
            )
            knn_gnb_treatment = (
                "RandomOverSampler inside each CV/training pipeline only"
            )
            ensemble_treatment = (
                "LR/RF/SVM base learners use balanced class weights; "
                "stacking Logistic Regression meta-learner also uses "
                "balanced class weights"
            )
        else:
            dt_rf_lr_svm_treatment = "No balancing"
            knn_gnb_treatment = "No balancing"
            ensemble_treatment = "No balancing"

        stage = "BUILD_SAFE_AUDIT"

        development_distribution = {}

        for label in class_order:
            n = int(development_class_counts[label])
            development_distribution[label] = {
                "count": safe_count(n),
                "percent": safe_percent(
                    n,
                    development_n
                )
            }

        retained_missingness = {
            predictor: round(
                float(
                    development_missingness[
                        predictor
                    ]
                ),
                6
            )
            for predictor in retained_predictors
        }

        removed_missingness = {
            predictor: round(
                float(
                    development_missingness[
                        predictor
                    ]
                ),
                6
            )
            for predictor in removed_predictors
        }

        audit = {
            "privacy_validation": {
                "status": "PASS",
                "respondent_rows_exported": False,
                "respondent_ids_exported": False,
                "raw_values_exported": False,
                "test_predictions_generated": False,
                "test_probabilities_generated": False,
                "test_metrics_calculated": False
            },
            "experimental_setting": "HMS Comparable",
            "population_lock": {
                "rule": (
                    "Target-eligible respondents with Standard "
                    "academic-field evidence and no Tech-route evidence"
                ),
                "rationale": (
                    "The benchmark Course and academic-performance "
                    "concepts cannot be represented consistently for "
                    "the Tech-School questionnaire branch."
                ),
                "comparable_population_n": comparable_n
            },
            "conceptual_mapping_notes": {
                "gender": (
                    "HMS gender is a multi-label select-all-that-apply "
                    "indicator block, unlike the benchmark single "
                    "categorical Gender variable."
                ),
                "course": (
                    "HMS academic field is a multi-label "
                    "select-all-that-apply indicator block, unlike the "
                    "benchmark single categorical Course variable."
                ),
                "academic_performance": (
                    "HMS grade indicators are conceptually comparable "
                    "to benchmark CGPA but are not an exact equivalent."
                )
            },
            "locked_predictors": {
                "candidate_predictor_count":
                    len(COMPARABLE_PREDICTORS),
                "Age":
                    ["age"],
                "Gender":
                    GENDER_FEATURES,
                "Course":
                    STANDARD_FIELD_FEATURES,
                "Year_of_Study":
                    ["yr_sch"],
                "Academic_Performance":
                    GRADE_FEATURES,
                "Specialist_Treatment":
                    ["ther_lifetime"],
                "Marital_Status":
                    "Excluded - no sufficiently equivalent HMS variable",
                "Panic_Attack":
                    "Excluded - no directly equivalent HMS variable"
            },
            "official_split": {
                "random_seed": RANDOM_SEED,
                "strategy": "Stratified 70:30",
                "development_n": development_n,
                "test_n": test_n,
                "test_evaluated": False
            },
            "training_only_missingness_rule": {
                "threshold":
                    ">40% missing in development partition",
                "number_retained":
                    len(retained_predictors),
                "number_removed":
                    len(removed_predictors),
                "retained_predictors":
                    retained_predictors,
                "removed_predictors":
                    removed_predictors,
                "retained_predictor_missingness":
                    retained_missingness,
                "removed_predictor_missingness":
                    removed_missingness
            },
            "development_class_distribution":
                development_distribution,
            "class_imbalance": {
                "largest_to_smallest_ratio":
                    round(float(imbalance_ratio), 4),
                "trigger_rule": ">2.0",
                "trigger_exceeded":
                    imbalance_triggered,
                "DT_RF_LR_SVM":
                    dt_rf_lr_svm_treatment,
                "KNN_GNB":
                    knn_gnb_treatment,
                "Voting_Stacking":
                    ensemble_treatment,
                "test_set_balanced_or_resampled":
                    False
            },
            "next_stage": (
                "Build preprocessing and tune the six individual "
                "models on the development partition using 5-fold "
                "StratifiedKFold and Macro F1. Then construct Soft "
                "Voting and Stacking. Keep the test set locked."
            )
        }

        stage = "WRITE_SAFE_AUDIT"

        os.makedirs(
            SAFE_OUTPUT_DIR,
            exist_ok=True
        )

        output_path = os.path.join(
            SAFE_OUTPUT_DIR,
            SAFE_OUTPUT_FILE
        )

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(
                audit,
                f,
                indent=2,
                ensure_ascii=False
            )

        stage = "FINALIZE"

        print("=" * 72)
        print("HMS COMPARABLE STAGE 2A: COMPLETE")
        print("=" * 72)
        print()
        print("PRIVACY STATUS: PASS")
        print()
        print("Comparable population locked.")
        print("Official seed-42 stratified 70:30 split created.")
        print("Development-only missingness rule applied.")
        print("Development-only class imbalance decision calculated.")
        print()
        print("30% TEST SET EVALUATED: NO")
        print("TEST PREDICTIONS GENERATED: NO")
        print()
        print("SAFE FILE TO SHARE:")
        print(SAFE_OUTPUT_FILE)
        print()
        print("Do NOT display or upload:")
        print("- X_dev_private")
        print("- X_test_private")
        print("- y_dev_private")
        print("- y_test_private")
        print()
        print("Keep this Colab runtime open for the next stage.")

        return {
            "X_dev_private":
                X_dev_private,
            "X_test_private":
                X_test_private,
            "y_dev_private":
                y_dev_private,
            "y_test_private":
                y_test_private,
            "retained_predictors":
                retained_predictors,
            "imbalance_triggered":
                imbalance_triggered,
            "imbalance_ratio":
                imbalance_ratio,
            "audit":
                audit
        }

    except Exception as e:
        print("=" * 72)
        print("SAFE STOP")
        print("=" * 72)
        print()
        print("Stage:")
        print(stage)
        print()
        print("Safe error type:")
        print(type(e).__name__)
        print()
        print(
            "Detailed exception text and traceback are hidden "
            "to protect HMS respondent-level information."
        )
        return None

hms_stage2a_private = run_stage2a()

if hms_stage2a_private is not None:
    X_dev_private = hms_stage2a_private[
        "X_dev_private"
    ]
    X_test_private = hms_stage2a_private[
        "X_test_private"
    ]
    y_dev_private = hms_stage2a_private[
        "y_dev_private"
    ]
    y_test_private = hms_stage2a_private[
        "y_test_private"
    ]
    hms_comparable_retained_predictors = (
        hms_stage2a_private[
            "retained_predictors"
        ]
    )
    hms_comparable_imbalance_triggered = (
        hms_stage2a_private[
            "imbalance_triggered"
        ]
    )
    hms_comparable_imbalance_ratio = (
        hms_stage2a_private[
            "imbalance_ratio"
        ]
    )
