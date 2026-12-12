# =====================================================================
# HMS COMPARABLE — REBUILD OFFICIAL KERNEL SVM ONLY
# NO RETUNING — NO TEST EVALUATION
# =====================================================================

import os
import sys
import json
import warnings

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
sys.tracebacklimit = 0

RANDOM_SEED = 42
EXPECTED_DEV_N = 48878
EXPECTED_TEST_N = 20948
EXPECTED_FEATURES = 37

SAFE_OUTPUT_DIR = "/content/HMS_COMPARABLE_REBUILT_OFFICIAL_SAFE_OUTPUTS"
FREEZE_FILE = "hms_comparable_official_individual_model_freeze.json"

GENDER_FEATURES = [
    "gender_male","gender_female","gender_queer","gender_nonbin",
    "gender_trans","gender_prefnoresp","gender_selfID"
]

STANDARD_FIELD_FEATURES = [
    "field_hum","field_nat","field_soc","field_arc","field_art","field_bus",
    "field_den","field_ed","field_eng","field_law","field_med","field_mus",
    "field_nur","field_pharm","field_prep","field_ph","field_pp","field_sw",
    "field_und","field_other"
]

GRADE_FEATURES = [
    "gr_A","gr_B","gr_C","gr_D","gr_F","gr_none","gr_dk"
]

def build_preprocessor(retained):
    numeric_features = ["age"] if "age" in retained else []
    year_features = ["yr_sch"] if "yr_sch" in retained else []

    binary_candidates = (
        GENDER_FEATURES
        + STANDARD_FIELD_FEATURES
        + GRADE_FEATURES
        + ["ther_lifetime"]
    )
    binary_features = [c for c in binary_candidates if c in retained]

    numeric_transformer = SkPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    year_transformer = SkPipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    binary_transformer = SkPipeline([
        ("imputer", SimpleImputer(strategy="most_frequent"))
    ])

    transformers = []
    if numeric_features:
        transformers.append(("numeric", numeric_transformer, numeric_features))
    if year_features:
        transformers.append(("year", year_transformer, year_features))
    if binary_features:
        transformers.append(("binary", binary_transformer, binary_features))

    return ColumnTransformer(transformers=transformers, remainder="drop")

def run_svm_only_rebuild():
    stage = "START"

    try:
        stage = "ASSERT_OFFICIAL_INPUTS"

        required = [
            "X_dev_private",
            "y_dev_private",
            "X_test_private",
            "y_test_private",
            "hms_comparable_retained_predictors",
            "hms_comparable_imbalance_triggered",
            "hms_comparable_official_frozen_models_private"
        ]

        if not all(
            name in globals() and globals()[name] is not None
            for name in required
        ):
            raise RuntimeError("REQUIRED_MEMORY_OBJECT_MISSING")

        # Require the five-model stage to have completed first.
        current = hms_comparable_official_frozen_models_private
        required_five = {
            "Decision Tree",
            "Gaussian Naive Bayes",
            "Random Forest",
            "KNN",
            "Logistic Regression"
        }
        if not required_five.issubset(set(current.keys())):
            raise RuntimeError("FAST_FIVE_NOT_COMPLETE")

        assert X_dev_private.shape == (EXPECTED_DEV_N, EXPECTED_FEATURES)
        assert len(y_dev_private) == EXPECTED_DEV_N
        assert X_test_private.shape == (EXPECTED_TEST_N, EXPECTED_FEATURES)
        assert len(y_test_private) == EXPECTED_TEST_N
        assert X_dev_private.index.equals(y_dev_private.index)
        assert X_test_private.index.equals(y_test_private.index)

        retained = list(hms_comparable_retained_predictors)
        assert len(retained) == EXPECTED_FEATURES
        assert bool(hms_comparable_imbalance_triggered) is True

        dev_counts = y_dev_private.value_counts().to_dict()
        assert int(dev_counts.get("Low", 0)) == 12318
        assert int(dev_counts.get("Medium", 0)) == 25637
        assert int(dev_counts.get("High", 0)) == 10923

        stage = "BUILD_OFFICIAL_KERNEL_SVM"

        svm = SkPipeline([
            ("preprocessor", build_preprocessor(retained)),
            ("model", SVC(
                C=1.0,
                kernel="rbf",
                gamma="scale",
                class_weight="balanced",
                probability=True,
                cache_size=2048,
                random_state=RANDOM_SEED
            ))
        ])

        stage = "REFIT_OFFICIAL_KERNEL_SVM"
        print("Refitting selected SVM configuration only...")
        svm.fit(X_dev_private, y_dev_private)
        print("SVM: REFIT COMPLETE")

        stage = "MERGE_OFFICIAL_MODELS"

        combined = dict(hms_comparable_official_frozen_models_private)
        combined["SVM"] = svm

        globals()["hms_comparable_official_frozen_models_private"] = combined
        globals()["hms_comparable_kernel_svc_frozen_private"] = svm

        # Final safety assertion: all six official individual models now exist.
        expected_six = {
            "Decision Tree",
            "SVM",
            "Gaussian Naive Bayes",
            "Random Forest",
            "KNN",
            "Logistic Regression"
        }
        if set(combined.keys()) != expected_six:
            raise RuntimeError("SIX_MODEL_SET_MISMATCH")

        stage = "SAVE_SAFE_FREEZE"

        freeze = {
            "experimental_setting": "HMS Comparable",
            "recovery_status": (
                "Rebuilt after runtime reset using previously selected "
                "official hyperparameters. Five non-SVM models were refit "
                "together and the official kernel SVM was refit separately. "
                "No model selection or retuning was repeated."
            ),
            "development_protocol": {
                "development_n": EXPECTED_DEV_N,
                "test_n": EXPECTED_TEST_N,
                "predictor_count": EXPECTED_FEATURES,
                "random_seed": RANDOM_SEED,
                "test_evaluated": False
            },
            "selected_models": {
                "Decision Tree": {
                    "params": {
                        "max_depth": 10,
                        "min_samples_leaf": 4,
                        "min_samples_split": 2
                    },
                    "development_cv_macro_f1": 0.411628511963,
                    "selection_method": "5-fold GridSearchCV"
                },
                "SVM": {
                    "params": {
                        "C": 1.0,
                        "kernel": "rbf",
                        "gamma": "scale"
                    },
                    "development_cv_macro_f1": 0.415449,
                    "selection_method": "5-fold HalvingGridSearchCV",
                    "probability_refit": True
                },
                "Gaussian Naive Bayes": {
                    "params": {"var_smoothing": 1e-11},
                    "development_cv_macro_f1": 0.301961698447,
                    "selection_method": "5-fold GridSearchCV"
                },
                "Random Forest": {
                    "params": {
                        "n_estimators": 500,
                        "max_depth": 20,
                        "min_samples_split": 5
                    },
                    "development_cv_macro_f1": 0.423742862957,
                    "selection_method": "5-fold GridSearchCV"
                },
                "KNN": {
                    "params": {
                        "n_neighbors": 11,
                        "weights": "uniform",
                        "metric": "euclidean",
                        "algorithm": "kd_tree"
                    },
                    "development_cv_macro_f1": 0.395557727389,
                    "selection_method": "5-fold GridSearchCV"
                },
                "Logistic Regression": {
                    "params": {"C": 1.0},
                    "development_cv_macro_f1": 0.398744869589,
                    "selection_method": "5-fold GridSearchCV"
                }
            },
            "imbalance_handling": {
                "Decision Tree": "class_weight=balanced",
                "SVM": "class_weight=balanced",
                "Random Forest": "class_weight=balanced",
                "Logistic Regression": "class_weight=balanced",
                "KNN": "RandomOverSampler in training pipeline",
                "Gaussian Naive Bayes": "RandomOverSampler in training pipeline",
                "test_resampled": False
            },
            "execution_note": {
                "five_non_svm_models_rebuilt_together": True,
                "svm_rebuilt_separately": True,
                "methodological_change": False
            },
            "privacy": {
                "respondent_rows_exported": False,
                "respondent_ids_exported": False,
                "test_predictions_generated": False,
                "test_probabilities_generated": False,
                "test_metrics_calculated": False,
                "fitted_model_objects_exported": False
            }
        }

        os.makedirs(SAFE_OUTPUT_DIR, exist_ok=True)
        with open(
            os.path.join(SAFE_OUTPUT_DIR, FREEZE_FILE),
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(freeze, f, indent=2, ensure_ascii=False)

        print()
        print("=" * 72)
        print("HMS COMPARABLE OFFICIAL SIX-MODEL REBUILD: COMPLETE")
        print("=" * 72)
        print()
        print("PRIVACY STATUS: PASS")
        print("Five non-SVM models present: YES")
        print("Official kernel SVM present: YES")
        print("Individual models refit: 6")
        print("Hyperparameters retuned: NO")
        print("Independent test evaluated: NO")
        print("Test predictions generated: NO")
        print()
        print("SAFE FILE TO SHARE:")
        print(FREEZE_FILE)
        print()
        print("NEXT: run the final pre-test ensemble freeze script.")

        return svm

    except Exception as e:
        print()
        print("=" * 72)
        print("SAFE STOP")
        print("=" * 72)
        print()
        print("Stage:", stage)
        print("Safe error type:", type(e).__name__)
        print()
        print("Detailed exception text/traceback hidden.")
        print("Independent test evaluated: NO")
        print("Raw HMS values displayed: NO")
        return None

hms_comparable_kernel_svc_frozen_private = run_svm_only_rebuild()
