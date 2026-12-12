# =====================================================================
# HMS COMPARABLE — OFFICIAL ONE-TIME INDEPENDENT TEST EVALUATION
# 8 FROZEN APPROACHES + 2 DUMMY BASELINES
#
# PRINCIPAL METRIC: MACRO F1
# NO RETUNING
# NO REFITTING OF THE 8 OFFICIAL APPROACHES
# NO TEST RESAMPLING
# NO THRESHOLD CHANGES
# RESPONDENT-LEVEL PREDICTIONS/PROBABILITIES REMAIN PRIVATE IN MEMORY
# =====================================================================

import os
import sys
import json
import hashlib
import warnings
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np

from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

warnings.filterwarnings("ignore")
sys.tracebacklimit = 0

RANDOM_SEED = 42

EXPECTED_DEV_N = 48878
EXPECTED_TEST_N = 20948
EXPECTED_FEATURES = 37

CLASS_ORDER = ["Low", "Medium", "High"]

EXPECTED_DEV_INDEX_SHA256 = (
    "ca3284aec3ab6e2094cbaf1e9c781d5151b460119617cba4d8f7859cee277cb5"
)

EXPECTED_TEST_INDEX_SHA256 = (
    "da4198fd35cbe82a640414e1c1d5f1c29a879715190cbb3ac6e88551774fab8a"
)

PRETEST_FREEZE_TIMESTAMP = "2026-10-05T22:08:45.032403+08:00"

SAFE_OUTPUT_DIR = "/content/HMS_COMPARABLE_FINAL_TEST_SAFE_OUTPUTS"
SAFE_RESULTS_FILE = "hms_comparable_final_test_results.json"

SUPPRESSION_THRESHOLD = 10


def safe_index_fingerprint(index):
    h = hashlib.sha256()
    for value in index:
        h.update(str(value).encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def validate_labels(y):
    observed = set(np.asarray(y, dtype=object).tolist())
    expected = set(CLASS_ORDER)
    if observed != expected:
        raise RuntimeError("TEST_CLASS_SET_MISMATCH")


def safe_confusion_matrix(cm, threshold=SUPPRESSION_THRESHOLD):
    arr = np.asarray(cm, dtype=int)
    if arr.ndim != 2:
        raise RuntimeError("CONFUSION_MATRIX_DIMENSION_ERROR")

    suppressed = (arr > 0) & (arr < threshold)

    changed = True
    while changed:
        changed = False

        for i in range(arr.shape[0]):
            idx = np.where(suppressed[i])[0]
            if len(idx) == 1:
                candidates = [
                    j for j in range(arr.shape[1])
                    if not suppressed[i, j] and arr[i, j] > 0
                ]
                if candidates:
                    j = min(candidates, key=lambda c: arr[i, c])
                    suppressed[i, j] = True
                    changed = True

        for j in range(arr.shape[1]):
            idx = np.where(suppressed[:, j])[0]
            if len(idx) == 1:
                candidates = [
                    i for i in range(arr.shape[0])
                    if not suppressed[i, j] and arr[i, j] > 0
                ]
                if candidates:
                    i = min(candidates, key=lambda r: arr[r, j])
                    suppressed[i, j] = True
                    changed = True

    safe = []
    for i in range(arr.shape[0]):
        row = []
        for j in range(arr.shape[1]):
            if suppressed[i, j]:
                row.append("<10")
            else:
                row.append(int(arr[i, j]))
        safe.append(row)

    return safe


def aggregate_metrics(y_true, y_pred):
    y_true_arr = np.asarray(y_true, dtype=object)
    y_pred_arr = np.asarray(y_pred, dtype=object)

    if len(y_pred_arr) != EXPECTED_TEST_N:
        raise RuntimeError("PREDICTION_LENGTH_MISMATCH")

    if not set(y_pred_arr.tolist()).issubset(set(CLASS_ORDER)):
        raise RuntimeError("PREDICTED_CLASS_OUTSIDE_LOCKED_LABEL_SET")

    cm = confusion_matrix(
        y_true_arr,
        y_pred_arr,
        labels=CLASS_ORDER
    )

    per_class_precision = precision_score(
        y_true_arr,
        y_pred_arr,
        labels=CLASS_ORDER,
        average=None,
        zero_division=0
    )
    per_class_recall = recall_score(
        y_true_arr,
        y_pred_arr,
        labels=CLASS_ORDER,
        average=None,
        zero_division=0
    )
    per_class_f1 = f1_score(
        y_true_arr,
        y_pred_arr,
        labels=CLASS_ORDER,
        average=None,
        zero_division=0
    )

    supports = np.array([
        int(np.sum(y_true_arr == label))
        for label in CLASS_ORDER
    ])

    return {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true_arr, y_pred_arr)
        ),
        "macro_precision": float(
            precision_score(
                y_true_arr,
                y_pred_arr,
                labels=CLASS_ORDER,
                average="macro",
                zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true_arr,
                y_pred_arr,
                labels=CLASS_ORDER,
                average="macro",
                zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true_arr,
                y_pred_arr,
                labels=CLASS_ORDER,
                average="macro",
                zero_division=0
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true_arr,
                y_pred_arr,
                labels=CLASS_ORDER,
                average="weighted",
                zero_division=0
            )
        ),
        "per_class": {
            label: {
                "precision": float(per_class_precision[i]),
                "recall": float(per_class_recall[i]),
                "f1": float(per_class_f1[i]),
                "support": int(supports[i]),
            }
            for i, label in enumerate(CLASS_ORDER)
        },
        "confusion_matrix_labels": list(CLASS_ORDER),
        "confusion_matrix_privacy_safe": safe_confusion_matrix(cm),
    }


def extract_probabilities_if_available(model, X):
    if not hasattr(model, "predict_proba"):
        return None

    p = np.asarray(model.predict_proba(X))

    if p.shape != (EXPECTED_TEST_N, len(CLASS_ORDER)):
        raise RuntimeError("TEST_PROBABILITY_SHAPE_MISMATCH")

    if not np.isfinite(p).all():
        raise RuntimeError("TEST_PROBABILITY_NONFINITE")

    if not np.allclose(p.sum(axis=1), 1.0, atol=1e-5):
        raise RuntimeError("TEST_PROBABILITY_ROW_SUM_MISMATCH")

    return p


def run_official_final_test():
    stage = "START"

    try:
        stage = "PRETEST_GUARDS"

        if globals().get(
            "hms_comparable_final_test_evaluated_private",
            False
        ):
            raise RuntimeError("FINAL_TEST_ALREADY_EVALUATED_IN_THIS_RUNTIME")

        final_path = os.path.join(
            SAFE_OUTPUT_DIR,
            SAFE_RESULTS_FILE
        )

        if os.path.exists(final_path):
            raise RuntimeError("FINAL_TEST_RESULT_FILE_ALREADY_EXISTS")

        required = [
            "X_dev_private",
            "y_dev_private",
            "X_test_private",
            "y_test_private",
            "hms_comparable_official_frozen_models_private",
            "hms_comparable_official_ensemble_models_private",
        ]

        if not all(
            name in globals() and globals()[name] is not None
            for name in required
        ):
            raise RuntimeError("REQUIRED_FROZEN_OBJECT_MISSING")

        stage = "VERIFY_LOCKED_SPLIT"

        assert X_dev_private.shape == (
            EXPECTED_DEV_N,
            EXPECTED_FEATURES
        )
        assert len(y_dev_private) == EXPECTED_DEV_N

        assert X_test_private.shape == (
            EXPECTED_TEST_N,
            EXPECTED_FEATURES
        )
        assert len(y_test_private) == EXPECTED_TEST_N

        assert X_dev_private.index.equals(y_dev_private.index)
        assert X_test_private.index.equals(y_test_private.index)

        dev_fingerprint = safe_index_fingerprint(
            X_dev_private.index
        )
        test_fingerprint = safe_index_fingerprint(
            X_test_private.index
        )

        if dev_fingerprint != EXPECTED_DEV_INDEX_SHA256:
            raise RuntimeError("DEVELOPMENT_SPLIT_FINGERPRINT_MISMATCH")

        if test_fingerprint != EXPECTED_TEST_INDEX_SHA256:
            raise RuntimeError("TEST_SPLIT_FINGERPRINT_MISMATCH")

        validate_labels(y_test_private)

        stage = "VERIFY_FROZEN_APPROACHES"

        individual = hms_comparable_official_frozen_models_private
        ensembles = hms_comparable_official_ensemble_models_private

        required_individual = [
            "Decision Tree",
            "SVM",
            "Gaussian Naive Bayes",
            "Random Forest",
            "KNN",
            "Logistic Regression",
        ]

        required_ensembles = [
            "Soft Voting",
            "Stacking",
        ]

        if set(individual.keys()) != set(required_individual):
            raise RuntimeError("INDIVIDUAL_MODEL_SET_MISMATCH")

        if set(ensembles.keys()) != set(required_ensembles):
            raise RuntimeError("ENSEMBLE_MODEL_SET_MISMATCH")

        official_models = {
            "Decision Tree": individual["Decision Tree"],
            "SVM": individual["SVM"],
            "Gaussian Naive Bayes": individual["Gaussian Naive Bayes"],
            "Random Forest": individual["Random Forest"],
            "KNN": individual["KNN"],
            "Logistic Regression": individual["Logistic Regression"],
            "Soft Voting": ensembles["Soft Voting"],
            "Stacking": ensembles["Stacking"],
        }

        stage = "EVALUATE_FROZEN_APPROACHES"

        private_predictions = {}
        private_probabilities = {}
        aggregate_results = {}

        print("=" * 72)
        print("HMS COMPARABLE — OFFICIAL INDEPENDENT TEST EVALUATION")
        print("=" * 72)
        print()
        print("Frozen approaches: 8")
        print("Independent test N: 20,948")
        print("Principal metric: Macro F1")
        print("Retuning: NO")
        print("Official model refitting: NO")
        print("Test resampling: NO")
        print("Threshold adjustment: NO")
        print()
        print("Evaluating frozen approaches...")

        for name, model in official_models.items():
            print(f"- {name}")

            pred = np.asarray(
                model.predict(X_test_private),
                dtype=object
            )

            private_predictions[name] = pred

            prob = extract_probabilities_if_available(
                model,
                X_test_private
            )
            if prob is not None:
                private_probabilities[name] = prob

            aggregate_results[name] = aggregate_metrics(
                y_test_private,
                pred
            )

        stage = "DUMMY_BASELINES"

        dummy_X_dev = np.zeros((EXPECTED_DEV_N, 1), dtype=np.uint8)
        dummy_X_test = np.zeros((EXPECTED_TEST_N, 1), dtype=np.uint8)

        dummy_models = {
            "Dummy Most Frequent": DummyClassifier(
                strategy="most_frequent"
            ),
            "Dummy Stratified": DummyClassifier(
                strategy="stratified",
                random_state=RANDOM_SEED
            ),
        }

        dummy_results = {}

        for name, dummy in dummy_models.items():
            dummy.fit(dummy_X_dev, y_dev_private)
            pred = np.asarray(
                dummy.predict(dummy_X_test),
                dtype=object
            )
            dummy_results[name] = aggregate_metrics(
                y_test_private,
                pred
            )

        stage = "STORE_PRIVATE_TEST_OUTPUTS"

        globals()[
            "hms_comparable_final_test_predictions_private"
        ] = private_predictions

        globals()[
            "hms_comparable_final_test_probabilities_private"
        ] = private_probabilities

        globals()[
            "hms_comparable_final_test_evaluated_private"
        ] = True

        stage = "SAVE_SAFE_RESULTS"

        completed_utc = datetime.now(timezone.utc).isoformat()
        completed_malaysia = datetime.now(
            ZoneInfo("Asia/Kuala_Lumpur")
        ).isoformat()

        test_class_counts = {
            label: int(
                np.sum(
                    np.asarray(y_test_private, dtype=object) == label
                )
            )
            for label in CLASS_ORDER
        }

        ranking = sorted(
            [
                {
                    "model": name,
                    "macro_f1": result["macro_f1"],
                }
                for name, result in aggregate_results.items()
            ],
            key=lambda x: x["macro_f1"],
            reverse=True
        )

        safe_results = {
            "experimental_setting": "HMS Comparable",
            "stage": "official_one_time_independent_test",
            "pretest_freeze_timestamp_asia_kuala_lumpur": (
                PRETEST_FREEZE_TIMESTAMP
            ),
            "test_completed_timestamp_utc": completed_utc,
            "test_completed_timestamp_asia_kuala_lumpur": (
                completed_malaysia
            ),
            "protocol": {
                "development_n": EXPECTED_DEV_N,
                "test_n": EXPECTED_TEST_N,
                "predictor_count": EXPECTED_FEATURES,
                "random_seed": RANDOM_SEED,
                "principal_metric": "Macro F1",
                "approaches_evaluated": 8,
                "official_model_refitting": False,
                "hyperparameters_retuned": False,
                "test_resampled": False,
                "thresholds_changed_using_test": False,
                "test_evaluated_once_in_this_frozen_run": True,
            },
            "split_verification": {
                "development_index_sha256": dev_fingerprint,
                "test_index_sha256": test_fingerprint,
                "development_fingerprint_match": True,
                "test_fingerprint_match": True,
            },
            "test_class_counts": test_class_counts,
            "official_results": aggregate_results,
            "official_macro_f1_ranking": ranking,
            "dummy_baselines": dummy_results,
            "privacy": {
                "respondent_rows_exported": False,
                "respondent_ids_exported": False,
                "individual_predictions_exported": False,
                "individual_probabilities_exported": False,
                "raw_confusion_matrix_small_cells_exported": False,
                "confusion_matrix_nonzero_cells_below_10_suppressed": True,
                "complementary_suppression_applied": True,
                "fitted_model_objects_exported": False,
            },
            "post_test_rule": (
                "No model, hyperparameter, threshold, feature set, "
                "resampling rule, or ensemble definition may be changed "
                "in response to these test results and then re-evaluated "
                "on this same independent test set."
            ),
        }

        os.makedirs(SAFE_OUTPUT_DIR, exist_ok=True)

        with open(
            final_path,
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(
                safe_results,
                f,
                indent=2,
                ensure_ascii=False
            )

        stage = "PRINT_SAFE_RESULTS"

        print()
        print("=" * 72)
        print("HMS COMPARABLE OFFICIAL INDEPENDENT TEST: COMPLETE")
        print("=" * 72)
        print()
        print("PRIVACY STATUS: PASS")
        print("Independent test evaluated: YES — ONE OFFICIAL RUN")
        print("Official approaches evaluated: 8")
        print("Hyperparameters retuned: NO")
        print("Official models refit on test: NO")
        print("Test resampled: NO")
        print("Thresholds changed using test: NO")
        print("Respondent-level predictions exported: NO")
        print("Respondent-level probabilities exported: NO")
        print()
        print("OFFICIAL TEST MACRO F1 RANKING:")

        for i, item in enumerate(ranking, start=1):
            print(
                f"{i}. {item['model']}: "
                f"{item['macro_f1']:.6f}"
            )

        print()
        print("DUMMY BASELINES:")
        for name, result in dummy_results.items():
            print(
                f"- {name}: Macro F1 = "
                f"{result['macro_f1']:.6f}"
            )

        print()
        print("SAFE FILE TO SHARE:")
        print(SAFE_RESULTS_FILE)
        print()
        print("PRIVATE IN-MEMORY OBJECTS FOR LATER BOOTSTRAP:")
        print("hms_comparable_final_test_predictions_private")
        print("hms_comparable_final_test_probabilities_private")
        print()
        print(
            "DO NOT retune, alter thresholds, redefine models, "
            "or rerun the final test in response to these results."
        )

        return safe_results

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
        print("Raw HMS values displayed: NO")
        print()
        print(
            "If this stopped before the final result block was printed, "
            "do not modify models or inspect respondent-level test data."
        )
        return None


# IMPORTANT:
# This call performs the official independent test evaluation.
# Do not execute this file until it has been independently reviewed.
hms_comparable_final_test_safe_results = run_official_final_test()
