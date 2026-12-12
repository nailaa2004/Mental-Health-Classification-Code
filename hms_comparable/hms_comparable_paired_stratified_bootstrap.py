# =====================================================================
# HMS COMPARABLE — PRIVACY-SAFE PAIRED STRATIFIED BOOTSTRAP
# Efficient multinomial implementation
#
# Uses only:
#   - y_test_private
#   - hms_comparable_final_test_predictions_private
#
# No model fitting
# No model inference
# No test-set re-evaluation
# No respondent-level export
# No bootstrap replicate export
# =====================================================================

import os
import sys
import json
import hashlib
import warnings
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.tracebacklimit = 0

RANDOM_SEED = 42
N_BOOTSTRAP = 20000
ALPHA = 0.05

EXPECTED_TEST_N = 20948
CLASS_ORDER = ["Low", "Medium", "High"]

EXPECTED_TEST_INDEX_SHA256 = (
    "da4198fd35cbe82a640414e1c1d5f1c29a879715190cbb3ac6e88551774fab8a"
)

SAFE_OUTPUT_DIR = "/content/HMS_COMPARABLE_BOOTSTRAP_SAFE_OUTPUTS"
CSV_FILE = "hms_comparable_paired_bootstrap_results.csv"
JSON_FILE = "hms_comparable_paired_bootstrap_metadata.json"

COMPARISONS = [
    ("Soft Voting", "Random Forest"),
    ("Random Forest", "SVM"),
    ("SVM", "Decision Tree"),
    ("Decision Tree", "Stacking"),
]


def safe_index_fingerprint(index):
    h = hashlib.sha256()
    for value in index:
        h.update(str(value).encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def macro_f1_from_confusion_matrix(cm):
    """
    cm shape: (..., 3, 3)
    rows=true class, cols=predicted class
    Returns macro F1 for each leading batch element.
    """
    cm = np.asarray(cm, dtype=np.float64)

    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    actual = cm.sum(axis=-1)
    predicted = cm.sum(axis=-2)

    precision = np.divide(
        tp,
        predicted,
        out=np.zeros_like(tp, dtype=np.float64),
        where=predicted != 0,
    )

    recall = np.divide(
        tp,
        actual,
        out=np.zeros_like(tp, dtype=np.float64),
        where=actual != 0,
    )

    denom = precision + recall

    f1 = np.divide(
        2.0 * precision * recall,
        denom,
        out=np.zeros_like(tp, dtype=np.float64),
        where=denom != 0,
    )

    return f1.mean(axis=-1)


def observed_confusion(y_true, y_pred):
    class_to_idx = {label: i for i, label in enumerate(CLASS_ORDER)}
    cm = np.zeros((3, 3), dtype=np.int64)

    for true_label, pred_label in zip(y_true, y_pred):
        cm[
            class_to_idx[true_label],
            class_to_idx[pred_label]
        ] += 1

    return cm


def build_joint_prediction_counts(y_true, pred_a, pred_b):
    """
    For each true class, build a 3x3 table of:
      rows = prediction from model A
      cols = prediction from model B

    These tables remain private in memory and are NOT exported.
    """
    class_to_idx = {label: i for i, label in enumerate(CLASS_ORDER)}
    joint = {
        label: np.zeros((3, 3), dtype=np.int64)
        for label in CLASS_ORDER
    }

    for truth, a, b in zip(y_true, pred_a, pred_b):
        joint[truth][
            class_to_idx[a],
            class_to_idx[b]
        ] += 1

    return joint


def bootstrap_pair(
    y_true,
    pred_a,
    pred_b,
    rng,
    n_bootstrap
):
    """
    Exact stratified paired bootstrap in aggregated form.

    Within each true class, resampling rows with replacement is
    equivalent to drawing a multinomial sample over the joint
    prediction-pair categories for that class.

    This preserves the pairing between model A and model B while
    avoiding repeated respondent-level index arrays.
    """
    joint = build_joint_prediction_counts(
        y_true,
        pred_a,
        pred_b
    )

    cm_a = np.zeros(
        (n_bootstrap, 3, 3),
        dtype=np.int32
    )

    cm_b = np.zeros(
        (n_bootstrap, 3, 3),
        dtype=np.int32
    )

    true_to_idx = {
        label: i for i, label in enumerate(CLASS_ORDER)
    }

    for true_label in CLASS_ORDER:
        table = joint[true_label]
        n = int(table.sum())

        if n <= 0:
            raise RuntimeError("EMPTY_TRUE_CLASS")

        probs = table.reshape(-1).astype(np.float64)
        probs /= probs.sum()

        draws = rng.multinomial(
            n=n,
            pvals=probs,
            size=n_bootstrap
        ).reshape(n_bootstrap, 3, 3)

        true_idx = true_to_idx[true_label]

        # Sum over model-B prediction dimension to get A predictions.
        cm_a[:, true_idx, :] = draws.sum(axis=2)

        # Sum over model-A prediction dimension to get B predictions.
        cm_b[:, true_idx, :] = draws.sum(axis=1)

    f1_a = macro_f1_from_confusion_matrix(cm_a)
    f1_b = macro_f1_from_confusion_matrix(cm_b)

    return f1_a - f1_b


def run_bootstrap():
    stage = "START"

    try:
        # -------------------------------------------------------------
        # 1. HARD GUARDS
        # -------------------------------------------------------------
        stage = "ASSERT_OFFICIAL_TEST_STATE"

        if not globals().get(
            "hms_comparable_final_test_evaluated_private",
            False
        ):
            raise RuntimeError("OFFICIAL_FINAL_TEST_NOT_EVALUATED")

        required = [
            "X_test_private",
            "y_test_private",
            "hms_comparable_final_test_predictions_private",
        ]

        if not all(
            name in globals() and globals()[name] is not None
            for name in required
        ):
            raise RuntimeError("REQUIRED_PRIVATE_TEST_OBJECT_MISSING")

        if len(y_test_private) != EXPECTED_TEST_N:
            raise RuntimeError("TEST_LENGTH_MISMATCH")

        if not X_test_private.index.equals(y_test_private.index):
            raise RuntimeError("TEST_INDEX_ALIGNMENT_MISMATCH")

        test_fingerprint = safe_index_fingerprint(
            X_test_private.index
        )

        if test_fingerprint != EXPECTED_TEST_INDEX_SHA256:
            raise RuntimeError("TEST_SPLIT_FINGERPRINT_MISMATCH")

        predictions = (
            hms_comparable_final_test_predictions_private
        )

        needed_models = sorted(
            set(
                model
                for pair in COMPARISONS
                for model in pair
            )
        )

        for model in needed_models:
            if model not in predictions:
                raise RuntimeError(
                    "REQUIRED_MODEL_PREDICTION_MISSING"
                )

            if len(predictions[model]) != EXPECTED_TEST_N:
                raise RuntimeError(
                    "PREDICTION_LENGTH_MISMATCH"
                )

        y = np.asarray(
            y_test_private,
            dtype=object
        )

        if set(y.tolist()) != set(CLASS_ORDER):
            raise RuntimeError("TEST_CLASS_SET_MISMATCH")

        pred_arrays = {
            model: np.asarray(
                predictions[model],
                dtype=object
            )
            for model in needed_models
        }

        for model, pred in pred_arrays.items():
            if not set(pred.tolist()).issubset(
                set(CLASS_ORDER)
            ):
                raise RuntimeError(
                    "PREDICTED_CLASS_OUTSIDE_LOCKED_LABEL_SET"
                )

        # -------------------------------------------------------------
        # 2. OBSERVED SCORES
        # -------------------------------------------------------------
        stage = "COMPUTE_OBSERVED_SCORES"

        observed_scores = {}

        for model in needed_models:
            cm = observed_confusion(
                y,
                pred_arrays[model]
            )
            observed_scores[model] = float(
                macro_f1_from_confusion_matrix(cm)
            )

        # -------------------------------------------------------------
        # 3. BOOTSTRAP
        # -------------------------------------------------------------
        stage = "RUN_PAIRED_STRATIFIED_BOOTSTRAP"

        print("=" * 72)
        print("HMS COMPARABLE — PAIRED STRATIFIED BOOTSTRAP")
        print("=" * 72)
        print()
        print(f"Test N: {EXPECTED_TEST_N:,}")
        print(f"Bootstrap draws: {N_BOOTSTRAP:,}")
        print("Seed: 42")
        print("Metric: Macro F1 difference")
        print("Method: paired + stratified by true class")
        print("Model refitting: NO")
        print("Second test inference: NO")
        print("Respondent-level export: NO")
        print()

        rows = []

        for idx, (model_a, model_b) in enumerate(
            COMPARISONS,
            start=1
        ):
            # Independent deterministic stream per comparison.
            rng = np.random.default_rng(
                RANDOM_SEED + idx - 1
            )

            deltas = bootstrap_pair(
                y_true=y,
                pred_a=pred_arrays[model_a],
                pred_b=pred_arrays[model_b],
                rng=rng,
                n_bootstrap=N_BOOTSTRAP
            )

            observed_delta = (
                observed_scores[model_a]
                - observed_scores[model_b]
            )

            ci_low, ci_high = np.percentile(
                deltas,
                [100 * ALPHA / 2,
                 100 * (1 - ALPHA / 2)]
            )

            prop_gt = float(np.mean(deltas > 0))
            prop_lt = float(np.mean(deltas < 0))
            prop_eq = float(np.mean(deltas == 0))

            rows.append({
                "comparison": f"{model_a} - {model_b}",
                "model_a": model_a,
                "model_b": model_b,
                "model_a_test_macro_f1": (
                    observed_scores[model_a]
                ),
                "model_b_test_macro_f1": (
                    observed_scores[model_b]
                ),
                "observed_macro_f1_difference_a_minus_b": (
                    observed_delta
                ),
                "bootstrap_mean_difference": float(
                    np.mean(deltas)
                ),
                "bootstrap_median_difference": float(
                    np.median(deltas)
                ),
                "ci_95_lower": float(ci_low),
                "ci_95_upper": float(ci_high),
                "ci_excludes_zero": bool(
                    ci_low > 0 or ci_high < 0
                ),
                "bootstrap_win_percentage_a_gt_b": (
                    100.0 * prop_gt
                ),
                "bootstrap_tie_percentage": (
                    100.0 * prop_eq
                ),
                "bootstrap_loss_percentage_a_lt_b": (
                    100.0 * prop_lt
                ),
                "bootstrap_draws": N_BOOTSTRAP,
                "comparison_seed": (
                    RANDOM_SEED + idx - 1
                ),
            })

            print(
                f"{idx}/{len(COMPARISONS)} complete: "
                f"{model_a} vs {model_b}"
            )

        results_df = pd.DataFrame(rows)

        # -------------------------------------------------------------
        # 4. SAFE AGGREGATE OUTPUT ONLY
        # -------------------------------------------------------------
        stage = "SAVE_SAFE_OUTPUTS"

        os.makedirs(
            SAFE_OUTPUT_DIR,
            exist_ok=True
        )

        csv_path = os.path.join(
            SAFE_OUTPUT_DIR,
            CSV_FILE
        )

        json_path = os.path.join(
            SAFE_OUTPUT_DIR,
            JSON_FILE
        )

        results_df.to_csv(
            csv_path,
            index=False
        )

        metadata = {
            "experimental_setting": "HMS Comparable",
            "stage": "paired_stratified_bootstrap",
            "created_timestamp_utc": (
                datetime.now(timezone.utc).isoformat()
            ),
            "created_timestamp_asia_kuala_lumpur": (
                datetime.now(
                    ZoneInfo("Asia/Kuala_Lumpur")
                ).isoformat()
            ),
            "test_n": EXPECTED_TEST_N,
            "test_index_sha256": test_fingerprint,
            "bootstrap_draws": N_BOOTSTRAP,
            "base_seed": RANDOM_SEED,
            "confidence_interval": (
                "95% percentile bootstrap confidence interval"
            ),
            "resampling_method": (
                "paired stratified bootstrap by true class, "
                "implemented exactly via multinomial resampling "
                "of private joint prediction-count tables"
            ),
            "metric": "Macro F1",
            "comparisons": [
                {
                    "model_a": a,
                    "model_b": b,
                    "comparison_seed": RANDOM_SEED + i
                }
                for i, (a, b) in enumerate(COMPARISONS)
            ],
            "model_refitting": False,
            "second_test_inference": False,
            "test_predictions_source": (
                "existing private in-memory predictions from the "
                "single official independent-test evaluation"
            ),
            "privacy": {
                "respondent_rows_exported": False,
                "respondent_ids_exported": False,
                "individual_predictions_exported": False,
                "bootstrap_indices_exported": False,
                "bootstrap_replicate_differences_exported": False,
                "joint_prediction_tables_exported": False,
            },
        }

        with open(
            json_path,
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(
                metadata,
                f,
                indent=2,
                ensure_ascii=False
            )

        # -------------------------------------------------------------
        # 5. SAFE AGGREGATE CONSOLE OUTPUT
        # -------------------------------------------------------------
        print()
        print("=" * 72)
        print(
            "HMS COMPARABLE PAIRED STRATIFIED BOOTSTRAP: COMPLETE"
        )
        print("=" * 72)
        print()
        print("PRIVACY STATUS: PASS")
        print("Model refitting: NO")
        print("Second test inference: NO")
        print("Respondent-level export: NO")
        print()
        print("BOOTSTRAP RESULTS:")

        for _, row in results_df.iterrows():
            print()
            print(row["comparison"])
            print(
                "Observed Δ Macro F1:",
                f"{row['observed_macro_f1_difference_a_minus_b']:.6f}"
            )
            print(
                "95% CI:",
                f"[{row['ci_95_lower']:.6f}, "
                f"{row['ci_95_upper']:.6f}]"
            )
            print(
                "CI excludes zero:",
                bool(row["ci_excludes_zero"])
            )
            print(
                "A > B:",
                f"{row['bootstrap_win_percentage_a_gt_b']:.2f}%"
            )
            print(
                "Tie:",
                f"{row['bootstrap_tie_percentage']:.2f}%"
            )
            print(
                "A < B:",
                f"{row['bootstrap_loss_percentage_a_lt_b']:.2f}%"
            )

        print()
        print("SAFE FILES TO SHARE:")
        print(CSV_FILE)
        print(JSON_FILE)
        print()
        print(
            "No models or thresholds may be changed in response "
            "to these bootstrap results."
        )

        globals()[
            "hms_comparable_bootstrap_safe_results_private"
        ] = results_df.copy()

        return results_df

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
        print("Model refitting: NO")
        print("Second test inference: NO")
        print("Raw HMS values displayed: NO")
        return None


hms_comparable_bootstrap_safe_results_private = run_bootstrap()
