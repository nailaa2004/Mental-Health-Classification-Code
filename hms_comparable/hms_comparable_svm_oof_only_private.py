# =====================================================================
# HMS COMPARABLE — OFFICIAL KERNEL-SVM OOF ONLY
# PRIVATE IN-MEMORY OOF PROBABILITIES
# NO RETUNING — NO TEST EVALUATION — NO RESPONDENT-LEVEL EXPORT
# =====================================================================

import os
import sys
import json
import hashlib
import warnings
import numpy as np

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict

warnings.filterwarnings("ignore")
sys.tracebacklimit = 0

RANDOM_SEED = 42
EXPECTED_DEV_N = 48878
EXPECTED_TEST_N = 20948
EXPECTED_FEATURES = 37
N_FOLDS = 5

CLASS_ORDER = np.array(["Low", "Medium", "High"], dtype=object)

SAFE_OUTPUT_DIR = "/content/HMS_COMPARABLE_SVM_OOF_SAFE_OUTPUTS"
SAFE_FILE = "hms_comparable_svm_oof_checkpoint.json"

def safe_index_fingerprint(index):
    h = hashlib.sha256()
    for value in index:
        h.update(str(value).encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()

def reorder_probability_columns(probabilities, source_classes, target_classes):
    source = list(source_classes)
    target = list(target_classes)
    if set(source) != set(target):
        raise RuntimeError("CLASS_SET_MISMATCH")
    positions = [source.index(c) for c in target]
    return probabilities[:, positions]

def run_svm_oof_only():
    stage = "START"

    try:
        stage = "ASSERT_OFFICIAL_INPUTS"

        required = [
            "X_dev_private",
            "y_dev_private",
            "X_test_private",
            "y_test_private",
            "hms_comparable_official_frozen_models_private"
        ]

        if not all(
            name in globals() and globals()[name] is not None
            for name in required
        ):
            raise RuntimeError("REQUIRED_MEMORY_OBJECT_MISSING")

        assert X_dev_private.shape == (EXPECTED_DEV_N, EXPECTED_FEATURES)
        assert len(y_dev_private) == EXPECTED_DEV_N
        assert X_test_private.shape == (EXPECTED_TEST_N, EXPECTED_FEATURES)
        assert len(y_test_private) == EXPECTED_TEST_N
        assert X_dev_private.index.equals(y_dev_private.index)
        assert X_test_private.index.equals(y_test_private.index)

        dev_counts = y_dev_private.value_counts().to_dict()
        assert int(dev_counts.get("Low", 0)) == 12318
        assert int(dev_counts.get("Medium", 0)) == 25637
        assert int(dev_counts.get("High", 0)) == 10923

        frozen = hms_comparable_official_frozen_models_private
        if "SVM" not in frozen:
            raise RuntimeError("OFFICIAL_SVM_MISSING")

        svm_full = frozen["SVM"]

        svm_final = svm_full.named_steps["model"]
        if svm_final.__class__.__name__ != "SVC":
            raise RuntimeError("OFFICIAL_SVM_IS_NOT_KERNEL_SVC")
        if getattr(svm_final, "kernel", None) != "rbf":
            raise RuntimeError("OFFICIAL_SVM_KERNEL_MISMATCH")
        if float(getattr(svm_final, "C", -1)) != 1.0:
            raise RuntimeError("OFFICIAL_SVM_C_MISMATCH")
        if getattr(svm_final, "gamma", None) != "scale":
            raise RuntimeError("OFFICIAL_SVM_GAMMA_MISMATCH")
        if not bool(getattr(svm_final, "probability", False)):
            raise RuntimeError("OFFICIAL_SVM_PROBABILITY_NOT_ENABLED")

        stage = "FINGERPRINT_CURRENT_DEVELOPMENT_SPLIT"
        dev_index_sha256 = safe_index_fingerprint(X_dev_private.index)

        cv = StratifiedKFold(
            n_splits=N_FOLDS,
            shuffle=True,
            random_state=RANDOM_SEED
        )

        stage = "SVM_OOF"

        print("=" * 72)
        print("HMS COMPARABLE — OFFICIAL KERNEL-SVM OOF ONLY")
        print("=" * 72)
        print()
        print("Development N: 48,878")
        print("Folds: 5")
        print("Model: RBF SVC, C=1.0, gamma='scale', probability=True")
        print("Hyperparameters retuned: NO")
        print("Independent test evaluated: NO")
        print()
        print("Generating 5-fold OOF probabilities for SVM...")
        print("Progress messages will appear as folds finish.")
        print()

        p_svm = cross_val_predict(
            clone(svm_full),
            X_dev_private,
            y_dev_private,
            cv=cv,
            method="predict_proba",
            n_jobs=1,
            verbose=10
        )

        p_svm = reorder_probability_columns(
            p_svm,
            svm_full.classes_,
            CLASS_ORDER
        )

        stage = "VALIDATE_SVM_OOF"

        if p_svm.shape != (EXPECTED_DEV_N, 3):
            raise RuntimeError("SVM_OOF_SHAPE_MISMATCH")
        if not np.isfinite(p_svm).all():
            raise RuntimeError("SVM_OOF_NONFINITE")
        if not np.allclose(
            p_svm.sum(axis=1),
            1.0,
            atol=1e-5
        ):
            raise RuntimeError("SVM_OOF_ROW_SUM_MISMATCH")

        # PRIVATE ONLY. Never written to disk.
        globals()["hms_comparable_svm_oof_private"] = p_svm
        globals()["hms_comparable_svm_oof_context_private"] = {
            "development_index_sha256": dev_index_sha256,
            "development_n": EXPECTED_DEV_N,
            "class_order": tuple(CLASS_ORDER.tolist()),
            "cv_folds": N_FOLDS,
            "random_seed": RANDOM_SEED
        }

        stage = "SAVE_SAFE_CHECKPOINT"

        safe = {
            "experimental_setting": "HMS Comparable",
            "stage": "official_kernel_svm_oof_only",
            "development_n": EXPECTED_DEV_N,
            "test_n": EXPECTED_TEST_N,
            "predictor_count": EXPECTED_FEATURES,
            "random_seed": RANDOM_SEED,
            "cv_folds": N_FOLDS,
            "model": {
                "implementation": "sklearn SVC (libsvm)",
                "kernel": "rbf",
                "C": 1.0,
                "gamma": "scale",
                "class_weight": "balanced",
                "probability": True
            },
            "development_index_sha256": dev_index_sha256,
            "oof_shape": [EXPECTED_DEV_N, 3],
            "oof_validation": {
                "shape_pass": True,
                "finite_pass": True,
                "probability_row_sum_pass": True
            },
            "hyperparameters_retuned": False,
            "test_evaluated": False,
            "privacy": {
                "oof_probabilities_exported": False,
                "respondent_rows_exported": False,
                "respondent_ids_exported": False,
                "test_predictions_generated": False,
                "test_probabilities_generated": False
            }
        }

        os.makedirs(SAFE_OUTPUT_DIR, exist_ok=True)
        with open(
            os.path.join(SAFE_OUTPUT_DIR, SAFE_FILE),
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(safe, f, indent=2, ensure_ascii=False)

        print()
        print("=" * 72)
        print("HMS COMPARABLE KERNEL-SVM OOF: COMPLETE")
        print("=" * 72)
        print()
        print("PRIVACY STATUS: PASS")
        print("SVM OOF probabilities available in memory: YES")
        print("SVM OOF probabilities exported: NO")
        print("Hyperparameters retuned: NO")
        print("Independent test evaluated: NO")
        print()
        print("PRIVATE IN-MEMORY OBJECT:")
        print("hms_comparable_svm_oof_private")
        print()
        print("SAFE FILE TO SHARE:")
        print(SAFE_FILE)
        print()
        print(
            "NEXT: run the modified final pre-test freeze script. "
            "It will reuse this SVM OOF block."
        )

        return p_svm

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

hms_comparable_svm_oof_private = run_svm_oof_only()
