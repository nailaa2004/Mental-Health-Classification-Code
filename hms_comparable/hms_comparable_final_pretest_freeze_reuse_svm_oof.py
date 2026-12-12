# =====================================================================
# HMS COMPARABLE — FINAL PRE-TEST EIGHT-MODEL FREEZE
# REUSES PRE-COMPUTED SVM OOF IF AVAILABLE
# NO RETUNING — NO TEST EVALUATION
# =====================================================================

import os
import sys
import json
import hashlib
import warnings
import numpy as np
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
sys.tracebacklimit = 0

RANDOM_SEED = 42
EXPECTED_DEV_N = 48878
EXPECTED_TEST_N = 20948
EXPECTED_FEATURES = 37
N_FOLDS = 5

CLASS_ORDER = np.array(["Low", "Medium", "High"], dtype=object)

SAFE_OUTPUT_DIR = "/content/HMS_COMPARABLE_ENSEMBLE_SAFE_OUTPUTS"
FREEZE_FILE = "hms_comparable_final_pretest_freeze.json"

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

def validate_oof_block(p):
    if p.shape != (EXPECTED_DEV_N, 3):
        raise RuntimeError("OOF_PROBABILITY_SHAPE_MISMATCH")
    if not np.isfinite(p).all():
        raise RuntimeError("OOF_PROBABILITY_NONFINITE")
    if not np.allclose(p.sum(axis=1), 1.0, atol=1e-5):
        raise RuntimeError("OOF_PROBABILITY_ROW_SUM_MISMATCH")

class FrozenSoftVotingPrivate:
    def __init__(self, fitted_models, class_order):
        self.fitted_models = fitted_models
        self.class_order = np.array(class_order, dtype=object)
        self.classes_ = self.class_order

    def predict_proba(self, X):
        blocks = []
        for model in self.fitted_models:
            p = model.predict_proba(X)
            p = reorder_probability_columns(
                p, model.classes_, self.class_order
            )
            blocks.append(p)
        return np.mean(np.stack(blocks, axis=0), axis=0)

    def predict(self, X):
        p = self.predict_proba(X)
        return self.class_order[np.argmax(p, axis=1)]

class FrozenStackingPrivate:
    def __init__(self, fitted_models, meta_model, class_order):
        self.fitted_models = fitted_models
        self.meta_model = meta_model
        self.class_order = np.array(class_order, dtype=object)
        self.classes_ = self.class_order

    def _meta_features(self, X):
        blocks = []
        for model in self.fitted_models:
            p = model.predict_proba(X)
            p = reorder_probability_columns(
                p, model.classes_, self.class_order
            )
            blocks.append(p)
        return np.hstack(blocks)

    def predict_proba(self, X):
        z = self._meta_features(X)
        p = self.meta_model.predict_proba(z)
        return reorder_probability_columns(
            p, self.meta_model.classes_, self.class_order
        )

    def predict(self, X):
        p = self.predict_proba(X)
        return self.class_order[np.argmax(p, axis=1)]

def run_final_pretest_freeze():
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

        frozen = hms_comparable_official_frozen_models_private
        for required_model in [
            "Decision Tree",
            "SVM",
            "Gaussian Naive Bayes",
            "Random Forest",
            "KNN",
            "Logistic Regression"
        ]:
            if required_model not in frozen:
                raise RuntimeError("OFFICIAL_MODEL_MISSING")

        lr_full = frozen["Logistic Regression"]
        rf_full = frozen["Random Forest"]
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

        stage = "FINGERPRINT_CURRENT_SPLIT"

        dev_index_sha256 = safe_index_fingerprint(X_dev_private.index)
        test_index_sha256 = safe_index_fingerprint(X_test_private.index)

        cv = StratifiedKFold(
            n_splits=N_FOLDS,
            shuffle=True,
            random_state=RANDOM_SEED
        )

        # -------------------------------------------------------------
        # LR + RF OOF are recomputed here. SVM OOF is reused if present.
        # -------------------------------------------------------------
        oof_blocks = {}

        for name, full_model in [
            ("Logistic Regression", lr_full),
            ("Random Forest", rf_full)
        ]:
            stage = "OOF_" + name.upper().replace(" ", "_")
            print(f"Generating 5-fold OOF probabilities for {name}...")

            p = cross_val_predict(
                clone(full_model),
                X_dev_private,
                y_dev_private,
                cv=cv,
                method="predict_proba",
                n_jobs=1,
                verbose=5
            )

            p = reorder_probability_columns(
                p,
                full_model.classes_,
                CLASS_ORDER
            )

            validate_oof_block(p)
            oof_blocks[name] = p
            print(f"{name}: OOF COMPLETE")

        stage = "LOAD_OR_COMPUTE_SVM_OOF"

        can_reuse_svm_oof = (
            "hms_comparable_svm_oof_private" in globals()
            and globals()["hms_comparable_svm_oof_private"] is not None
            and "hms_comparable_svm_oof_context_private" in globals()
            and globals()["hms_comparable_svm_oof_context_private"] is not None
        )

        svm_oof_source = "computed_in_final_freeze"

        if can_reuse_svm_oof:
            context = hms_comparable_svm_oof_context_private

            if context.get("development_index_sha256") != dev_index_sha256:
                raise RuntimeError("PRECOMPUTED_SVM_OOF_SPLIT_MISMATCH")
            if int(context.get("development_n", -1)) != EXPECTED_DEV_N:
                raise RuntimeError("PRECOMPUTED_SVM_OOF_N_MISMATCH")
            if tuple(context.get("class_order", ())) != tuple(CLASS_ORDER.tolist()):
                raise RuntimeError("PRECOMPUTED_SVM_OOF_CLASS_ORDER_MISMATCH")
            if int(context.get("cv_folds", -1)) != N_FOLDS:
                raise RuntimeError("PRECOMPUTED_SVM_OOF_CV_MISMATCH")
            if int(context.get("random_seed", -1)) != RANDOM_SEED:
                raise RuntimeError("PRECOMPUTED_SVM_OOF_SEED_MISMATCH")

            p_svm = hms_comparable_svm_oof_private
            validate_oof_block(p_svm)
            oof_blocks["SVM"] = p_svm
            svm_oof_source = "reused_precomputed_private_memory"
            print("SVM OOF: REUSED FROM PRIVATE MEMORY")

        else:
            print(
                "No compatible precomputed SVM OOF block found. "
                "Computing it now..."
            )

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

            validate_oof_block(p_svm)

            globals()["hms_comparable_svm_oof_private"] = p_svm
            globals()["hms_comparable_svm_oof_context_private"] = {
                "development_index_sha256": dev_index_sha256,
                "development_n": EXPECTED_DEV_N,
                "class_order": tuple(CLASS_ORDER.tolist()),
                "cv_folds": N_FOLDS,
                "random_seed": RANDOM_SEED
            }

            oof_blocks["SVM"] = p_svm
            print("SVM: OOF COMPLETE")

        # -------------------------------------------------------------
        # Soft Voting
        # -------------------------------------------------------------
        stage = "SOFT_VOTING_OOF_SCORE"

        soft_oof_proba = np.mean(
            np.stack([
                oof_blocks["Logistic Regression"],
                oof_blocks["Random Forest"],
                oof_blocks["SVM"]
            ], axis=0),
            axis=0
        )

        soft_oof_pred = CLASS_ORDER[
            np.argmax(soft_oof_proba, axis=1)
        ]

        soft_voting_oof_macro_f1 = float(
            f1_score(
                y_dev_private,
                soft_oof_pred,
                average="macro"
            )
        )

        print(
            "Soft Voting 5-fold OOF Macro F1:",
            f"{soft_voting_oof_macro_f1:.6f}"
        )

        soft_voting_frozen = FrozenSoftVotingPrivate(
            fitted_models=[lr_full, rf_full, svm_full],
            class_order=CLASS_ORDER
        )

        # -------------------------------------------------------------
        # Stacking
        # -------------------------------------------------------------
        stage = "STACKING_META_FIT"

        stacking_meta_X_private = np.hstack([
            oof_blocks["Logistic Regression"],
            oof_blocks["Random Forest"],
            oof_blocks["SVM"]
        ])

        if stacking_meta_X_private.shape != (EXPECTED_DEV_N, 9):
            raise RuntimeError("STACKING_META_FEATURE_SHAPE_MISMATCH")

        meta_lr = LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=5000,
            random_state=RANDOM_SEED
        )
        meta_lr.fit(stacking_meta_X_private, y_dev_private)

        stacking_frozen = FrozenStackingPrivate(
            fitted_models=[lr_full, rf_full, svm_full],
            meta_model=meta_lr,
            class_order=CLASS_ORDER
        )

        print("Stacking meta learner: FIT COMPLETE")

        stage = "FREEZE_ENSEMBLES"

        official_ensembles = {
            "Soft Voting": soft_voting_frozen,
            "Stacking": stacking_frozen
        }

        globals()[
            "hms_comparable_official_ensemble_models_private"
        ] = official_ensembles
        globals()[
            "hms_comparable_soft_voting_frozen_private"
        ] = soft_voting_frozen
        globals()[
            "hms_comparable_stacking_frozen_private"
        ] = stacking_frozen

        stage = "SAVE_SAFE_FREEZE"

        freeze_timestamp_utc = datetime.now(timezone.utc).isoformat()
        freeze_timestamp_malaysia = datetime.now(
            ZoneInfo("Asia/Kuala_Lumpur")
        ).isoformat()

        safe_freeze = {
            "freeze_timestamp_utc": freeze_timestamp_utc,
            "freeze_timestamp_asia_kuala_lumpur": freeze_timestamp_malaysia,
            "experimental_setting": "HMS Comparable",
            "ensemble_stage": "final_pretest_eight_model_freeze",
            "approaches_frozen": 8,
            "hyperparameters_retuned": False,
            "development_protocol": {
                "development_n": EXPECTED_DEV_N,
                "test_n": EXPECTED_TEST_N,
                "predictor_count": EXPECTED_FEATURES,
                "random_seed": RANDOM_SEED,
                "cv_folds": N_FOLDS,
                "test_evaluated": False
            },
            "split_fingerprints_from_this_recovery_forward": {
                "development_index_sha256": dev_index_sha256,
                "test_index_sha256": test_index_sha256,
                "note": (
                    "One-way membership/order fingerprints only. "
                    "No row indices exported. These cannot retrospectively "
                    "verify the pre-reset split because no pre-reset "
                    "fingerprint was saved."
                )
            },
            "individual_models": {
                "Decision Tree": {
                    "development_cv_macro_f1": 0.411628511963,
                    "selection_method": "5-fold GridSearchCV",
                    "params": {
                        "max_depth": 10,
                        "min_samples_leaf": 4,
                        "min_samples_split": 2,
                        "class_weight": "balanced"
                    }
                },
                "SVM": {
                    "development_cv_macro_f1": 0.415449,
                    "selection_method": "5-fold HalvingGridSearchCV",
                    "params": {
                        "implementation": "sklearn SVC (libsvm)",
                        "kernel": "rbf",
                        "C": 1.0,
                        "gamma": "scale",
                        "class_weight": "balanced",
                        "probability_refit": True
                    }
                },
                "Gaussian Naive Bayes": {
                    "development_cv_macro_f1": 0.301961698447,
                    "selection_method": "5-fold GridSearchCV",
                    "params": {
                        "var_smoothing": 1e-11,
                        "imbalance_handling": "RandomOverSampler in training pipeline"
                    }
                },
                "Random Forest": {
                    "development_cv_macro_f1": 0.423742862957,
                    "selection_method": "5-fold GridSearchCV",
                    "params": {
                        "n_estimators": 500,
                        "max_depth": 20,
                        "min_samples_split": 5,
                        "class_weight": "balanced"
                    }
                },
                "KNN": {
                    "development_cv_macro_f1": 0.395557727389,
                    "selection_method": "5-fold GridSearchCV",
                    "params": {
                        "n_neighbors": 11,
                        "weights": "uniform",
                        "metric": "euclidean",
                        "algorithm": "kd_tree",
                        "imbalance_handling": "RandomOverSampler in training pipeline"
                    }
                },
                "Logistic Regression": {
                    "development_cv_macro_f1": 0.398744869589,
                    "selection_method": "5-fold GridSearchCV",
                    "params": {
                        "C": 1.0,
                        "class_weight": "balanced"
                    }
                }
            },
            "soft_voting": {
                "weights": "equal",
                "base_models": [
                    "Logistic Regression",
                    "Random Forest",
                    "SVM"
                ],
                "development_estimate_method": (
                    "5-fold cross-fitted OOF probabilities"
                ),
                "development_oof_macro_f1": soft_voting_oof_macro_f1
            },
            "stacking": {
                "base_models": [
                    "Logistic Regression",
                    "Random Forest",
                    "SVM"
                ],
                "base_stack_method": "predict_proba",
                "meta_learner": (
                    "LogisticRegression(C=1.0, "
                    "class_weight='balanced')"
                ),
                "meta_training_features": (
                    "5-fold OOF base probabilities"
                ),
                "passthrough": False,
                "development_macro_f1_reported": False,
                "development_score_reason": (
                    "A score obtained by fitting the meta learner on all "
                    "OOF features and scoring those same rows would be "
                    "optimistic at the meta level. A strict outer-CV "
                    "stacking estimate would require nested cross-fitting. "
                    "The frozen stack will instead receive its unbiased "
                    "evaluation on the locked independent test."
                )
            },
            "svm_oof_execution": {
                "source": svm_oof_source,
                "n_jobs": 1,
                "oof_probabilities_exported": False
            },
            "rejected_fallback": {
                "LinearSVC_used": False,
                "old_LinearSVC_ensemble_results_official": False
            },
            "privacy": {
                "respondent_rows_exported": False,
                "respondent_ids_exported": False,
                "oof_probabilities_exported": False,
                "test_predictions_generated": False,
                "test_probabilities_generated": False,
                "test_metrics_calculated": False,
                "fitted_model_objects_exported": False
            }
        }

        os.makedirs(SAFE_OUTPUT_DIR, exist_ok=True)
        out_path = os.path.join(SAFE_OUTPUT_DIR, FREEZE_FILE)

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(
                safe_freeze,
                f,
                indent=2,
                ensure_ascii=False
            )

        print()
        print("=" * 72)
        print(
            "HMS COMPARABLE FINAL PRE-TEST "
            "EIGHT-MODEL FREEZE: COMPLETE"
        )
        print("=" * 72)
        print()
        print("PRIVACY STATUS: PASS")
        print("Soft Voting frozen: YES")
        print("Stacking frozen: YES")
        print("SVM OOF source:", svm_oof_source)
        print("LinearSVC used: NO")
        print("Hyperparameters retuned: NO")
        print("Independent test evaluated: NO")
        print("Test predictions generated: NO")
        print()
        print(
            "Soft Voting development OOF Macro F1:",
            f"{soft_voting_oof_macro_f1:.6f}"
        )
        print(
            "Stacking development Macro F1:",
            "NOT REPORTED"
        )
        print()
        print("Final pre-test freeze timestamp:", freeze_timestamp_malaysia)
        print("Split fingerprints recorded: YES")
        print("Approaches frozen: 8")
        print()
        print("SAFE FILE TO SHARE:")
        print(FREEZE_FILE)
        print()
        print(
            "Do not evaluate the independent test until this freeze "
            "has been reviewed."
        )

        return official_ensembles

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

hms_comparable_official_ensemble_models_private = (
    run_final_pretest_freeze()
)
