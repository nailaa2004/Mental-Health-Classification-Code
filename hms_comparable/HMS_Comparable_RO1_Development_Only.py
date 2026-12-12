
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Original recovered Comparable split, from official pretest freeze.
EXPECTED_DEV_FINGERPRINT = (
    "ca3284aec3ab6e2094cbaf1e9c781d5151b460119617cba4d8f7859cee277cb5"
)
EXPECTED_N = 48878
EXPECTED_FEATURES = 37
EXPECTED_COUNTS = {"Low": 12318, "Medium": 25637, "High": 10923}
EXPECTED_TEST_N = 20948  # Only metadata. The script never reads test objects.

# Official archive uses these as one binary indicator block; only year is onehot.
GENDER_FEATURES = [
    "gender_male", "gender_female", "gender_queer", "gender_nonbin",
    "gender_trans", "gender_prefnoresp", "gender_selfID",
]
STANDARD_FIELD_FEATURES = [
    "field_hum", "field_nat", "field_soc", "field_arc", "field_art",
    "field_bus", "field_den", "field_ed", "field_eng", "field_law",
    "field_med", "field_mus", "field_nur", "field_pharm", "field_prep",
    "field_ph", "field_pp", "field_sw", "field_und", "field_other",
]
GRADE_FEATURES = ["gr_A", "gr_B", "gr_C", "gr_D", "gr_F", "gr_none", "gr_dk"]
OFFICIAL_PREDICTORS = (
    ["age"] + GENDER_FEATURES + STANDARD_FIELD_FEATURES
    + ["yr_sch"] + GRADE_FEATURES + ["ther_lifetime"]
)


def dev_index_fingerprint(index):
    """Exact null-byte-separated hash from the official HMS Comparable scripts."""
    h = hashlib.sha256()
    for val in index:
        h.update(str(val).encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def make_preprocessor(retained):
    """Same transformer construction/order as official fast-five rebuild."""
    numeric_features = ["age"] if "age" in retained else []
    year_features = ["yr_sch"] if "yr_sch" in retained else []
    binary_candidates = (
        GENDER_FEATURES + STANDARD_FIELD_FEATURES
        + GRADE_FEATURES + ["ther_lifetime"]
    )
    binary_features = [c for c in binary_candidates if c in retained]

    num = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    year = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    binary = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])
    branches = []
    if numeric_features:
        branches.append(("numeric", num, numeric_features))
    if year_features:
        branches.append(("year", year, year_features))
    if binary_features:
        branches.append(("binary", binary, binary_features))
    return ColumnTransformer(transformers=branches, remainder="drop")


def original_predictor_mapping(fitted_preprocessor):
    """Map each *transformed* column to its original Comparable variable."""
    original_names = []
    mapping_details = []
    for name, transformer, columns in fitted_preprocessor.transformers_:
        if name == "remainder":
            continue
        columns = list(columns)
        if name in ("numeric", "binary"):
            original_names.extend(columns)
            mapping_details.append({"branch": name, "original_columns": columns})
        elif name == "year":
            encoder = transformer.named_steps["onehot"]
            if encoder.drop is not None or getattr(encoder, "_infrequent_enabled", False):
                raise RuntimeError("YEAR_ENCODER_MAPPING_CHANGED")
            if len(columns) != 1 or columns != ["yr_sch"]:
                raise RuntimeError("YEAR_COLUMN_MISMATCH")
            original_names.extend(["yr_sch"] * len(encoder.categories_[0]))
            mapping_details.append({
                "branch": "year", "original_columns": ["yr_sch"],
                "transformed_count": len(encoder.categories_[0]),
            })
        else:
            raise RuntimeError("UNEXPECTED_PREPROCESSOR_BRANCH")
    return original_names, mapping_details


def summed_original_importance(fitted_pipeline, predictors):
    fitted_pre = fitted_pipeline.named_steps["preprocessor"]
    estimator = fitted_pipeline.named_steps["model"]
    names, details = original_predictor_mapping(fitted_pre)
    imp = np.asarray(estimator.feature_importances_, dtype=float)
    if len(names) != len(imp):
        raise RuntimeError("TRANSFORMED_FEATURE_MAPPING_MISMATCH")
    if not np.isfinite(imp).all() or (imp < -1e-12).any():
        raise RuntimeError("INVALID_IMPORTANCE")
    scores = {p: 0.0 for p in predictors}
    for name, value in zip(names, imp):
        if name not in scores:
            raise RuntimeError("UNKNOWN_ORIGINAL_PREDICTOR")
        scores[name] += float(value)
    if set(scores) != set(predictors) or len(scores) != EXPECTED_FEATURES:
        raise RuntimeError("ORIGINAL_FEATURE_MAPPING_INCOMPLETE")
    if not np.isclose(sum(scores.values()), 1.0, atol=1e-8):
        raise RuntimeError("IMPORTANCE_TOTAL_NOT_ONE")
    return scores, details, len(imp)


def main():
    stage = "INITIALISATION"
    try:
        # Provenance references are bundled with this script. They are safe JSON,
        # not private data. Never derive configurations from observed test scores.
        stage = "READ_FROZEN_REFERENCE_FILES"
        script_dir = Path(__file__).resolve().parent
        freeze_path = script_dir / "hms_comparable_final_pretest_freeze.json"
        audit_path = script_dir / "hms_comparable_stage2a_audit.json"
        if not freeze_path.is_file() or not audit_path.is_file():
            raise RuntimeError("FROZEN_REFERENCE_FILES_MISSING")
        freeze_bytes = freeze_path.read_bytes()
        freeze = json.loads(freeze_bytes)
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        frozen_dev_hash = freeze[
            "split_fingerprints_from_this_recovery_forward"
        ]["development_index_sha256"]
        if frozen_dev_hash != EXPECTED_DEV_FINGERPRINT:
            raise RuntimeError("UNEXPECTED_FREEZE_FINGERPRINT")
        retained = audit["training_only_missingness_rule"]["retained_predictors"]
        if retained != OFFICIAL_PREDICTORS:
            raise RuntimeError("PREDICTOR_REGISTER_MISMATCH")
        if freeze["experimental_setting"] != "HMS Comparable":
            raise RuntimeError("UNEXPECTED_EXPERIMENT")
        params = freeze["individual_models"]
        dt_params = params["Decision Tree"]["params"]
        rf_params = params["Random Forest"]["params"]
        if dt_params != {
            "max_depth": 10, "min_samples_leaf": 4,
            "min_samples_split": 2, "class_weight": "balanced",
        }:
            raise RuntimeError("DT_PARAMS_DIFFER_FROM_FROZEN")
        if rf_params != {
            "n_estimators": 500, "max_depth": 20,
            "min_samples_split": 5, "class_weight": "balanced",
        }:
            raise RuntimeError("RF_PARAMS_DIFFER_FROM_FROZEN")

        stage = "VALIDATE_DEVELOPMENT_MEMORY"
        env = globals()
        if ("X_dev_private" not in env or "y_dev_private" not in env
                or env["X_dev_private"] is None or env["y_dev_private"] is None):
            raise RuntimeError("RUN_OFFICIAL_STAGE1_AND_STAGE2A_FIRST")
        X = env["X_dev_private"]
        y = env["y_dev_private"]
        if X.shape != (EXPECTED_N, EXPECTED_FEATURES) or len(y) != EXPECTED_N:
            raise RuntimeError("DEVELOPMENT_SHAPE_MISMATCH")
        if list(X.columns) != OFFICIAL_PREDICTORS:
            raise RuntimeError("DEVELOPMENT_FEATURE_ORDER_MISMATCH")
        if not X.index.equals(y.index) or not X.index.is_unique:
            raise RuntimeError("DEVELOPMENT_ALIGNMENT_MISMATCH")
        if dev_index_fingerprint(X.index) != EXPECTED_DEV_FINGERPRINT:
            raise RuntimeError("DEVELOPMENT_FINGERPRINT_MISMATCH")
        if y.value_counts().to_dict() != EXPECTED_COUNTS:
            raise RuntimeError("DEVELOPMENT_CLASS_DISTRIBUTION_MISMATCH")
        if bool(X.isna().mean().gt(0.40).any()):
            raise RuntimeError("DEVELOPMENT_MISSINGNESS_RULE_MISMATCH")
        print("PASS: official 48,878-member development split fingerprint and 37 predictors.")
        print("PASS: frozen DT/RF parameters and original preprocessing configuration.")
        print("No holdout/test objects accessed.\n")

        stage = "BUILD_INTERPRETATION_COPIES"
        dt = Pipeline([
            ("preprocessor", make_preprocessor(retained)),
            ("model", DecisionTreeClassifier(
                max_depth=dt_params["max_depth"],
                min_samples_leaf=dt_params["min_samples_leaf"],
                min_samples_split=dt_params["min_samples_split"],
                class_weight=dt_params["class_weight"],
                random_state=42,
            )),
        ])
        rf = Pipeline([
            ("preprocessor", make_preprocessor(retained)),
            ("model", RandomForestClassifier(
                n_estimators=rf_params["n_estimators"],
                max_depth=rf_params["max_depth"],
                min_samples_split=rf_params["min_samples_split"],
                class_weight=rf_params["class_weight"],
                random_state=42,
                n_jobs=2,
            )),
        ])

        stage = "FIT_NEW_DEVELOPMENT_ONLY_INTERPRETATION_COPIES"
        # THESE ARE NEW FITS. They are not the archived official fitted models.
        # They have the previously selected settings and only use development data.
        print("Fitting supplementary Decision Tree using development data only...")
        dt.fit(X, y)
        print("Fitting supplementary Random Forest using development data only...")
        rf.fit(X, y)

        stage = "AGGREGATE_IMPORTANCE"
        dt_scores, dt_mapping, dt_transformed = summed_original_importance(dt, retained)
        rf_scores, rf_mapping, rf_transformed = summed_original_importance(rf, retained)
        out = pd.DataFrame({
            "predictor": retained,
            "DT_impurity_importance": [dt_scores[p] for p in retained],
            "RF_impurity_importance": [rf_scores[p] for p in retained],
        })
        # Ranks with meaningful zero ties. 1 = highest.
        out["DT_rank"] = out["DT_impurity_importance"].rank(
            method="min", ascending=False
        ).astype(int)
        out["RF_rank"] = out["RF_impurity_importance"].rank(
            method="min", ascending=False
        ).astype(int)
        out = out.sort_values(["RF_rank", "predictor"], kind="stable")
        if len(out) != 37 or out["predictor"].nunique() != 37:
            raise RuntimeError("OUTPUT_PREDICTOR_CHECK_FAILED")

        stage = "SAVE_AGGREGATE_ONLY"
        from google.colab import drive
        if not Path("/content/drive/MyDrive").exists():
            drive.mount("/content/drive")
        output_dir = Path(
            "/content/drive/MyDrive/HMS_Comparable_RO1_Interpretation_Audit"
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        csv_path = output_dir / "HMS_Comparable_DT_RF_All37_Supplementary_Importance.csv"
        json_path = output_dir / "HMS_Comparable_DT_RF_Provenance.json"
        if csv_path.exists() or json_path.exists():
            raise RuntimeError("OUTPUT_ALREADY_EXISTS_NO_OVERWRITE")
        provenance = {
            "experiment": "HMS Comparable",
            "analysis": "SUPPLEMENTARY post-hoc tree impurity importance from NEW development-only refits",
            "not_original_model_checkpoints": True,
            "method": "impurity-based feature importance, aggregated by original predictor",
            "not_permutation_importance": True,
            "not_independent_validation": True,
            "not_causal": True,
            "official_holdout_results_unchanged": True,
            "hyperparameters_retuned": False,
            "development_only_models_fitted": ["Decision Tree", "Random Forest"],
            "test_data_accessed": False,
            "test_predictions_generated": False,
            "raw_HMS_data_loaded_by_this_script": False,
            "individual_rows_or_predictions_exported": False,
            "development_n": EXPECTED_N,
            "independent_test_n_metadata_only": EXPECTED_TEST_N,
            "original_predictor_count": len(retained),
            "transformed_DT_feature_count": dt_transformed,
            "transformed_RF_feature_count": rf_transformed,
            "development_index_sha256": EXPECTED_DEV_FINGERPRINT,
            "frozen_pretest_manifest_sha256": hashlib.sha256(freeze_bytes).hexdigest(),
            "frozen_DT_params": dt_params,
            "frozen_RF_params": rf_params,
            "seed": 42,
            "scikit_learn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "DT_preprocessing_branches": dt_mapping,
            "RF_preprocessing_branches": rf_mapping,
            "important_limitations": [
                "Impurity importance can favour continuous or high-cardinality predictors",
                "Correlated predictors may share or concentrate importance",
                "This refit is a new supplementary analysis, not original fitted model recovery",
                "Same source population as HMS Expanded; no independent external validation",
                "No clinical or causal interpretation",
            ],
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        out.to_csv(csv_path, index=False)
        json_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")

        print("PASS: 37 original-predictor mappings checked.")
        print("\nTOP 10 (Random Forest importance):")
        print(out[["predictor", "RF_impurity_importance", "DT_impurity_importance"]].head(10).to_string(index=False))
        print("\nAggregate outputs saved:")
        print(csv_path)
        print(json_path)
        print("\nNo raw HMS file read by this script; no test data or private predictions accessed.")
        print("Official frozen results are unchanged. These are NEW supplementary model fits.")
    except Exception as exc:
        # Avoid showing exceptions potentially containing respondent-level details.
        print("SAFE STOP:", stage)
        print("Error type:", type(exc).__name__)
        # The following names are deliberately non-sensitive error labels.
        if isinstance(exc, RuntimeError) and str(exc) in {
            "FROZEN_REFERENCE_FILES_MISSING", "UNEXPECTED_FREEZE_FINGERPRINT",
            "PREDICTOR_REGISTER_MISMATCH", "UNEXPECTED_EXPERIMENT",
            "DT_PARAMS_DIFFER_FROM_FROZEN", "RF_PARAMS_DIFFER_FROM_FROZEN",
            "RUN_OFFICIAL_STAGE1_AND_STAGE2A_FIRST", "DEVELOPMENT_SHAPE_MISMATCH",
            "DEVELOPMENT_FEATURE_ORDER_MISMATCH", "DEVELOPMENT_ALIGNMENT_MISMATCH",
            "DEVELOPMENT_FINGERPRINT_MISMATCH", "DEVELOPMENT_CLASS_DISTRIBUTION_MISMATCH",
            "DEVELOPMENT_MISSINGNESS_RULE_MISMATCH", "TRANSFORMED_FEATURE_MAPPING_MISMATCH",
            "INVALID_IMPORTANCE", "UNKNOWN_ORIGINAL_PREDICTOR",
            "ORIGINAL_FEATURE_MAPPING_INCOMPLETE", "IMPORTANCE_TOTAL_NOT_ONE",
            "OUTPUT_PREDICTOR_CHECK_FAILED", "OUTPUT_ALREADY_EXISTS_NO_OVERWRITE",
            "YEAR_ENCODER_MAPPING_CHANGED", "YEAR_COLUMN_MISMATCH",
            "UNEXPECTED_PREPROCESSOR_BRANCH",
        }:
            print("Safe reason:", str(exc))
        print("No respondent-level data printed by this script.")


if __name__ == "__main__":
    main()
