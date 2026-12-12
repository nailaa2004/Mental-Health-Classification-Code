
from __future__ import annotations

import hashlib
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

ROOT = Path('/content/HMS_Comparable_RO1_Kit')
SOURCE = ROOT / 'HMS_Comparable_RO1_Development_Only.py'
FREEZE = ROOT / 'hms_comparable_final_pretest_freeze.json'
AUDIT = ROOT / 'hms_comparable_stage2a_audit.json'
OUTDIR = Path('/content/drive/MyDrive/HMS_Comparable_RO1_Permutation_Audit')
SPLIT_SEED = 42
N_REPEATS = 5
INTERNAL_VALIDATION_FRACTION = 0.20
EXPECTED_N = 48878
EXPECTED_P = 37
EXPECTED_CLASSES = {'Low': 12318, 'Medium': 25637, 'High': 10923}
EXPECTED_DEV_FINGERPRINT = 'ca3284aec3ab6e2094cbaf1e9c781d5151b460119617cba4d8f7859cee277cb5'
EXPECTED_DT = {'max_depth': 10, 'min_samples_leaf': 4,
               'min_samples_split': 2, 'class_weight': 'balanced'}
EXPECTED_RF = {'n_estimators': 500, 'max_depth': 20,
               'min_samples_split': 5, 'class_weight': 'balanced'}


def _index_fingerprint(index):
    h = hashlib.sha256()
    for val in index:
        h.update(str(val).encode('utf-8'))
        h.update(b'\0')
    return h.hexdigest()


def _load_verified_helper():
    if not SOURCE.is_file():
        raise RuntimeError('REQUIRED_ORIGINAL_HELPER_NOT_FOUND')
    spec = importlib.util.spec_from_file_location('hms_ro1_verified_helper', SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError('ORIGINAL_HELPER_LOAD_FAILED')
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)   # Does not execute helper.main().
    return helper


def main():
    stage = 'CHECK_ENVIRONMENT'
    try:
        if not all(p.is_file() for p in (SOURCE, FREEZE, AUDIT)):
            raise RuntimeError('KIT_FILES_MISSING')
        if not Path('/content/drive/MyDrive').exists():
            raise RuntimeError('GOOGLE_DRIVE_NOT_MOUNTED')
        if 'X_dev_private' not in globals() or 'y_dev_private' not in globals():
            raise RuntimeError('RUN_OFFICIAL_STAGE1_AND_STAGE2A_FIRST')

        X = globals()['X_dev_private']
        y = globals()['y_dev_private']
        helper = _load_verified_helper()

        stage = 'VERIFY_FROZEN_REFERENCES'
        freeze_bytes = FREEZE.read_bytes()
        freeze = json.loads(freeze_bytes)
        audit = json.loads(AUDIT.read_text(encoding='utf-8'))
        retained = audit['training_only_missingness_rule']['retained_predictors']
        if freeze.get('experimental_setting') != 'HMS Comparable':
            raise RuntimeError('WRONG_EXPERIMENT')
        if retained != helper.OFFICIAL_PREDICTORS or len(retained) != EXPECTED_P:
            raise RuntimeError('PREDICTOR_REGISTER_MISMATCH')
        if (freeze['split_fingerprints_from_this_recovery_forward']['development_index_sha256']
                != EXPECTED_DEV_FINGERPRINT):
            raise RuntimeError('FROZEN_SPLIT_MISMATCH')
        dt_params = freeze['individual_models']['Decision Tree']['params']
        rf_params = freeze['individual_models']['Random Forest']['params']
        if dt_params != EXPECTED_DT or rf_params != EXPECTED_RF:
            raise RuntimeError('FROZEN_MODEL_CONFIGURATION_MISMATCH')

        stage = 'VERIFY_OFFICIAL_DEVELOPMENT_PARTITION'
        if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series):
            raise RuntimeError('DEVELOPMENT_TYPES_MISMATCH')
        if X.shape != (EXPECTED_N, EXPECTED_P) or y.shape != (EXPECTED_N,):
            raise RuntimeError('DEVELOPMENT_SHAPE_MISMATCH')
        if list(X.columns) != retained:
            raise RuntimeError('DEVELOPMENT_COLUMN_MISMATCH')
        if not X.index.equals(y.index) or not X.index.is_unique:
            raise RuntimeError('DEVELOPMENT_INDEX_ALIGNMENT_MISMATCH')
        if _index_fingerprint(X.index) != EXPECTED_DEV_FINGERPRINT:
            raise RuntimeError('DEVELOPMENT_INDEX_FINGERPRINT_MISMATCH')
        if y.value_counts().to_dict() != EXPECTED_CLASSES:
            raise RuntimeError('DEVELOPMENT_CLASS_COUNTS_MISMATCH')
        if X.isna().mean().gt(0.40).any():
            raise RuntimeError('MISSINGNESS_RULE_MISMATCH')
        if X.columns.duplicated().any():
            raise RuntimeError('DUPLICATE_PREDICTOR_COLUMNS')
        print('PASS: original 48,878 development records, frozen fingerprint, 37 predictors.')
        print('PASS: original DT/RF configuration and preprocessing reference verified.')

        stage = 'CHECK_OUTPUT_PATHS'
        csv_path = OUTDIR / 'HMS_Comparable_DT_RF_All37_Permutation_MacroF1.csv'
        json_path = OUTDIR / 'HMS_Comparable_DT_RF_Permutation_Provenance.json'
        if csv_path.exists() or json_path.exists():
            raise RuntimeError('OUTPUT_ALREADY_EXISTS_NO_OVERWRITE')

        stage = 'CREATE_INTERNAL_DEVELOPMENT_VALIDATION_SPLIT'
        # All indices here index ONLY the frozen development sample, not the
        # independent test set. Validation rows are never used for fitting.
        positions = np.arange(EXPECTED_N)
        train_pos, val_pos = train_test_split(
            positions, test_size=INTERNAL_VALIDATION_FRACTION,
            stratify=y.to_numpy(), random_state=SPLIT_SEED,
        )
        X_train = X.iloc[train_pos]
        y_train = y.iloc[train_pos]
        X_val = X.iloc[val_pos]
        y_val = y.iloc[val_pos]
        if not X_train.index.is_unique or len(set(train_pos).intersection(val_pos)):
            raise RuntimeError('INTERNAL_SPLIT_OVERLAP')
        if len(train_pos) + len(val_pos) != EXPECTED_N:
            raise RuntimeError('INTERNAL_SPLIT_SIZE_MISMATCH')
        print(f'PASS: internal development training n={len(train_pos)}, validation n={len(val_pos)}.')
        print('Neither the original 30% test partition nor any test scores are used.')

        stage = 'FIT_AND_PERMUTE_ON_VALIDATION_ONLY'
        model_specs = {
            'DT': DecisionTreeClassifier(**dt_params, random_state=SPLIT_SEED),
            'RF': RandomForestClassifier(**rf_params, random_state=SPLIT_SEED, n_jobs=2),
        }
        table = pd.DataFrame({'predictor': retained})
        baselines = {}
        for code, estimator in model_specs.items():
            print(f'Fitting supplementary {code} on internal training subset...')
            pipe = Pipeline([
                ('preprocessor', helper.make_preprocessor(retained)),
                ('model', estimator),
            ])
            pipe.fit(X_train, y_train)
            baseline = float(f1_score(y_val, pipe.predict(X_val), average='macro'))
            baselines[code] = baseline
            print(f'{code} internal validation baseline Macro F1: {baseline:.6f}')
            print(f'Computing original-predictor permutation importance: {code}...')
            # Pipeline gets original 37-column DataFrame. Shuffling yr_sch
            # operates on its original column *before* seven-column one-hot
            # encoding. No encoded-level/grouping approximation is necessary.
            result = permutation_importance(
                pipe, X_val, y_val, scoring='f1_macro',
                n_repeats=N_REPEATS, random_state=SPLIT_SEED,
                n_jobs=1,
            )
            if result.importances.shape != (EXPECTED_P, N_REPEATS):
                raise RuntimeError('PERMUTATION_RESULT_SHAPE_MISMATCH')
            if not np.isfinite(result.importances).all():
                raise RuntimeError('NONFINITE_IMPORTANCE')
            if not np.isclose(float(result.importances_mean[0]),
                              float(result.importances[0].mean()), atol=1e-12):
                raise RuntimeError('PERMUTATION_MEAN_MISMATCH')
            table[f'{code}_perm_drop_macro_f1_mean'] = result.importances_mean
            table[f'{code}_perm_drop_macro_f1_std'] = result.importances_std
            table[f'{code}_rank'] = table[f'{code}_perm_drop_macro_f1_mean'].rank(
                ascending=False, method='min').astype(int)

        stage = 'WRITE_AGGREGATES_ONLY'
        table = table.sort_values(['RF_rank', 'predictor'], kind='stable')
        if len(table) != EXPECTED_P or table.predictor.nunique() != EXPECTED_P:
            raise RuntimeError('FINAL_OUTPUT_MAPPING_MISMATCH')
        provenance = {
            'experiment': 'HMS Comparable',
            'analysis': 'Supplementary ORIGINAL-PREDICTOR permutation importance on fresh internal development-validation split',
            'method': 'sklearn.inspection.permutation_importance on preprocessing+estimator Pipeline, with Macro F1 scoring',
            'permutation_importance_performed': True,
            'importance_definition': 'baseline validation Macro F1 minus Macro F1 after shuffling one original predictor',
            'original_predictors': EXPECTED_P,
            'n_repeats': N_REPEATS,
            'internal_validation_fraction': INTERNAL_VALIDATION_FRACTION,
            'internal_split_stratified': True,
            'internal_split_seed': SPLIT_SEED,
            'original_development_n': EXPECTED_N,
            'internal_training_n': int(len(train_pos)),
            'internal_validation_n': int(len(val_pos)),
            'internal_training_class_counts': {str(k): int(v) for k,v in y_train.value_counts().items()},
            'internal_validation_class_counts': {str(k): int(v) for k,v in y_val.value_counts().items()},
            'original_development_index_sha256': EXPECTED_DEV_FINGERPRINT,
            'internal_training_index_sha256': _index_fingerprint(X_train.index),
            'internal_validation_index_sha256': _index_fingerprint(X_val.index),
            'official_freeze_manifest_sha256': hashlib.sha256(freeze_bytes).hexdigest(),
            'DT_frozen_params': dt_params,
            'RF_frozen_params': rf_params,
            'DT_baseline_internal_validation_macro_f1': baselines['DT'],
            'RF_baseline_internal_validation_macro_f1': baselines['RF'],
            'validation_rows_used_to_fit_preprocessing_or_estimator': False,
            'new_supplementary_fits_not_original_frozen_checkpoints': True,
            'hyperparameter_tuning_performed': False,
            'official_independent_test_accessed': False,
            'official_independent_test_predictions_generated': False,
            'official_frozen_results_changed': False,
            'raw_hms_dataset_loaded_by_this_script': False,
            'respondent_level_information_exported': False,
            'sklearn_version': sklearn.__version__,
            'numpy_version': np.__version__,
            'pandas_version': pd.__version__,
            'limitations': [
                'Internal validation is one 80:20 split within development, not five-fold CV or an independent external evaluation.',
                'Earlier hyperparameters were selected on development, so this is post-hoc descriptive interpretation, not an unbiased performance estimate.',
                'Correlated features can share importance; some meaningful predictors can have near-zero scores.',
                'A negative importance is valid and means shuffled performance happened to improve.',
                'Model-specific importance is not proof of clinical, causal, or prospective risk effects.',
                'Comparable and Expanded must be compared using matched evaluation designs, not absolute percentages.',
            ],
            'created_utc': datetime.now(timezone.utc).isoformat(),
        }
        OUTDIR.mkdir(parents=True, exist_ok=True)
        table.to_csv(csv_path, index=False)
        json_path.write_text(json.dumps(provenance, indent=2), encoding='utf-8')

        print('PASS: 37 original predictors individually permuted on unseen internal validation rows.')
        print('PASS: aggregate-only CSV and JSON saved; no private rows exported.')
        print('\nTop 10 Random Forest predictors by Mean Macro F1 drop:')
        print(table[['predictor', 'RF_perm_drop_macro_f1_mean',
                     'DT_perm_drop_macro_f1_mean']].head(10).to_string(index=False))
        print('\nOUTPUT:', csv_path)
        print('OUTPUT:', json_path)
        print('SUPPLEMENTARY ANALYSIS ONLY; original 30% independent test untouched.')
    except Exception as e:
        # Deliberately DO NOT include e, traceback, or any data values:
        # those could expose respondent-level information in an error log.
        print('SAFE STOP:', stage)
        print('Error type:', type(e).__name__)
        if isinstance(e, RuntimeError):
            known_reasons = {
                'KIT_FILES_MISSING', 'GOOGLE_DRIVE_NOT_MOUNTED',
                'RUN_OFFICIAL_STAGE1_AND_STAGE2A_FIRST',
                'REQUIRED_ORIGINAL_HELPER_NOT_FOUND', 'ORIGINAL_HELPER_LOAD_FAILED',
                'WRONG_EXPERIMENT', 'PREDICTOR_REGISTER_MISMATCH',
                'FROZEN_SPLIT_MISMATCH', 'FROZEN_MODEL_CONFIGURATION_MISMATCH',
                'DEVELOPMENT_TYPES_MISMATCH', 'DEVELOPMENT_SHAPE_MISMATCH',
                'DEVELOPMENT_COLUMN_MISMATCH', 'DEVELOPMENT_INDEX_ALIGNMENT_MISMATCH',
                'DEVELOPMENT_INDEX_FINGERPRINT_MISMATCH',
                'DEVELOPMENT_CLASS_COUNTS_MISMATCH', 'MISSINGNESS_RULE_MISMATCH',
                'DUPLICATE_PREDICTOR_COLUMNS', 'OUTPUT_ALREADY_EXISTS_NO_OVERWRITE',
                'INTERNAL_SPLIT_OVERLAP', 'INTERNAL_SPLIT_SIZE_MISMATCH',
                'PERMUTATION_RESULT_SHAPE_MISMATCH', 'NONFINITE_IMPORTANCE',
                'PERMUTATION_MEAN_MISMATCH', 'FINAL_OUTPUT_MAPPING_MISMATCH',
            }
            if str(e) in known_reasons:
                print('Safe reason:', str(e))
        print('No respondent-level values printed.')


if __name__ == '__main__':
    main()
