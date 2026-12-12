# HMS EXPANDED: ONE-RUN RESTORE + FROZEN MODEL TEST EVALUATION
# This program runs exclusively in the user's own Google Colab.
# Does NOT train, tune, refit, or export respondent-level information.
# Requires the original CSV, predictor register, audit JSON in /content/.
# Results saved to the existing checkpoint folder in Drive.
import os
from pathlib import Path
os.chdir('/content')
from google.colab import drive
if not Path('/content/drive/MyDrive').is_dir():
    drive.mount('/content/drive')
checkpoint_root = Path('/content/drive/MyDrive/HMS_Expanded_Private_Model_Checkpoints')
assert checkpoint_root.is_dir(), 'Frozen model checkpoint folder missing'
assert not (checkpoint_root/'HMS_Expanded_Final_Test'/'FINAL_EVALUATION_COMPLETE.json').exists(), 'Final evaluation already completed; do not rerun.'
for required_file in ('HMS_2024-2025_PUBLIC_instchars.csv', 'HMS_Expanded_Predictor_Register_82_Rows_v1.csv', 'hms_expanded_stage2ea_feature_audit.json'):
    assert (Path('/content')/required_file).is_file(), f'Missing /content/{required_file}'
print('All required source files present in your private Colab. Starting original feature preparation.')

import pandas as pd
import numpy as np
from pathlib import Path

print("=== STEP 12D: ORIGINAL HMS POPULATION ===")

# Exact questionnaire blocks from the locked Stage 1 logic
standard_fields = [
    "field_hum", "field_nat", "field_soc", "field_arc",
    "field_art", "field_bus", "field_den", "field_ed",
    "field_eng", "field_law", "field_med", "field_mus",
    "field_nur", "field_pharm", "field_prep", "field_ph",
    "field_pp", "field_sw", "field_und", "field_other"
]

tech_fields = [
    "field_nat_tech", "field_arc", "field_const",
    "field_bus_tech", "field_den_tech", "field_ed_tech",
    "field_manu", "field_auto", "field_heal",
    "field_nur_tech", "field_cul", "field_crim",
    "field_vet", "field_hosp", "field_eng_tech",
    "field_comp", "field_finan", "field_hums",
    "field_anim", "field_film", "field_design",
    "field_cos", "field_fas", "field_lib",
    "field_photo", "field_other_tech"
]

tech_degrees = [
    "degree_cert", "degree_license",
    "degree_apprent", "degree_conted",
    "degree_noncred"
]

# field_arc cannot establish which questionnaire
# route the student received.
standard_exclusive = [
    c for c in standard_fields if c != "field_arc"
]

tech_exclusive = [
    c for c in tech_fields if c != "field_arc"
]

phq_cols = [f"phq9_{i}" for i in range(1, 10)]
gad_cols = [f"gad7_{i}" for i in range(1, 8)]
target_cols = phq_cols + gad_cols

required = list(dict.fromkeys(
    target_cols
    + standard_exclusive
    + tech_exclusive
    + tech_degrees
))

# Read only necessary columns locally in Colab
local_data = pd.read_csv(
    "/content/HMS_2024-2025_PUBLIC_instchars.csv",
    usecols=lambda name: name in required,
    low_memory=False
)

missing = sorted(set(required) - set(local_data.columns))
assert not missing, f"Required fields missing: {missing}"

numeric_data = local_data.apply(
    pd.to_numeric, errors="coerce"
)

# Reproduce the original target-eligibility rule
eligible = (
    numeric_data[target_cols]
    .isin([1, 2, 3, 4])
    .all(axis=1)
)

assert int(eligible.sum()) == 71274, (
    "Target-eligible population does not match."
)

# An answered select-all block requires
# at least one explicitly selected option (=1).
standard_evidence = (
    numeric_data.loc[eligible, standard_exclusive]
    .eq(1).any(axis=1)
)

tech_field_evidence = (
    numeric_data.loc[eligible, tech_exclusive]
    .eq(1).any(axis=1)
)

tech_degree_evidence = (
    numeric_data.loc[eligible, tech_degrees]
    .eq(1).any(axis=1)
)

tech_evidence = (
    tech_field_evidence | tech_degree_evidence
)

# Recreate the four original route categories
standard_only = standard_evidence & ~tech_evidence
tech_only = ~standard_evidence & tech_evidence
both = standard_evidence & tech_evidence
unresolved = ~standard_evidence & ~tech_evidence

counts = {
    "Standard evidence only": int(standard_only.sum()),
    "Tech evidence only": int(tech_only.sum()),
    "Both evidence types": int(both.sum()),
    "Unresolved": int(unresolved.sum())
}

expected = {
    "Standard evidence only": 69826,
    "Tech evidence only": 435,
    "Both evidence types": 239,
    "Unresolved": 774
}

print("\n--- QUESTIONNAIRE ROUTE COUNTS ---")
for group, count in counts.items():
    print(
        f"{group}: {count} "
        f"(expected {expected[group]})"
    )

matched = counts == expected

print("\n=== FINAL STATUS ===")
print("All four group counts match:", matched)

# Preserve the original CSV row indices in
# private Colab memory for the next step.
if matched:
    stage12d_population_indices = (
        standard_only.index[standard_only].copy()
    )

    assert len(stage12d_population_indices) == 69826

    print("Official population recovered: 69,826")
    print("Next: Verify original split membership")
    print("STEP 12D PASSED")
else:
    print("STEP 12D STOPPED — review discrepancies")

print("Model training performed: No")
print("Official methodology frozen: False")



import pandas as pd
import numpy as np
import json
import hashlib
from pathlib import Path
from sklearn.model_selection import train_test_split

print("=== STEP 12E: OFFICIAL SPLIT VERIFICATION ===")

# Use the population recovered in Step 12D
assert "stage12d_population_indices" in globals(), (
    "Run Step 12D first."
)

population_idx = stage12d_population_indices

assert len(population_idx) == 69826

# Reconstruct the exact original three-class target
# using the privately loaded PHQ-9/GAD-7 items.
phq = numeric_data.loc[population_idx, phq_cols]
gad = numeric_data.loc[population_idx, gad_cols]

assert phq.isin([1, 2, 3, 4]).all().all()
assert gad.isin([1, 2, 3, 4]).all().all()

phq_total = (phq - 1).sum(axis=1)
gad_total = (gad - 1).sum(axis=1)

risk_target_private = pd.Series(
    np.select(
        [
            (phq_total >= 15) | (gad_total >= 15),
            (phq_total >= 5) | (gad_total >= 5)
        ],
        ["High", "Medium"],
        default="Low"
    ),
    index=population_idx,
    name="Risk_Category"
)

# Reproduce original stratified split
dev_idx, test_idx = train_test_split(
    population_idx,
    test_size=0.30,
    random_state=42,
    stratify=risk_target_private.loc[population_idx]
)

dev_idx = pd.Index(dev_idx)
test_idx = pd.Index(test_idx)

# Original fingerprint method:
# SHA-256 of ordered row-index strings,
# separated by null bytes.
def official_index_fingerprint(index):
    h = hashlib.sha256()

    for value in index:
        h.update(str(value).encode("utf-8"))
        h.update(b"\0")

    return h.hexdigest()

dev_hash = official_index_fingerprint(dev_idx)
test_hash = official_index_fingerprint(test_idx)

# Read the historical reference
audit = json.loads(
    Path(
        "hms_expanded_stage2ea_feature_audit.json"
    ).read_text()
)

expected_split = audit["split"]

dev_match = (
    dev_hash ==
    expected_split["development_index_sha256"]
)

test_match = (
    test_hash ==
    expected_split["test_index_sha256"]
)

counts_match = (
    len(dev_idx) == 48878
    and len(test_idx) == 20948
)

print("\n--- DEVELOPMENT SET ---")
print("Students:", len(dev_idx))
print("Expected:", 48878)
print("Fingerprint matched:", dev_match)

print("\n--- TEST SET ---")
print("Students:", len(test_idx))
print("Expected:", 20948)
print("Fingerprint matched:", test_match)

print("\n--- DEVELOPMENT CLASS COUNTS ---")
print(
    risk_target_private.loc[dev_idx]
    .value_counts()
    .reindex(["Low", "Medium", "High"])
)

print("\n--- FINAL VERIFICATION ---")

all_passed = (
    dev_match and test_match and counts_match
    and len(dev_idx.intersection(test_idx)) == 0
)

print("Population:", len(population_idx))
print("Development and test disjoint:",
      len(dev_idx.intersection(test_idx)) == 0)
print("ALL CHECKS PASSED:", all_passed)

# Save aggregate metadata only.
if all_passed:
    verification = {
        "status": "SPLIT_VERIFIED",
        "population_n": 69826,
        "development_n": len(dev_idx),
        "test_n": len(test_idx),
        "development_sha256": dev_hash,
        "test_sha256": test_hash,
        "matches_official_comparable": True,
        "official_methods_frozen": False,
        "test_evaluated_in_expanded": False
    }

    Path("HMS_Expanded_Split_Verification.json").write_text(
        json.dumps(verification, indent=2)
    )

    print("STEP 12E PASSED")
    print("Original split recovered in private memory")
else:
    print("STEP 12E STOPPED")
    print("Do not continue to modelling")



import pandas as pd
import numpy as np
import json
from pathlib import Path

print("=== STEP 13: DEVELOPMENT-ONLY MISSINGNESS AUDIT ===")

# Confirm the original split was verified
verification = json.loads(
    Path("HMS_Expanded_Split_Verification.json").read_text()
)

assert verification["status"] == "SPLIT_VERIFIED"
assert verification["matches_official_comparable"] is True
assert len(dev_idx) == 48878

# Load predictor register
register = pd.read_csv(
    "HMS_Expanded_Predictor_Register_82_Rows_v1.csv",
    keep_default_na=False
)

primary_cols = register.loc[
    register["selection_status"] == "primary",
    "variable"
].tolist()

assert len(primary_cols) == 74
assert len(set(primary_cols)) == 74

# Reuse Standard-field and Tech-route decisions from Step 12D.
# These blocks were established previously.
blocks = {
    "gender": [
        "gender_male", "gender_female", "gender_queer",
        "gender_nonbin", "gender_trans",
        "gender_prefnoresp", "gender_selfID"
    ],
    "standard_field": standard_fields,
    "grade": [
        "gr_A", "gr_B", "gr_C", "gr_D",
        "gr_F", "gr_none", "gr_dk"
    ],
    "race": [
        "race_black", "race_ainaan", "race_asian",
        "race_his", "race_pi", "race_mides",
        "race_white", "race_other"
    ],
    "degree": [
        "degree_ass", "degree_bach", "degree_ma",
        "degree_jd", "degree_md", "degree_phd",
        "degree_other", "degree_nd"
    ]
}

# Include complete blocks to interpret blank responses correctly
required_cols = sorted(
    set(primary_cols).union(
        *(set(names) for names in blocks.values())
    )
)

source_path = Path(
    "/content/HMS_2024-2025_PUBLIC_instchars.csv"
)

header = pd.read_csv(source_path, nrows=0).columns

missing_cols = sorted(set(required_cols) - set(header))
assert not missing_cols, (
    f"Missing block/predictor fields: {missing_cols}"
)

# Load only relevant variables in the user's private Colab
source = pd.read_csv(
    source_path,
    usecols=required_cols,
    low_memory=False
)

assert len(source) == 84735
assert dev_idx.isin(source.index).all()

# Select development records BEFORE any statistics
dev_data = source.loc[dev_idx].copy()
del source

assert len(dev_data) == 48878

# Select-all question handling
recoding_summary = {}

for block_name, columns in blocks.items():

    numeric_block = dev_data[columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Stop if unexpectedly coded values are present
    invalid_text = (
        dev_data[columns].notna()
        & numeric_block.isna()
    )

    invalid_codes = (
        numeric_block.notna()
        & ~numeric_block.isin([0, 1])
    )

    assert not invalid_text.any().any(), (
        f"Unexpected text codes in {block_name}"
    )
    assert not invalid_codes.any().any(), (
        f"Unexpected nonbinary codes in {block_name}"
    )

    # Answered when at least one option is selected
    answered = numeric_block.eq(1).any(axis=1)

    recoded_count = 0

    for column in columns:
        values = numeric_block[column]

        to_zero = answered & values.isna()

        recoded_count += int(to_zero.sum())

        dev_data[column] = values.mask(to_zero, 0)

    recoding_summary[block_name] = recoded_count

# Calculate missingness ONLY on development data
records = []

for variable in primary_cols:

    missing_n = int(dev_data[variable].isna().sum())
    missing_pct = 100 * missing_n / len(dev_data)

    records.append({
        "variable": variable,
        "available_n": len(dev_data) - missing_n,
        "missing_n": missing_n,
        "missing_pct": round(missing_pct, 4),
        "decision": (
            "EXCLUDE_MISSINGNESS"
            if missing_pct > 40
            else "RETAIN"
        )
    })

missingness_audit = pd.DataFrame(records)

retained = missingness_audit.loc[
    missingness_audit["decision"] == "RETAIN",
    "variable"
].tolist()

excluded = missingness_audit.loc[
    missingness_audit["decision"] == "EXCLUDE_MISSINGNESS",
    "variable"
].tolist()

# Save aggregate-only results
output_csv = "HMS_Expanded_Step13_Missingness_Audit.csv"

missingness_audit.to_csv(
    output_csv,
    index=False
)

summary = {
    "stage": "DEVELOPMENT_MISSINGNESS_AUDIT",
    "development_n": len(dev_data),
    "test_values_used_for_screening": False,
    "missingness_threshold_percent": 40,
    "candidate_count": len(primary_cols),
    "retained_count": len(retained),
    "excluded_count": len(excluded),
    "excluded_variables": excluded,
    "select_all_blank_recodes": recoding_summary,
    "official_methods_frozen": False
}

Path("HMS_Expanded_Step13_Summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\n--- PREDICTOR SCREENING ---")
print("Primary candidates:", len(primary_cols))
print("Retained:", len(retained))
print("Excluded for >40% missingness:", len(excluded))
print("Excluded variables:", excluded if excluded else "None")

print("\n--- IMPORTANT PREDICTORS ---")
print(
    missingness_audit.loc[
        missingness_audit["variable"].isin(
            ["housing_worry", "lonesc",
             "flourish", "ther_lifetime"]
        ),
        ["variable", "missing_pct", "decision"]
    ].to_string(index=False)
)

print("\n--- SELECT-ALL RECODING ---")
for block, count in recoding_summary.items():
    print(f"{block}: {count} blank options recoded")

print("\n--- FINAL STATUS ---")
print("Development-only screening: True")
print("Test values used: False")
print("Methods frozen: False")
print("STEP 13 COMPLETE")



import pandas as pd
import numpy as np
import json
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)
from sklearn.impute import SimpleImputer

print("=== STEP 17: HMS EXPANDED PREPROCESSING ===")

# Ensure the previous stages are available
assert len(dev_data) == 48878
assert dev_data.index.equals(dev_idx)

register = pd.read_csv(
    "HMS_Expanded_Predictor_Register_82_Rows_v1.csv",
    keep_default_na=False
)

primary = register.loc[
    register["selection_status"] == "primary",
    "variable"
].tolist()

comparable = register.loc[
    (register["selection_status"] == "primary")
    & (register["is_comparable_baseline"] == "yes"),
    "variable"
].tolist()

assert len(primary) == 74
assert len(comparable) == 37
assert len(set(primary)) == 74

# --------------------------------------------------
# 1. DEFINE FEATURE TYPES
# --------------------------------------------------

numeric_features = [
    "age", "lonesc", "flourish"
]

# Explicit indicator blocks, rather than
# guessing types from the number of unique values.
binary_prefixes = (
    "gender_", "field_", "gr_",
    "race_", "degree_"
)

binary_features = [
    c for c in primary
    if c.startswith(binary_prefixes)
    or c in {
        "ther_lifetime",
        "international",
        "inst_public"
    }
]

categorical_features = [
    c for c in primary
    if c not in numeric_features
    and c not in binary_features
]

# Original Comparable design safeguards
assert set(comparable).issubset(set(primary))
assert "age" in comparable
assert "yr_sch" in comparable

assert (
    set(comparable) - {"age", "yr_sch"}
).issubset(set(binary_features))

assert len(
    numeric_features
    + binary_features
    + categorical_features
) == 74

assert len(set(
    numeric_features
    + binary_features
    + categorical_features
)) == 74

# --------------------------------------------------
# 2. PRIVATE DEVELOPMENT DATA
# --------------------------------------------------

raw_X = dev_data[primary].copy()

X_numeric = raw_X.apply(
    pd.to_numeric,
    errors="coerce"
)

# Never silently convert unknown text to missing
unexpected_text = [
    c for c in primary
    if (
        raw_X[c].notna()
        & X_numeric[c].isna()
    ).any()
]

assert not unexpected_text, (
    "Review nonnumeric data in: "
    + str(unexpected_text)
)

# Verify binary coding
invalid_binary = [
    c for c in binary_features
    if not X_numeric[c].dropna().isin([0, 1]).all()
]

assert not invalid_binary, (
    "Unexpected binary codes: "
    + str(invalid_binary)
)

X_dev_expanded_private = X_numeric

y_dev_expanded_private = (
    risk_target_private.loc[dev_idx].copy()
)

assert X_dev_expanded_private.index.equals(
    y_dev_expanded_private.index
)

assert len(X_dev_expanded_private) == 48878
assert len(y_dev_expanded_private) == 48878

# --------------------------------------------------
# 3. CREATE PREPROCESSING FACTORY
# --------------------------------------------------

def make_expanded_preprocessor():

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="median"
        )),
        ("scaler", StandardScaler())
    ])

    binary_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="most_frequent"
        ))
    ])

    try:
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
            dtype=np.float32
        )
    except TypeError:
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse=False,
            dtype=np.float32
        )

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="most_frequent"
        )),
        ("encoder", encoder)
    ])

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                numerical_pipeline,
                numeric_features
            ),
            (
                "binary",
                binary_pipeline,
                binary_features
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        ],
        remainder="drop",
        sparse_threshold=0.0
    )

# Build preprocessing specification.
# DO NOT fit it to the complete development
# dataset outside cross-validation.
expanded_preprocessor = make_expanded_preprocessor()

# --------------------------------------------------
# 4. SAVE AGGREGATE DESIGN MANIFEST
# --------------------------------------------------

manifest = {
    "stage": "PREFREEZE_PREPROCESSING",
    "population_n": 69826,
    "development_n": 48878,
    "test_n": 20948,
    "comparable_predictors": 37,
    "expanded_predictors": 74,
    "numeric_features": numeric_features,
    "binary_features": binary_features,
    "categorical_features": categorical_features,
    "numeric_processing": [
        "median_imputation",
        "standard_scaling"
    ],
    "binary_processing": [
        "most_frequent_imputation"
    ],
    "categorical_processing": [
        "most_frequent_imputation",
        "one_hot_encoding",
        "ignore_unknown_categories"
    ],
    "preprocessing_inside_cv": True,
    "test_used_for_preprocessing": False,
    "therapy_history": (
        "Preserve original frozen Comparable "
        "ther_lifetime 0/1 definition. "
        "Document derivation ambiguity."
    ),
    "official_methods_frozen": False
}

Path(
    "HMS_Expanded_Step17_Preprocessing.json"
).write_text(json.dumps(manifest, indent=2))

print("\n--- FEATURE GROUPS ---")
print("Numerical:", len(numeric_features))
print("Binary:", len(binary_features))
print("Other categorical:", len(categorical_features))
print(
    "Total:",
    len(numeric_features)
    + len(binary_features)
    + len(categorical_features)
)

print("\n--- DATA INTEGRITY ---")
print(
    "Development rows:",
    len(X_dev_expanded_private)
)
print(
    "Development labels:",
    len(y_dev_expanded_private)
)
print("Original Comparable predictors:", len(comparable))
print("Test data accessed in this step: False")

print("\n--- PREPROCESSING STATUS ---")
print("Preprocessor constructed: True")
print("Preprocessor fitted: False")
print("Models trained: False")
print("Official methodology frozen: False")

print("\nSTEP 17 COMPLETE")


# ============================================================
# RESTORE THE ORIGINAL TEST DATA PREPARATION (NOT MODEL TRAINING)
# ============================================================
import numpy as np
import pandas as pd
import hashlib
import json
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support, matthews_corrcoef, roc_auc_score)
from sklearn.utils.validation import check_is_fitted

assert X_dev_expanded_private.shape == (48878, 74)
assert len(test_idx) == 20948
assert not X_dev_expanded_private.index.intersection(test_idx).size
assert official_index_fingerprint(test_idx) == expected_split['test_index_sha256']

# Reconstruct using the identical Step 13 five-block rule, including
# fully blank blocks remaining NaN. Verify development BEFORE test processing.
source = pd.read_csv(source_path, usecols=required_cols, low_memory=False)
assert len(source) == 84735
assert dev_idx.isin(source.index).all() and test_idx.isin(source.index).all()

def original_block_recoding(frame):
    out = frame.copy()
    for group, cols in blocks.items():
        block = out[cols].apply(pd.to_numeric, errors='coerce')
        assert not (out[cols].notna() & block.isna()).any().any(), f'Unexpected text in {group}'
        assert not (block.notna() & ~block.isin([0,1])).any().any(), f'Unexpected codes in {group}'
        answered = block.eq(1).any(axis=1)
        for col in cols:
            out[col] = block[col].mask(answered & block[col].isna(), 0)
    return out

# Exact original dev representation check (code-definitional proof).
recovered_dev = original_block_recoding(source.loc[dev_idx, required_cols])
recovered_dev = recovered_dev[primary].apply(pd.to_numeric, errors='coerce')
pd.testing.assert_frame_equal(recovered_dev, X_dev_expanded_private,
                              check_dtype=False, check_exact=True,
                              check_names=True)
print('PASS: complete 48,878-row development feature equivalence (74 columns).')

# Only after development equivalence verified: assemble independent holdout.
X_test = original_block_recoding(source.loc[test_idx, required_cols])
X_test = X_test[primary].apply(pd.to_numeric, errors='coerce')
del source, recovered_dev
assert X_test.shape == (20948, 74)
assert list(X_test.columns) == list(X_dev_expanded_private.columns)
assert X_test.index.equals(test_idx)
for col in binary_features:
    assert X_test[col].dropna().isin([0,1]).all(), f'Unexpected binary code in {col}'
y_test = risk_target_private.loc[test_idx]
assert X_test.index.equals(y_test.index) and y_test.notna().all()
assert set(y_test.unique()) == {'High','Low','Medium'}
print('PASS: independent test feature and label alignment (20,948 rows).')

# ============================================================
# VERIFY FROZEN ARTIFACTS
# ============================================================
def sha256(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

manifest_path = checkpoint_root/'HMS_Final_Evaluation_Manifest.json'
registry_path = checkpoint_root/'HMS_Final_Evaluation_Model_Registry.json'
alignment_path = checkpoint_root/'HMS_Proposal_Metric_Alignment.json'
manifest = json.loads(manifest_path.read_text())
registry = json.loads(registry_path.read_text())
alignment = json.loads(alignment_path.read_text())
assert registry['parent_manifest_sha256'] == sha256(manifest_path)
assert alignment['parent_manifest_sha256'] == sha256(manifest_path)
assert manifest['primary_metric'] == alignment['primary_metric'] == 'macro_f1'

names = ('DT','GNB','KNN','LR','RF','SVM')
models = {}
for name in names:
    record = registry['model_registry'][name]
    path = checkpoint_root/record['filename']
    assert path.is_file() and sha256(path) == record['sha256'], f'Hash failure: {name}'
    model = joblib.load(path)
    check_is_fitted(model)
    if hasattr(model,'feature_names_in_'):
        assert list(model.feature_names_in_) == primary, f'Feature order failure: {name}'
    elif hasattr(model,'n_features_in_'):
        assert model.n_features_in_ == 74
    models[name] = model

meta_path = checkpoint_root/'ensemble_oof'/'Stacking_MetaModel.joblib'
assert meta_path.is_file()
if 'artifact_sha256' in manifest and 'StackingMetaModel' in manifest['artifact_sha256']:
    assert sha256(meta_path) == manifest['artifact_sha256']['StackingMetaModel']
meta_artifact = joblib.load(meta_path)
assert isinstance(meta_artifact, dict), 'Unexpected stacking artifact format'
assert meta_artifact.get('base_models') == ['LR', 'RF', 'SVM'], 'Stacking base model order changed'
assert meta_artifact.get('passthrough') is False, 'Unexpected stacking passthrough setting'
expected_meta_features = [f'{model}_{category}' for model in ('LR','RF','SVM') for category in ('High','Low','Medium')]
assert list(meta_artifact.get('feature_names', [])) == expected_meta_features, 'Stacking input feature order changed'
assert list(map(str, meta_artifact.get('classes', []))) == ['High','Low','Medium'], 'Stacking recorded class order changed'
meta = meta_artifact['model']
check_is_fitted(meta)
assert meta.n_features_in_ == 9
assert list(map(str, meta.classes_)) == list(map(str, meta_artifact['classes'])), 'Meta-estimator class order differs from artifact record'
print('PASS: six frozen models and stacking meta-model loaded. No training.')

# ============================================================
# PREDICTION + ENSEMBLES (NO FIT CALLS)
# ============================================================
classes = ['High','Low','Medium']  # recorded stacking probability order
numeric_knn = {0:'High',1:'Low',2:'Medium'}
probs = {}
labels = {}
for name, model in models.items():
    raw = np.asarray(model.predict_proba(X_test),dtype=float)
    observed_classes = ([numeric_knn[int(k)] for k in model.classes_]
                        if name == 'KNN' else list(map(str,model.classes_)))
    assert set(observed_classes)==set(classes), f'Class mapping unexpected: {name}: {observed_classes}'
    aligned = raw[:,[observed_classes.index(k) for k in classes]]
    assert aligned.shape == (20948,3) and np.isfinite(aligned).all()
    assert np.allclose(aligned.sum(axis=1),1,atol=1e-6)
    probs[name] = aligned
    # Prefer native predict to retain estimator-specific tie decisions
    original_predictions = np.asarray(model.predict(X_test))
    labels[name] = (np.array([numeric_knn[int(v)] for v in original_predictions])
                    if name=='KNN' else original_predictions.astype(str))
    assert set(labels[name]).issubset(set(classes))
    print(name, 'predictions completed')

probs['Soft Voting'] = np.mean([probs[k] for k in ['LR','RF','SVM']],axis=0)
labels['Soft Voting'] = np.asarray(classes)[np.argmax(probs['Soft Voting'],axis=1)]

meta_X = np.column_stack([probs[k] for k in ['LR','RF','SVM']])
assert meta_X.shape == (20948,9)
meta_classes = list(map(str,meta.classes_))
assert set(meta_classes) == set(classes)
meta_proba = np.asarray(meta.predict_proba(meta_X),dtype=float)
probs['Stacking'] = meta_proba[:,[meta_classes.index(k) for k in classes]]
labels['Stacking'] = np.asarray(meta.predict(meta_X)).astype(str)
assert set(labels['Stacking']).issubset(set(classes))

# ============================================================
# REPORT + AGGREGATE OUTPUTS
# ============================================================
order = ['Low','Medium','High']
rows = []
per_class = []
matrices = {}
for name in [*names,'Soft Voting','Stacking']:
    pred=labels[name]
    p=probs[name][:,[classes.index(c) for c in order]]
    cm=confusion_matrix(y_test,pred,labels=order)
    matrices[name]=cm
    prec,rec,f1,supp=precision_recall_fscore_support(y_test,pred,labels=order,zero_division=0)
    specs=[]
    for j,c in enumerate(order):
        tp=cm[j,j]; fp=cm[:,j].sum()-tp; fn=cm[j,:].sum()-tp
        tn=cm.sum()-tp-fp-fn
        spec=tn/(tn+fp)
        specs.append(spec)
        per_class.append(dict(model=name, risk_class=c,precision=float(prec[j]),
                              recall=float(rec[j]), f1=float(f1[j]),
                              specificity=float(spec),support=int(supp[j])))
    # sklearn multiclass AUC expects classes alphabetically: High, Low, Medium
    auc = roc_auc_score(y_test, probs[name], labels=classes,
                        multi_class='ovr', average='macro')
    rows.append(dict(model=name,accuracy=float(accuracy_score(y_test,pred)),
                     macro_precision=float(prec.mean()),macro_recall=float(rec.mean()),
                     macro_f1=float(f1.mean()),weighted_f1=float(np.average(f1,weights=supp)),
                     roc_auc_ovr_macro=float(auc),specificity_macro=float(np.mean(specs)),
                     multiclass_mcc=float(matthews_corrcoef(y_test,pred)),
                     high_risk_recall=float(rec[order.index('High')])))

result = pd.DataFrame(rows).sort_values('macro_f1',ascending=False).reset_index(drop=True)
result.insert(0,'macro_f1_rank',np.arange(1,len(result)+1))

out=checkpoint_root/'HMS_Expanded_Final_Test'
assert not (out/'FINAL_EVALUATION_COMPLETE.json').exists(), 'Already completed: avoid repeating holdout evaluation.'
out.mkdir(exist_ok=True)
result.to_csv(out/'Eight_Model_Test_Comparison.csv',index=False)
pd.DataFrame(per_class).to_csv(out/'Eight_Model_Per_Class_Metrics.csv',index=False)
for name,cm in matrices.items():
    safe=name.replace(' ','_')
    pd.DataFrame(cm,index=order,columns=order).to_csv(out/f'{safe}_Confusion_Matrix.csv')
    fig,ax=plt.subplots(figsize=(5.5,4.7))
    im=ax.imshow(cm)
    ax.set_xticks(range(3),order);ax.set_yticks(range(3),order)
    ax.set_xlabel('Predicted class');ax.set_ylabel('Actual class')
    ax.set_title(f'{name}: Independent test')
    for i in range(3):
        for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',va='center')
    fig.colorbar(im,ax=ax);fig.tight_layout()
    fig.savefig(out/f'{safe}_Confusion_Matrix.png',dpi=180)
    plt.close(fig)

# Completion marker written only after all outputs generated
marker=dict(experiment='HMS Expanded',test_n=20948,features=74,
            original_test_fingerprint=official_index_fingerprint(test_idx),
            registry_sha256=sha256(registry_path),manifest_sha256=sha256(manifest_path),
            primary_metric='macro_f1',models=list(result.model),
            no_model_fitting=True,no_model_selection_on_test=True)
(out/'FINAL_EVALUATION_COMPLETE.json').write_text(json.dumps(marker,indent=2))
print('\\nFINAL INDEPENDENT TEST SCORES')
print(result.round(4).to_string(index=False))
print('\\nFINAL EVALUATION COMPLETE. Results:',out)
