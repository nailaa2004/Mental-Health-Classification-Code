# =====================================================================
# HMS COMPARABLE — REBUILD FIVE OFFICIAL NON-SVM MODELS
# NO RETUNING — NO TEST EVALUATION
# =====================================================================

import sys
import warnings

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler

warnings.filterwarnings("ignore")
sys.tracebacklimit = 0

RANDOM_SEED = 42
EXPECTED_DEV_N = 48878
EXPECTED_TEST_N = 20948
EXPECTED_FEATURES = 37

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

def run_fast_five_rebuild():
    stage = "START"

    try:
        stage = "ASSERT_OFFICIAL_INPUTS"

        required = [
            "X_dev_private",
            "y_dev_private",
            "X_test_private",
            "y_test_private",
            "hms_comparable_retained_predictors",
            "hms_comparable_imbalance_triggered"
        ]

        if not all(
            name in globals() and globals()[name] is not None
            for name in required
        ):
            raise RuntimeError("STAGE2A_MEMORY_MISSING")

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

        X_dev = X_dev_private
        y_dev = y_dev_private

        dt = SkPipeline([
            ("preprocessor", build_preprocessor(retained)),
            ("model", DecisionTreeClassifier(
                max_depth=10,
                min_samples_leaf=4,
                min_samples_split=2,
                class_weight="balanced",
                random_state=RANDOM_SEED
            ))
        ])

        gnb = ImbPipeline([
            ("preprocessor", build_preprocessor(retained)),
            ("sampler", RandomOverSampler(random_state=RANDOM_SEED)),
            ("model", GaussianNB(var_smoothing=1e-11))
        ])

        rf = SkPipeline([
            ("preprocessor", build_preprocessor(retained)),
            ("model", RandomForestClassifier(
                n_estimators=500,
                max_depth=20,
                min_samples_split=5,
                class_weight="balanced",
                random_state=RANDOM_SEED,
                n_jobs=2
            ))
        ])

        knn = ImbPipeline([
            ("preprocessor", build_preprocessor(retained)),
            ("sampler", RandomOverSampler(random_state=RANDOM_SEED)),
            ("model", KNeighborsClassifier(
                n_neighbors=11,
                weights="uniform",
                metric="euclidean",
                algorithm="kd_tree",
                n_jobs=2
            ))
        ])

        lr = SkPipeline([
            ("preprocessor", build_preprocessor(retained)),
            ("model", LogisticRegression(
                C=1.0,
                class_weight="balanced",
                max_iter=5000,
                random_state=RANDOM_SEED
            ))
        ])

        models = {
            "Decision Tree": dt,
            "Gaussian Naive Bayes": gnb,
            "Random Forest": rf,
            "KNN": knn,
            "Logistic Regression": lr
        }

        stage = "REFIT_FAST_FIVE"
        frozen = {}

        for name, model in models.items():
            print(f"Refitting selected {name} configuration...")
            model.fit(X_dev, y_dev)
            frozen[name] = model
            print(f"{name}: REFIT COMPLETE")

        globals()["hms_comparable_fast_five_frozen_private"] = frozen

        # Create/replace the working official-model dictionary with the five
        # completed models. The separate SVM script will merge SVM into this.
        globals()["hms_comparable_official_frozen_models_private"] = dict(frozen)

        globals()["hms_comparable_remaining_frozen_models_private"] = {
            "Gaussian Naive Bayes": frozen["Gaussian Naive Bayes"],
            "Random Forest": frozen["Random Forest"],
            "KNN": frozen["KNN"],
            "Logistic Regression": frozen["Logistic Regression"]
        }

        print()
        print("=" * 72)
        print("HMS COMPARABLE FAST-FIVE MODEL REBUILD: COMPLETE")
        print("=" * 72)
        print()
        print("PRIVACY STATUS: PASS")
        print("Non-SVM models refit: 5")
        print("SVM refit: NO — separate stage")
        print("Hyperparameters retuned: NO")
        print("Independent test evaluated: NO")
        print("Test predictions generated: NO")
        print()
        print("NEXT: run the separate official kernel-SVM rebuild script.")
        return frozen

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

hms_comparable_fast_five_frozen_private = run_fast_five_rebuild()
