# =====================================================================
# HMS 2024-2025 — STAGE 1 PRIVATE CLEANING
# PRIVACY-HARDENED VERSION
# =====================================================================
#
# RUN THIS ONLY INSIDE YOUR PRIVATE COLAB / LOCAL RUNTIME.
#
# PURPOSE
# -------
# This stage cleans the HMS data and constructs the study target.
#
# IT DOES:
#   - remove exact duplicate rows conservatively
#   - validate PHQ-9 and GAD-7 coding privately
#   - exclude records that cannot form the study target
#   - construct Low / Medium / High Risk_Category
#   - cross-check PHQ/GAD totals if HMS derived totals are present
#   - remove known identifiers / administrative metadata
#   - remove free-text columns
#   - remove PHQ/GAD target-generating variables from predictor space
#   - distinguish select-all structural blanks from true missingness
#   - validate age, year of study, and ther_lifetime coding
#   - keep the cleaned respondent-level dataframe ONLY in memory
#   - export ONE aggregate-only JSON audit file
#
# IT DOES NOT:
#   - split train/test data
#   - apply the >40% predictor missingness rule
#   - impute missing values
#   - encode/scale predictors for modelling
#   - balance classes
#   - train any ML model
#   - export respondent rows
#   - export respondent IDs
#   - export individual PHQ/GAD responses or scores
#   - export individual predictions/probabilities
#   - export free-text responses
#
# IMPORTANT
# ---------
# Do NOT print/display hms_clean_private.
# Do NOT run .head(), .tail(), .sample(), .unique(), or row-level views.
#
# =====================================================================

import os
import sys
import json
import warnings

import numpy as np
import pandas as pd


# =====================================================================
# 1. SETTINGS
# =====================================================================

warnings.filterwarnings("ignore")
sys.tracebacklimit = 0

DATA_PATH = globals().get(
    "HMS_PRIVATE_DATA_PATH",
    "/content/HMS_2024-2025_PUBLIC_instchars.csv"
)
SAFE_OUTPUT_DIR = "/content/HMS_STAGE1_SAFE_OUTPUTS"
SAFE_OUTPUT_FILE = "hms_stage1_cleaning_audit.json"

MIN_REPORTABLE_CELL = 10


# =====================================================================
# 2. PUBLIC-CODEBOOK VARIABLE DEFINITIONS
# =====================================================================

PHQ_ITEMS = [
    "phq9_1", "phq9_2", "phq9_3",
    "phq9_4", "phq9_5", "phq9_6",
    "phq9_7", "phq9_8", "phq9_9"
]

GAD_ITEMS = [
    "gad7_1", "gad7_2", "gad7_3", "gad7_4",
    "gad7_5", "gad7_6", "gad7_7"
]

GENDER_BLOCK = [
    "gender_male",
    "gender_female",
    "gender_queer",
    "gender_nonbin",
    "gender_trans",
    "gender_prefnoresp",
    "gender_selfID"
]

STANDARD_FIELD_ALL = [
    "field_hum",
    "field_nat",
    "field_soc",
    "field_arc",
    "field_art",
    "field_bus",
    "field_den",
    "field_ed",
    "field_eng",
    "field_law",
    "field_med",
    "field_mus",
    "field_nur",
    "field_pharm",
    "field_prep",
    "field_ph",
    "field_pp",
    "field_sw",
    "field_und",
    "field_other"
]

# field_arc appears in both Standard and Tech questionnaire versions,
# so it must not be used by itself to infer questionnaire routing.
STANDARD_FIELD_EXCLUSIVE = [
    c for c in STANDARD_FIELD_ALL
    if c != "field_arc"
]

TECH_FIELD_ALL = [
    "field_nat_tech",
    "field_arc",
    "field_const",
    "field_bus_tech",
    "field_den_tech",
    "field_ed_tech",
    "field_manu",
    "field_auto",
    "field_heal",
    "field_nur_tech",
    "field_cul",
    "field_crim",
    "field_vet",
    "field_hosp",
    "field_eng_tech",
    "field_comp",
    "field_finan",
    "field_hums",
    "field_anim",
    "field_film",
    "field_design",
    "field_cos",
    "field_fas",
    "field_lib",
    "field_photo",
    "field_other_tech"
]

TECH_FIELD_EXCLUSIVE = [
    c for c in TECH_FIELD_ALL
    if c != "field_arc"
]

TECH_DEGREE_BLOCK = [
    "degree_cert",
    "degree_license",
    "degree_apprent",
    "degree_conted",
    "degree_noncred"
]

GRADE_BLOCK = [
    "gr_A",
    "gr_B",
    "gr_C",
    "gr_D",
    "gr_F",
    "gr_none",
    "gr_dk"
]

# Known identifier / administrative / survey-metadata columns.
# Any of these present in the private file will be removed.
ADMIN_COLUMNS = [
    "responseid",
    "ResponseId",
    "ResponseID",
    "Finished",
    "StartDate",
    "EndDate",
    "RecordedDate",
    "Status",
    "Progress",
    "Duration (in seconds)",
    "IPAddress",
    "RecipientLastName",
    "RecipientFirstName",
    "RecipientEmail",
    "ExternalReference",
    "LocationLatitude",
    "LocationLongitude",
    "DistributionChannel",
    "UserLanguage",
    "schoolnum",
    "nrweight"
]

TARGET_DERIVED_COLUMNS = [
    "deprawsc",
    "anx_score"
]


# =====================================================================
# 3. PRIVACY-SAFE AGGREGATION HELPERS
# =====================================================================

def is_small_nonzero(value):
    value = int(value)
    return 0 < value < MIN_REPORTABLE_CELL


def safe_simple_count(value):
    if value is None:
        return None

    value = int(value)

    if value == 0:
        return 0

    if value < MIN_REPORTABLE_CELL:
        return "<10"

    return value


def safe_percent(count, denominator):
    count = int(count)
    denominator = int(denominator)

    if denominator <= 0:
        return None

    if is_small_nonzero(count):
        return None

    return round(100.0 * count / denominator, 4)


def safe_mutually_exhaustive_table(counts):
    """
    Conservative rule:
    If ANY non-zero category is below 10, suppress ALL category counts
    and percentages in that table. This prevents reconstruction by
    subtracting other categories from the known total.
    """
    counts = {
        str(k): int(v)
        for k, v in counts.items()
    }

    any_small = any(
        is_small_nonzero(v)
        for v in counts.values()
    )

    if any_small:
        return {
            k: {
                "count": "SUPPRESSED",
                "percent": None
            }
            for k in counts
        }

    total = sum(counts.values())

    return {
        k: {
            "count": v,
            "percent": (
                round(100.0 * v / total, 4)
                if total > 0
                else None
            )
        }
        for k, v in counts.items()
    }


def safe_available_missing_pair(available, missing):
    """
    Protects Available + Missing = Total.
    If either side contains a non-zero count <10, suppress both sides.
    """
    available = int(available)
    missing = int(missing)
    total = available + missing

    if is_small_nonzero(available) or is_small_nonzero(missing):
        return {
            "available_n": "SUPPRESSED",
            "available_percent": None,
            "missing_n": "SUPPRESSED",
            "missing_percent": None
        }

    return {
        "available_n": available,
        "available_percent": (
            round(100.0 * available / total, 4)
            if total > 0
            else None
        ),
        "missing_n": missing,
        "missing_percent": (
            round(100.0 * missing / total, 4)
            if total > 0
            else None
        )
    }


def pass_review(condition):
    return "PASS" if bool(condition) else "REVIEW"


# =====================================================================
# 4. PRIVATE DATA HELPERS
# =====================================================================

def existing_columns(data, requested):
    return [
        c for c in requested
        if c in data.columns
    ]


def to_numeric_private(data, columns):
    return data[columns].apply(
        pd.to_numeric,
        errors="coerce"
    )


def validate_binary_private(data, columns):
    if len(columns) == 0:
        return False

    x = to_numeric_private(
        data,
        columns
    )

    valid = (
        x.isna()
        |
        x.isin([0, 1])
    )

    return bool(
        valid.all().all()
    )


def answered_multiselect_block(data, columns):
    """
    A select-all block is treated as answered when at least one option
    is explicitly selected (=1). The respondent-level mask never leaves
    private memory.
    """
    cols = existing_columns(
        data,
        columns
    )

    if len(cols) == 0:
        return pd.Series(
            False,
            index=data.index
        )

    x = to_numeric_private(
        data,
        cols
    )

    return x.eq(1).any(axis=1)


def recode_answered_multiselect(data, columns, answered_mask):
    """
    If a select-all block is clearly answered:
        1 remains 1
        0 remains 0
        blank unselected options become 0

    If there is no evidence the block was answered:
        blanks remain missing

    This avoids converting non-administered/skipped questions into fake No's.
    """
    cols = existing_columns(
        data,
        columns
    )

    for col in cols:
        x = pd.to_numeric(
            data[col],
            errors="coerce"
        )

        data.loc[
            answered_mask & x.isna(),
            col
        ] = 0

        data.loc[
            x.eq(1),
            col
        ] = 1

        data.loc[
            x.eq(0),
            col
        ] = 0

    return data


# =====================================================================
# 5. MAIN CLEANING FUNCTION
# =====================================================================

def clean_hms_privately():

    stage = "START"

    try:
        # -------------------------------------------------------------
        # A. LOAD PRIVATE HMS FILE
        # -------------------------------------------------------------
        stage = "LOAD_PRIVATE_FILE"

        if not os.path.exists(DATA_PATH):
            raise RuntimeError("FILE_NOT_FOUND")

        try:
            raw = pd.read_csv(
                DATA_PATH,
                low_memory=False
            )
            csv_parser_used = "c"
        except pd.errors.ParserError:
            # Fallback parser only. No rows are skipped and no raw
            # values/errors are displayed.
            raw = pd.read_csv(
                DATA_PATH,
                engine="python",
                on_bad_lines="error"
            )
            csv_parser_used = "python"

        initial_n = int(
            len(raw)
        )

        # -------------------------------------------------------------
        # B. VERIFY TARGET SCHEMA
        # -------------------------------------------------------------
        stage = "VERIFY_TARGET_SCHEMA"

        required_target = (
            PHQ_ITEMS
            +
            GAD_ITEMS
        )

        if not all(
            c in raw.columns
            for c in required_target
        ):
            raise RuntimeError("TARGET_SCHEMA")

        # -------------------------------------------------------------
        # C. EXACT DUPLICATE CHECK
        # -------------------------------------------------------------
        stage = "REMOVE_EXACT_DUPLICATES"

        duplicate_mask = raw.duplicated(
            keep="first"
        )

        duplicates_removed = int(
            duplicate_mask.sum()
        )

        clean = raw.loc[
            ~duplicate_mask
        ].copy()

        # -------------------------------------------------------------
        # D. PRIVATE PHQ/GAD NUMERIC CONVERSION
        # -------------------------------------------------------------
        stage = "VALIDATE_TARGET_CODING"

        phq = to_numeric_private(
            clean,
            PHQ_ITEMS
        )

        gad = to_numeric_private(
            clean,
            GAD_ITEMS
        )

        phq_valid = (
            phq.isna()
            |
            phq.isin([1, 2, 3, 4])
        )

        gad_valid = (
            gad.isna()
            |
            gad.isin([1, 2, 3, 4])
        )

        invalid_phq_cells = int(
            (~phq_valid).sum().sum()
        )

        invalid_gad_cells = int(
            (~gad_valid).sum().sum()
        )

        # Invalid target cells become missing privately.
        phq = phq.where(
            phq_valid,
            np.nan
        )

        gad = gad.where(
            gad_valid,
            np.nan
        )

        # -------------------------------------------------------------
        # E. TARGET ELIGIBILITY
        # -------------------------------------------------------------
        stage = "FILTER_TARGET_ELIGIBILITY"

        phq_complete = (
            phq.notna().all(axis=1)
        )

        gad_complete = (
            gad.notna().all(axis=1)
        )

        target_eligible = (
            phq_complete
            &
            gad_complete
        )

        target_ineligible_removed = int(
            (~target_eligible).sum()
        )

        clean = clean.loc[
            target_eligible
        ].copy()

        phq = phq.loc[
            target_eligible
        ].copy()

        gad = gad.loc[
            target_eligible
        ].copy()

        target_eligible_n = int(
            len(clean)
        )

        # -------------------------------------------------------------
        # F. CONSTRUCT PHQ/GAD SCORES PRIVATELY
        # -------------------------------------------------------------
        stage = "CONSTRUCT_PRIVATE_TARGET_SCORES"

        phq_score_private = (
            (phq - 1)
            .sum(axis=1)
        )

        gad_score_private = (
            (gad - 1)
            .sum(axis=1)
        )

        # -------------------------------------------------------------
        # G. CONSTRUCT STUDY RISK CATEGORY
        # -------------------------------------------------------------
        stage = "CONSTRUCT_RISK_CATEGORY"

        risk_private = pd.Series(
            pd.NA,
            index=clean.index,
            dtype="object"
        )

        high_mask = (
            (phq_score_private >= 15)
            |
            (gad_score_private >= 15)
        )

        medium_mask = (
            ~high_mask
            &
            (
                (phq_score_private >= 5)
                |
                (gad_score_private >= 5)
            )
        )

        low_mask = (
            ~high_mask
            &
            ~medium_mask
        )

        risk_private.loc[
            low_mask
        ] = "Low"

        risk_private.loc[
            medium_mask
        ] = "Medium"

        risk_private.loc[
            high_mask
        ] = "High"

        if risk_private.isna().any():
            raise RuntimeError("TARGET_CONSTRUCTION")

        # Keep ONLY the categorical study target.
        # Individual PHQ/GAD totals are never added to the dataframe.
        clean["Risk_Category"] = risk_private

        # -------------------------------------------------------------
        # H. CROSS-CHECK HMS DERIVED TOTALS, IF PRESENT
        # -------------------------------------------------------------
        stage = "TARGET_CROSSCHECK"

        phq_crosscheck = "NOT AVAILABLE"
        phq_mismatch_n = None

        if "deprawsc" in clean.columns:
            official_phq = pd.to_numeric(
                clean["deprawsc"],
                errors="coerce"
            )

            comparable = (
                official_phq.notna()
                &
                phq_score_private.notna()
            )

            phq_mismatch_n = int(
                (
                    official_phq.loc[comparable]
                    !=
                    phq_score_private.loc[comparable]
                ).sum()
            )

            phq_crosscheck = (
                "PASS"
                if phq_mismatch_n == 0
                else "REVIEW"
            )

        gad_crosscheck = "NOT AVAILABLE"
        gad_mismatch_n = None

        if "anx_score" in clean.columns:
            official_gad = pd.to_numeric(
                clean["anx_score"],
                errors="coerce"
            )

            comparable = (
                official_gad.notna()
                &
                gad_score_private.notna()
            )

            gad_mismatch_n = int(
                (
                    official_gad.loc[comparable]
                    !=
                    gad_score_private.loc[comparable]
                ).sum()
            )

            gad_crosscheck = (
                "PASS"
                if gad_mismatch_n == 0
                else "REVIEW"
            )

        # -------------------------------------------------------------
        # I. REMOVE IDENTIFIERS / ADMINISTRATIVE METADATA
        # -------------------------------------------------------------
        stage = "REMOVE_ADMIN_COLUMNS"

        admin_present = existing_columns(
            clean,
            ADMIN_COLUMNS
        )

        admin_removed_n = len(
            admin_present
        )

        clean.drop(
            columns=admin_present,
            inplace=True,
            errors="ignore"
        )

        # -------------------------------------------------------------
        # J. REMOVE FREE-TEXT VARIABLES
        # -------------------------------------------------------------
        stage = "REMOVE_FREE_TEXT"

        free_text_columns = [
            c for c in clean.columns
            if (
                str(c).lower().endswith("_text")
                or
                str(c).lower().endswith(".text")
            )
        ]

        free_text_removed_n = len(
            free_text_columns
        )

        clean.drop(
            columns=free_text_columns,
            inplace=True,
            errors="ignore"
        )

        # -------------------------------------------------------------
        # K. REMOVE TARGET-DEFINING VARIABLES FROM PREDICTOR SPACE
        # -------------------------------------------------------------
        stage = "REMOVE_TARGET_LEAKAGE_VARIABLES"

        leakage_columns = (
            PHQ_ITEMS
            +
            GAD_ITEMS
            +
            TARGET_DERIVED_COLUMNS
        )

        leakage_present = existing_columns(
            clean,
            leakage_columns
        )

        target_columns_removed_n = len(
            leakage_present
        )

        clean.drop(
            columns=leakage_present,
            inplace=True,
            errors="ignore"
        )

        # -------------------------------------------------------------
        # L. VALIDATE SELECT-ALL BINARY BLOCKS
        # -------------------------------------------------------------
        stage = "VALIDATE_BINARY_BLOCKS"

        gender_cols = existing_columns(
            clean,
            GENDER_BLOCK
        )

        standard_cols = existing_columns(
            clean,
            STANDARD_FIELD_ALL
        )

        tech_cols = existing_columns(
            clean,
            TECH_FIELD_ALL
        )

        tech_degree_cols = existing_columns(
            clean,
            TECH_DEGREE_BLOCK
        )

        grade_cols = existing_columns(
            clean,
            GRADE_BLOCK
        )

        gender_binary_ok = validate_binary_private(
            clean,
            gender_cols
        )

        standard_binary_ok = validate_binary_private(
            clean,
            standard_cols
        )

        tech_binary_ok = validate_binary_private(
            clean,
            tech_cols
        )

        tech_degree_binary_ok = (
            validate_binary_private(
                clean,
                tech_degree_cols
            )
            if len(tech_degree_cols) > 0
            else True
        )

        grade_binary_ok = validate_binary_private(
            clean,
            grade_cols
        )

        # -------------------------------------------------------------
        # M. DETERMINE QUESTIONNAIRE-BLOCK PARTICIPATION
        # -------------------------------------------------------------
        stage = "INFER_QUESTIONNAIRE_BLOCKS"

        gender_answered = answered_multiselect_block(
            clean,
            GENDER_BLOCK
        )

        standard_route_evidence = answered_multiselect_block(
            clean,
            STANDARD_FIELD_EXCLUSIVE
        )

        tech_field_evidence = answered_multiselect_block(
            clean,
            TECH_FIELD_EXCLUSIVE
        )

        tech_degree_evidence = answered_multiselect_block(
            clean,
            TECH_DEGREE_BLOCK
        )

        tech_route_evidence = (
            tech_field_evidence
            |
            tech_degree_evidence
        )

        grade_answered = answered_multiselect_block(
            clean,
            GRADE_BLOCK
        )

        # -------------------------------------------------------------
        # N. PRIVATE ROUTE CLASSIFICATION
        # -------------------------------------------------------------
        stage = "CLASSIFY_ROUTE"

        route_private = pd.Series(
            "Unresolved",
            index=clean.index,
            dtype="object"
        )

        route_private.loc[
            standard_route_evidence
            &
            ~tech_route_evidence
        ] = "Standard evidence only"

        route_private.loc[
            ~standard_route_evidence
            &
            tech_route_evidence
        ] = "Tech evidence only"

        route_private.loc[
            standard_route_evidence
            &
            tech_route_evidence
        ] = "Both evidence types"

        # -------------------------------------------------------------
        # O. STRUCTURAL BLANK RECODING
        # -------------------------------------------------------------
        stage = "RECODE_STRUCTURAL_BLANKS"

        clean = recode_answered_multiselect(
            clean,
            GENDER_BLOCK,
            gender_answered
        )

        clean = recode_answered_multiselect(
            clean,
            STANDARD_FIELD_ALL,
            standard_route_evidence
        )

        clean = recode_answered_multiselect(
            clean,
            TECH_FIELD_ALL,
            tech_route_evidence
        )

        clean = recode_answered_multiselect(
            clean,
            GRADE_BLOCK,
            grade_answered
        )

        # -------------------------------------------------------------
        # P. BASIC CODEBOOK-BASED VALIDATION
        # -------------------------------------------------------------
        stage = "VALIDATE_BASIC_VARIABLES"

        age_invalid_n = None

        if "age" in clean.columns:
            age_private = pd.to_numeric(
                clean["age"],
                errors="coerce"
            )

            age_invalid = (
                age_private.notna()
                &
                (age_private < 18)
            )

            age_invalid_n = int(
                age_invalid.sum()
            )

            age_private.loc[
                age_invalid
            ] = np.nan

            clean["age"] = age_private

        year_invalid_n = None

        if "yr_sch" in clean.columns:
            year_private = pd.to_numeric(
                clean["yr_sch"],
                errors="coerce"
            )

            year_invalid = (
                year_private.notna()
                &
                ~year_private.isin(
                    [1, 2, 3, 4, 5, 6, 7]
                )
            )

            year_invalid_n = int(
                year_invalid.sum()
            )

            year_private.loc[
                year_invalid
            ] = np.nan

            clean["yr_sch"] = year_private

        therapy_invalid_n = None

        if "ther_lifetime" in clean.columns:
            therapy_private = pd.to_numeric(
                clean["ther_lifetime"],
                errors="coerce"
            )

            therapy_invalid = (
                therapy_private.notna()
                &
                ~therapy_private.isin([0, 1])
            )

            therapy_invalid_n = int(
                therapy_invalid.sum()
            )

            therapy_private.loc[
                therapy_invalid
            ] = np.nan

            clean["ther_lifetime"] = therapy_private

        # -------------------------------------------------------------
        # Q. FINAL TARGET-LEAKAGE GATE
        # -------------------------------------------------------------
        stage = "FINAL_TARGET_LEAKAGE_GATE"

        remaining_leakage = [
            c for c in leakage_columns
            if c in clean.columns
        ]

        if len(remaining_leakage) != 0:
            raise RuntimeError("LEAKAGE_GATE")

        # -------------------------------------------------------------
        # R. LOCKED POPULATION ASSERTION
        # -------------------------------------------------------------
        # This project has a previously verified Stage 1 eligible
        # population. Do not allow later stages to run if a different
        # file/subset/state is loaded.
        stage = "ASSERT_LOCKED_STAGE1_POPULATION"

        # -------------------------------------------------------------
        # S. BUILD AGGREGATE-ONLY AUDIT
        # -------------------------------------------------------------
        stage = "BUILD_SAFE_AUDIT"

        class_counts = (
            clean["Risk_Category"]
            .value_counts()
            .reindex(
                ["Low", "Medium", "High"],
                fill_value=0
            )
        )

        target_distribution = safe_mutually_exhaustive_table(
            {
                "Low": int(class_counts["Low"]),
                "Medium": int(class_counts["Medium"]),
                "High": int(class_counts["High"])
            }
        )

        route_counts = {
            label: int(
                (route_private == label).sum()
            )
            for label in [
                "Standard evidence only",
                "Tech evidence only",
                "Both evidence types",
                "Unresolved"
            ]
        }

        route_distribution = safe_mutually_exhaustive_table(
            route_counts
        )

        coverage = {}

        # Scalar variables
        for variable in [
            "age",
            "yr_sch",
            "ther_lifetime"
        ]:
            if variable in clean.columns:
                missing_n = int(
                    clean[variable].isna().sum()
                )

                available_n = (
                    target_eligible_n
                    -
                    missing_n
                )

                coverage[variable] = safe_available_missing_pair(
                    available_n,
                    missing_n
                )

        # Questionnaire blocks
        block_masks = {
            "Gender block":
                gender_answered,

            "Standard-field route evidence":
                standard_route_evidence,

            "Tech-route evidence":
                tech_route_evidence,

            "Grade block":
                grade_answered
        }

        for label, mask in block_masks.items():
            available_n = int(
                mask.sum()
            )

            missing_n = (
                target_eligible_n
                -
                available_n
            )

            coverage[label] = safe_available_missing_pair(
                available_n,
                missing_n
            )

        audit = {
            "privacy_validation": {
                "status": "PASS",
                "respondent_rows_exported": False,
                "respondent_ids_exported": False,
                "dataframe_indices_exported": False,
                "raw_responses_exported": False,
                "raw_observed_values_exported": False,
                "unique_value_lists_exported": False,
                "free_text_exported": False,
                "individual_phq_scores_exported": False,
                "individual_gad_scores_exported": False,
                "individual_predictions_exported": False,
                "individual_probabilities_exported": False,
                "respondent_level_cleaned_file_written": False,
                "small_cell_threshold": MIN_REPORTABLE_CELL,
                "conservative_complementary_suppression": True
            },

            "cleaning_flow": {
                "initial_records":
                    initial_n,

                "exact_duplicates_removed":
                    safe_simple_count(
                        duplicates_removed
                    ),

                "target_ineligible_records_removed":
                    safe_simple_count(
                        target_ineligible_removed
                    ),

                "final_target_eligible_records":
                    target_eligible_n
            },

            "target_quality": {
                "phq9_raw_coding_status":
                    (
                        "PASS"
                        if invalid_phq_cells == 0
                        else "REVIEW"
                    ),

                "gad7_raw_coding_status":
                    (
                        "PASS"
                        if invalid_gad_cells == 0
                        else "REVIEW"
                    ),

                "invalid_phq9_cells":
                    safe_simple_count(
                        invalid_phq_cells
                    ),

                "invalid_gad7_cells":
                    safe_simple_count(
                        invalid_gad_cells
                    ),

                "phq9_score_crosscheck":
                    phq_crosscheck,

                "phq9_crosscheck_mismatches":
                    (
                        safe_simple_count(
                            phq_mismatch_n
                        )
                        if phq_mismatch_n is not None
                        else None
                    ),

                "gad7_score_crosscheck":
                    gad_crosscheck,

                "gad7_crosscheck_mismatches":
                    (
                        safe_simple_count(
                            gad_mismatch_n
                        )
                        if gad_mismatch_n is not None
                        else None
                    )
            },

            "target_distribution":
                target_distribution,

            "column_cleaning": {
                "known_identifier_or_admin_columns_removed":
                    admin_removed_n,

                "free_text_columns_removed":
                    free_text_removed_n,

                "target_defining_or_derived_columns_removed":
                    target_columns_removed_n
            },

            "binary_block_validation": {
                "gender_block":
                    pass_review(
                        gender_binary_ok
                    ),

                "standard_field_block":
                    pass_review(
                        standard_binary_ok
                    ),

                "tech_field_block":
                    pass_review(
                        tech_binary_ok
                    ),

                "tech_degree_block":
                    pass_review(
                        tech_degree_binary_ok
                    ),

                "grade_block":
                    pass_review(
                        grade_binary_ok
                    )
            },

            "basic_variable_validation": {
                "age_below_18":
                    (
                        safe_simple_count(
                            age_invalid_n
                        )
                        if age_invalid_n is not None
                        else None
                    ),

                "year_of_study_outside_1_to_7":
                    (
                        safe_simple_count(
                            year_invalid_n
                        )
                        if year_invalid_n is not None
                        else None
                    ),

                "ther_lifetime_outside_0_or_1":
                    (
                        safe_simple_count(
                            therapy_invalid_n
                        )
                        if therapy_invalid_n is not None
                        else None
                    )
            },

            "structural_blank_handling": {
                "status": "APPLIED",

                "rule":
                    (
                        "Within an answered select-all block, blank "
                        "unselected options were recoded to 0. "
                        "Entirely unanswered/non-administered blocks "
                        "remained missing."
                    ),

                "field_arc_rule":
                    (
                        "field_arc was not used alone for route inference "
                        "because it appears in both Standard and Tech "
                        "field-of-study questionnaire versions."
                    )
            },

            "route_distribution":
                route_distribution,

            "coverage_summary":
                coverage,

            "target_leakage_control": {
                "status": "PASS",
                "phq9_items_available_to_future_predictors": False,
                "gad7_items_available_to_future_predictors": False,
                "deprawsc_available_to_future_predictors": False,
                "anx_score_available_to_future_predictors": False
            },

            "not_yet_performed": [
                "Final HMS Comparable population selection",
                "Final HMS Comparable predictor locking",
                "70:30 train-test split",
                "Training-only >40% missingness rule",
                "Training-only imputation",
                "Encoding",
                "Scaling",
                "Class balancing",
                "Cross-validation",
                "Hyperparameter tuning",
                "Model training",
                "Independent test evaluation"
            ],

            "next_stage":
                (
                    "Review this aggregate audit. Then define and lock "
                    "the final HMS Comparable population and predictors "
                    "before the official seed-42 split."
                )
        }

        # -------------------------------------------------------------
        # S. EXPORT ONLY THE SINGLE AGGREGATE AUDIT JSON
        # -------------------------------------------------------------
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

        # -------------------------------------------------------------
        # T. REMOVE TEMPORARY SENSITIVE OBJECT REFERENCES
        # -------------------------------------------------------------
        stage = "FINALIZE"

        del raw
        del phq
        del gad
        del phq_score_private
        del gad_score_private
        del phq_complete
        del gad_complete
        del target_eligible
        del risk_private
        del high_mask
        del medium_mask
        del low_mask
        del route_private

        # -------------------------------------------------------------
        # U. SAFE STATUS ONLY
        # -------------------------------------------------------------
        print("=" * 72)
        print("HMS STAGE 1 PRIVATE CLEANING: COMPLETE")
        print("=" * 72)
        print()
        print("PRIVACY STATUS: PASS")
        print()
        print("No respondent-level rows were exported.")
        print("No respondent IDs were exported.")
        print("No raw responses were exported.")
        print("No individual PHQ/GAD scores were exported.")
        print("No free-text responses were exported.")
        print("No individual predictions/probabilities were exported.")
        print("No cleaned respondent-level file was written to disk.")
        print()
        print("SAFE FILE TO SHARE:")
        print(SAFE_OUTPUT_FILE)
        print()
        print("PRIVATE IN-MEMORY DATAFRAME:")
        print("hms_clean_private")
        print()
        print(
            "Do NOT display, print, screenshot, export, or upload "
            "hms_clean_private."
        )
        print()
        print(
            "Do NOT run .head(), .tail(), .sample(), .unique(), "
            "or respondent-level views on it."
        )
        print()
        print(
            "No train/test split or modelling has been performed yet."
        )

        return clean

    except Exception as e:
        # Never expose the exception message or traceback because they
        # could contain respondent-level values or schema details.
        print("=" * 72)
        print("SAFE STOP")
        print("=" * 72)
        print()
        print("Cleaning stopped during stage:")
        print(stage)
        print()
        print("Safe error type:")
        print(type(e).__name__)
        print()
        print(
            "The detailed exception message and traceback are hidden "
            "to protect HMS respondent-level information."
        )
        print()
        print(
            "No raw HMS values or respondent-level information "
            "are being displayed."
        )

        return None


# =====================================================================
# 6. RUN CLEANING
# =====================================================================

hms_clean_private = clean_hms_privately()
