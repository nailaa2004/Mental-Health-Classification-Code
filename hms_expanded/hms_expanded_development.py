# -*- coding: utf-8 -*-

# NOTE ON STEP NUMBERS
# Some original step numbers are omitted in this copy because preliminary and
# diagnostic cells were left out. Remaining step numbers are kept as in the
# original notebook. This file ends at Step 25A.2 (development and pre-evaluation
# checks). The independent-test evaluation is in the separate script
# HMS_Expanded_One_Run_Final_Evaluation_FIXED.py.
# ============================================================================
# PART 1 — ENVIRONMENT AND STUDY SETUP
# Purpose: Check required Python packages before preparing the experiment.
# ============================================================================
import importlib
required = {"numpy":"numpy", "pandas":"pandas", "scikit-learn":"sklearn", "imbalanced-learn":"imblearn", "matplotlib":"matplotlib"}
missing=[]
for name, module in required.items():
    try:
        m=importlib.import_module(module)
        print(f"{name}: {getattr(m, '__version__','installed')}")
    except ImportError:
        missing.append(name)
if missing:
    print("Packages to install in a new Colab cell: %pip install " + ' '.join(missing))
    raise RuntimeError("Install the missing packages, then rerun this cell")
print("Environment check: PASS")

# ============================================================================
# INITIAL SCAFFOLD AND HELPER FILE GENERATION
# Purpose: Create preliminary helper scripts and a configuration template. This is not the frozen staged modelling workflow used below.
# ============================================================================

from pathlib import Path
Path("hms_expanded.py").write_text('"""HMS Expanded: leakage-aware, reproducible experiment scaffold.\n\nThe module NEVER reads data on import. It expects an authorised prepared table\nwith a validated precomputed risk label, official Comparable split assignments,\nand confirmed candidate predictor columns. No HMS raw records are packaged.\n\nRun `python hms_expanded.py --demo` to validate on synthetic data only.\nRun `python hms_expanded.py --config ... --input ... --output ...` locally only\nwhen access to relevant respondent-level data is explicitly authorised.\n"""\nfrom __future__ import annotations\n\nimport argparse\nimport hashlib\nimport json\nimport platform\nimport warnings\nfrom datetime import datetime, timezone\nfrom pathlib import Path\n\nimport numpy as np\nimport pandas as pd\nfrom imblearn.over_sampling import RandomOverSampler\nfrom imblearn.pipeline import Pipeline\nfrom sklearn.base import BaseEstimator, TransformerMixin, clone\nfrom sklearn.compose import ColumnTransformer\nfrom sklearn.impute import SimpleImputer\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.metrics import (\n    accuracy_score, classification_report, confusion_matrix, f1_score,\n    matthews_corrcoef, recall_score, precision_score, roc_auc_score,\n)\nfrom sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split\nfrom sklearn.naive_bayes import GaussianNB\nfrom sklearn.neighbors import KNeighborsClassifier\nfrom sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier\nfrom sklearn.preprocessing import OneHotEncoder, StandardScaler\nfrom sklearn.svm import SVC\nfrom sklearn.tree import DecisionTreeClassifier\nfrom sklearn.utils.validation import check_is_fitted\nimport sklearn\n\nCLASSES = ["Low", "Medium", "High"]\nLEAKAGE_PATTERNS = ("phq9", "phq_9", "gad7", "gad_7", "depression_total", "anxiety_total")\nNEAR_TARGET_EXCLUDE = {"aca_impa", "percneed"}\n\n\nclass FoldSafeFeatures(BaseEstimator, TransformerMixin):\n    """Fit filtering + encoding only on the current training/CV fold.\n\n    Categorical blanks are NOT automatically changed to zero: `select up to 2`\n    indicator semantics need to be resolved using the authorised HMS codebook\n    before this transformer is used.\n    """\n\n    def __init__(self, numeric_cols: list[str], categorical_cols: list[str],\n                 missingness_limit: float = 0.40, correlation_limit: float = 0.90,\n                 scale: bool = True):\n        self.numeric_cols = numeric_cols\n        self.categorical_cols = categorical_cols\n        self.missingness_limit = missingness_limit\n        self.correlation_limit = correlation_limit\n        self.scale = scale\n\n    def fit(self, X, y=None):\n        X = pd.DataFrame(X).copy()\n        cols = list(self.numeric_cols) + list(self.categorical_cols)\n        missing = sorted(set(cols) - set(X.columns))\n        if missing:\n            raise ValueError(f"Candidate columns absent from input: {missing}")\n        if not 0 <= self.missingness_limit <= 1:\n            raise ValueError("missingness_limit must be in [0, 1]")\n        self.excluded_ = {}\n        retained = []\n        for col in cols:\n            miss = float(X[col].isna().mean())\n            if miss > self.missingness_limit:\n                self.excluded_[col] = f"missingness={miss:.4f} exceeds {self.missingness_limit:.2f}"\n            elif X[col].dropna().nunique() < 2:\n                self.excluded_[col] = "constant / only one observed level in training fold"\n            else:\n                retained.append(col)\n        self.numeric_retained_ = [c for c in self.numeric_cols if c in retained]\n        self.categorical_retained_ = [c for c in self.categorical_cols if c in retained]\n        for col in self.numeric_retained_:\n            numeric = pd.to_numeric(X[col], errors="coerce")\n            if (X[col].notna() & numeric.isna()).any():\n                raise ValueError(f"Non-numeric value in declared numeric column {col}")\n        if len(self.numeric_retained_) >= 2:\n            corr = X[self.numeric_retained_].astype(float).corr().abs()\n            kept = []\n            for col in self.numeric_retained_:\n                duplicate = next((prior for prior in kept if pd.notna(corr.loc[prior, col])\n                                  and corr.loc[prior, col] > self.correlation_limit), None)\n                if duplicate:\n                    self.excluded_[col] = f"training-fold correlation >{self.correlation_limit} with {duplicate}"\n                else:\n                    kept.append(col)\n            self.numeric_retained_ = kept\n        self.retained_ = self.numeric_retained_ + self.categorical_retained_\n        if not self.retained_:\n            raise ValueError("All candidate predictors were excluded during fold-safe screening")\n        trans = []\n        if self.numeric_retained_:\n            numeric_steps = [("impute", SimpleImputer(strategy="median"))]\n            if self.scale:\n                numeric_steps.append(("scale", StandardScaler()))\n            from sklearn.pipeline import Pipeline as SkPipeline\n            trans.append(("numeric", SkPipeline(numeric_steps), self.numeric_retained_))\n        if self.categorical_retained_:\n            from sklearn.pipeline import Pipeline as SkPipeline\n            cat_steps = [("impute", SimpleImputer(strategy="most_frequent")),\n                         ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]\n            trans.append(("categorical", SkPipeline(cat_steps), self.categorical_retained_))\n        self.processor_ = ColumnTransformer(trans, remainder="drop", sparse_threshold=0)\n        prepared = X[self.retained_].copy()\n        for col in self.numeric_retained_:\n            prepared[col] = pd.to_numeric(prepared[col], errors="raise")\n        for col in self.categorical_retained_:\n            prepared[col] = prepared[col].astype("object")\n        self.processor_.fit(prepared, y)\n        return self\n\n    def transform(self, X):\n        check_is_fitted(self, "processor_")\n        X = pd.DataFrame(X).copy()\n        prepared = X[self.retained_].copy()\n        for col in self.numeric_retained_:\n            prepared[col] = pd.to_numeric(prepared[col], errors="raise")\n        for col in self.categorical_retained_:\n            prepared[col] = prepared[col].astype("object")\n        return self.processor_.transform(prepared)\n\n\ndef validate_config(cfg: dict):\n    numeric = cfg.get("numeric_cols", [])\n    categorical = cfg.get("categorical_cols", [])\n    baseline = cfg.get("baseline_cols", [])\n    allcols = numeric + categorical\n    if not allcols or not baseline:\n        raise ValueError("Populate numeric_cols, categorical_cols and baseline_cols from approved 74-variable register")\n    if len(allcols) != len(set(allcols)):\n        raise ValueError("Duplicate predictor names in numeric/categorical register")\n    if not set(baseline).issubset(allcols):\n        raise ValueError("Every baseline predictor must also be an Expanded candidate")\n    if len(baseline) != len(set(baseline)):\n        raise ValueError("Repeated baseline predictor")\n    forbidden = [c for c in allcols if any(tok in c.lower() for tok in LEAKAGE_PATTERNS)\n                 or c.lower() in NEAR_TARGET_EXCLUDE]\n    if forbidden:\n        raise ValueError(f"Target-defining/near-target variables prohibited: {forbidden}")\n    if not cfg.get("demo"):\n        if cfg.get("expected_candidate_count") != len(allcols):\n            raise ValueError("Expected candidate count differs from verified feature register")\n        if cfg.get("expected_baseline_count") != len(baseline):\n            raise ValueError("Expected baseline count differs from verified feature register")\n        if cfg.get("expected_candidate_count") != 74 or cfg.get("expected_baseline_count") != 37:\n            raise ValueError("Primary Expanded/Comparable candidate counts must reconcile to 74/37 before run")\n        if cfg.get("split_col") != "official_split":\n            raise ValueError("Use the audited official_split, not a newly generated random split")\n    if set(allcols) & {cfg.get("target_col"), cfg.get("split_col"), cfg.get("id_col")}:\n        raise ValueError("Target, split, or record-ID column is present as a predictor")\n    return cfg\n\n\ndef validate_authorised_table(df: pd.DataFrame, cfg: dict):\n    required = set(cfg["numeric_cols"] + cfg["categorical_cols"] +\n                   [cfg["target_col"], cfg["split_col"], cfg["id_col"]])\n    missing = required - set(df.columns)\n    if missing:\n        raise ValueError(f"Input misses required columns: {sorted(missing)}")\n    if df[cfg["id_col"]].isna().any() or df[cfg["id_col"]].duplicated().any():\n        raise ValueError("Record ID is missing or duplicated; official paired comparison cannot be assured")\n    if df[cfg["target_col"]].isna().any() or not set(df[cfg["target_col"]]).issubset(CLASSES):\n        raise ValueError("Target must be a complete pre-validated Low/Medium/High label")\n    if set(df[cfg["split_col"]]) != {"development", "test"}:\n        raise ValueError("The original split must contain development and test exclusively")\n    n_dev = int((df[cfg["split_col"]] == "development").sum())\n    n_test = int((df[cfg["split_col"]] == "test").sum())\n    if cfg.get("expected_development_n") is not None and n_dev != cfg["expected_development_n"]:\n        raise ValueError(f"Development count {n_dev} differs from frozen count {cfg[\'expected_development_n\']}")\n    if cfg.get("expected_test_n") is not None and n_test != cfg["expected_test_n"]:\n        raise ValueError(f"Test count {n_test} differs from frozen count {cfg[\'expected_test_n\']}")\n    # The Stage 2E-A fingerprint generation algorithm is not supplied here.\n    # Comparing newly invented hashes with reported prefixes is INVALID.\n    # Verification therefore requires the authorised original audit record.\n    return {"total": len(df), "development": n_dev, "test": n_test,\n            "label_counts_dev": df.loc[df[cfg["split_col"]] == "development",cfg["target_col"]].value_counts().to_dict()}\n\n\ndef make_base_pipeline(name, num, cat, imbalance, cfg, seed=42):\n    cw = "balanced" if imbalance else None\n    scale = name in ("SVM", "KNN", "Logistic Regression")\n    features = FoldSafeFeatures(num, cat, missingness_limit=cfg.get("missingness_limit", .4),\n                                correlation_limit=cfg.get("correlation_limit", .9), scale=scale)\n    models = {\n        "Decision Tree": DecisionTreeClassifier(random_state=seed, class_weight=cw),\n        "SVM": SVC(probability=True, random_state=seed, class_weight=cw),\n        "Gaussian Naive Bayes": GaussianNB(),\n        "Random Forest": RandomForestClassifier(random_state=seed, n_jobs=1, class_weight=cw),\n        "KNN": KNeighborsClassifier(),\n        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=seed, class_weight=cw),\n    }\n    steps = [("features", features)]\n    if imbalance and name in ("KNN", "Gaussian Naive Bayes"):\n        steps.append(("oversample", RandomOverSampler(random_state=seed)))\n    steps.append(("model", models[name]))\n    return Pipeline(steps)\n\n\ndef score_fitted(fitted, x_test, y_test, all_classes=CLASSES):\n    pred = fitted.predict(x_test)\n    metrics = {\n        "macro_f1": float(f1_score(y_test,pred,labels=all_classes,average="macro",zero_division=0)),\n        "accuracy": float(accuracy_score(y_test,pred)),\n        "multiclass_mcc": float(matthews_corrcoef(y_test,pred)),\n        "high_recall": float(recall_score(y_test,pred,labels=["High"],average="macro",zero_division=0)),\n        "high_precision": float(precision_score(y_test,pred,labels=["High"],average="macro",zero_division=0)),\n        "confusion_matrix": confusion_matrix(y_test,pred,labels=all_classes).tolist(),\n        "class_report": classification_report(y_test,pred,labels=all_classes,output_dict=True,zero_division=0),\n    }\n    if hasattr(fitted,"predict_proba"):\n        probs = fitted.predict_proba(x_test)\n        try:\n            metrics["macro_auc_ovr"] = float(roc_auc_score(y_test,probs,multi_class="ovr",average="macro",labels=list(fitted.classes_)))\n        except ValueError:\n            metrics["macro_auc_ovr"] = None\n    return pred, metrics\n\n\ndef run_models(df: pd.DataFrame, cfg: dict, mode="pilot", output=None):\n    cfg = validate_config(cfg)\n    audit = validate_authorised_table(df, cfg)\n    split = df[cfg["split_col"]]\n    X_dev = df.loc[split=="development", cfg["numeric_cols"]+cfg["categorical_cols"]]\n    X_test = df.loc[split=="test", cfg["numeric_cols"]+cfg["categorical_cols"]]\n    y_dev = df.loc[split=="development",cfg["target_col"]]\n    y_test = df.loc[split=="test",cfg["target_col"]]\n    class_ratio = y_dev.value_counts().max()/y_dev.value_counts().min()\n    imbalance = bool(class_ratio>cfg.get("imbalance_trigger",2.0))\n    seed=int(cfg.get("random_seed",42))\n    cv = StratifiedKFold(n_splits=5 if mode=="official" else 3, shuffle=True, random_state=seed)\n    base_names = ["Decision Tree","SVM","Gaussian Naive Bayes","Random Forest","KNN","Logistic Regression"]\n    # Pilot grids are ONLY to test that the pipeline operates. They must NOT\n    # be treated as the sealed Comparable-equivalent official tuning protocol.\n    pilot_grids = {\n        "Decision Tree": {"model__max_depth": [3, 5]},\n        "SVM": {"model__C": [0.1, 1],"model__kernel":["linear"]},\n        "Gaussian Naive Bayes": {"model__var_smoothing":[1e-9]},\n        "Random Forest": {"model__n_estimators": [30],"model__max_depth": [5, None]},\n        "KNN": {"model__n_neighbors": [3, 7]},\n        "Logistic Regression": {"model__C": [0.1, 1]},\n    }\n    official_grids = cfg.get("official_search_grids")\n    if mode=="official" and (not isinstance(official_grids,dict) or set(official_grids)!=set(base_names)):\n        raise ValueError("Official 8-model study requires prior-approved, Comparable-aligned official_search_grids for all six base algorithms")\n    if mode=="official" and not cfg.get("official_methods_frozen",False):\n        raise ValueError("Lock the Expanded method/search grid and secondary-analysis plan before running official holdout")\n    feature_cols = cfg["numeric_cols"]+cfg["categorical_cols"]\n    fitted = {}\n    development_log = {}\n    for name in base_names:\n        pipe = make_base_pipeline(name,cfg["numeric_cols"],cfg["categorical_cols"],imbalance,cfg,seed)\n        grid = official_grids[name] if mode=="official" else pilot_grids[name]\n        search=GridSearchCV(pipe,grid,cv=cv,scoring="f1_macro",refit=True,n_jobs=1,error_score="raise")\n        search.fit(X_dev,y_dev)\n        fitted[name] = search.best_estimator_\n        development_log[name] = {"cv_best_macro_f1":float(search.best_score_),\n                                 "best_parameters": search.best_params_,\n                                 "retained_predictors_on_full_dev": search.best_estimator_.named_steps["features"].retained_,\n                                 "excluded_predictors_on_full_dev":search.best_estimator_.named_steps["features"].excluded_}\n    # Ensembles use development-tuned base estimators. Their internal CV creates\n    # out-of-fold probabilities for the meta-learner and uses NO passthrough.\n    bases=[("lr", clone(fitted["Logistic Regression"])),\n           ("rf",clone(fitted["Random Forest"])),\n           ("svm",clone(fitted["SVM"]))]\n    voting=VotingClassifier(estimators=bases,voting="soft",weights=[1,1,1],n_jobs=1)\n    stacking=StackingClassifier(estimators=bases,final_estimator=LogisticRegression(max_iter=1000,random_state=seed),\n                                cv=cv,stack_method="predict_proba",passthrough=False,n_jobs=1)\n    voting.fit(X_dev,y_dev)\n    stacking.fit(X_dev,y_dev)\n    fitted["Soft Voting"] = voting\n    fitted["Stacking"] = stacking\n    if mode=="pilot":\n        # PILOT must never write or expose official holdout predictions.\n        return {"mode":"pilot_development_only", "audit":audit,\n                "development_cv":development_log, "imbalance":imbalance,\n                "NOTICE":"No HMS test set scored or used. Pilot results are NOT official findings."}\n    results={}\n    predictions={"record_id":df.loc[split=="test",cfg["id_col"]].astype(str).tolist(),\n                 "true_class": y_test.tolist()}\n    for name,est in fitted.items():\n        pred,metrics=score_fitted(est,X_test,y_test)\n        results[name]=metrics\n        predictions["pred__"+name.replace(" ","_")]=pred.tolist()\n    scores=sorted([{"model":name,"macro_f1":m["macro_f1"],"high_recall":m["high_recall"]}\n                   for name,m in results.items()],key=lambda a:a["macro_f1"],reverse=True)\n    output=Path(output)\n    output.mkdir(parents=True,exist_ok=True)\n    metadata={"utc_time":datetime.now(timezone.utc).isoformat(),"python":platform.python_version(),\n              "scikit_learn":sklearn.__version__,"source_contract":audit,\n              "experimental_mode":"official","primary_metric":"macro_f1", "class_order":CLASSES,\n              "predictor_candidate_count":len(feature_cols),\n              "comparability_note":"HMS Comparable scores are not recalculated here. Confirm actual ID-level split/population audit before claiming a matched experiment.",\n              "reference_not_external_superiority":"Within-wave and within-task comparison only"}\n    (output/"model_metrics.json").write_text(json.dumps(results,indent=2))\n    (output/"development_selection.json").write_text(json.dumps(development_log,indent=2))\n    (output/"run_manifest.json").write_text(json.dumps(metadata,indent=2))\n    pd.DataFrame(predictions).to_csv(output/"test_predictions_FOR_AUTHORISED_USE.csv",index=False)\n    pd.DataFrame(scores).to_csv(output/"model_ranking.csv",index=False)\n    return {"mode":"official","audit":audit,"ranking":scores,"output_dir":str(output)}\n\n\ndef synthetic_demo():\n    rng=np.random.default_rng(42)\n    n=180\n    df=pd.DataFrame({"row_id":[f"SYNTH{i:04d}" for i in range(n)],\n                     "age":rng.integers(18,32,n),"academic_year":rng.integers(1,5,n),\n                     "grade_a":rng.integers(0,2,n),\n                     "therapy_history":rng.choice(["yes","no"],n),\n                     "loneliness_score":rng.normal(10,3,n),\n                     "flourishing_score":rng.normal(30,6,n),\n                     "financial_worry":rng.choice(["low","medium","high"],n)})\n    z=(df["loneliness_score"]-10)/3 -(df["flourishing_score"]-30)/6 + rng.normal(0,1.2,n)\n    df["risk_class"]=np.where(z<-0.65,"Low",np.where(z>0.7,"High","Medium"))\n    ix_dev,ix_test=train_test_split(np.arange(n),test_size=.3,stratify=df["risk_class"],random_state=42)\n    df["official_split"]="development";df.loc[ix_test,"official_split"]="test"\n    cfg={"demo":True,"numeric_cols":["age","academic_year","grade_a","loneliness_score","flourishing_score"],\n         "categorical_cols":["therapy_history","financial_worry"],\n         "baseline_cols":["age","academic_year","grade_a","therapy_history"],\n         "target_col":"risk_class","id_col":"row_id","split_col":"official_split", "random_seed":42}\n    return df,cfg\n\n\ndef main():\n    parser=argparse.ArgumentParser()\n    parser.add_argument("--demo",action="store_true",help="synthetic data validation, no HMS access")\n    parser.add_argument("--config",type=str,help="confirmed predictor and official split manifest")\n    parser.add_argument("--input",type=str,help="authorised prepared respondent-level CSV (not included)")\n    parser.add_argument("--output",type=str,default="official_expanded_results")\n    parser.add_argument("--mode",choices=["pilot","official"],default="pilot")\n    args=parser.parse_args()\n    if args.demo:\n        df,cfg=synthetic_demo()\n        r=run_models(df,cfg,mode="pilot")\n        print("SYNTHETIC-ONLY PIPELINE TEST: PASS")\n        print("Development CV Macro F1: "+json.dumps({k:round(v["cv_best_macro_f1"],3) for k,v in r["development_cv"].items()},indent=2))\n        print("No HMS data were opened; no test predictions were evaluated.")\n        return\n    if not args.config or not args.input:\n        parser.error("--config and --input required for a real run; code access does not constitute HMS data access consent")\n    cfg=json.loads(Path(args.config).read_text())\n    if not cfg.get("documented_user_authorisation"):\n        raise PermissionError("Explicit permission to use HMS respondent-level material has not been documented")\n    df=pd.read_csv(args.input,low_memory=False)\n    outcome=run_models(df,cfg,mode=args.mode,output=args.output)\n    print(json.dumps(outcome,indent=2,default=str))\n\nif __name__=="__main__":\n    main()\n', encoding="utf-8")
Path("compare_matched_predictions.py").write_text('"""Paired, stratified bootstrap for Comparable vs Expanded, on identical records.\n\nRun locally with AUTHORISED prediction exports only. Importing this module reads no files.\nThe comparable and expanded predictions must already be frozen; never use\nbootstrap results to change predictor selection or tuning.\n"""\nimport argparse\nimport json\nfrom pathlib import Path\nimport numpy as np\nimport pandas as pd\nfrom sklearn.metrics import f1_score, recall_score\n\nCLASSES=["Low","Medium","High"]\n\ndef paired_ci(a,b,baseline_name,expanded_name,n_boot=2000,seed=42):\n    a=a[["record_id","true_class",baseline_name]].rename(columns={baseline_name:"pred_baseline"})\n    b=b[["record_id","true_class",expanded_name]].rename(columns={expanded_name:"pred_expanded"})\n    for title,df in [("Comparable",a),("Expanded",b)]:\n        if df.record_id.isna().any() or df.record_id.duplicated().any():\n            raise ValueError(f"{title}: duplicate or missing IDs")\n        if any(not set(df[c]).issubset(CLASSES) for c in ["true_class","pred_baseline" if title=="Comparable" else "pred_expanded"]):\n            raise ValueError(f"{title}: invalid class strings")\n    merged=a.merge(b,on="record_id",how="outer",validate="one_to_one",indicator=True,suffixes=("_a","_b"))\n    if len(merged)!=len(a) or len(a)!=len(b) or not (merged["_merge"]=="both").all():\n        raise ValueError("Matched population differs; a paired analysis is invalid")\n    if not (merged.true_class_a==merged.true_class_b).all():\n        raise ValueError("Outcome label differs between the two settings for the same student")\n    y=merged.true_class_a.to_numpy(); x0=merged.pred_baseline.to_numpy(); x1=merged.pred_expanded.to_numpy()\n    def metrics(idx):\n        truth=y[idx]\n        return (f1_score(truth,x1[idx],labels=CLASSES,average="macro",zero_division=0) -\n                f1_score(truth,x0[idx],labels=CLASSES,average="macro",zero_division=0),\n                recall_score(truth,x1[idx],labels=["High"],average="macro",zero_division=0) -\n                recall_score(truth,x0[idx],labels=["High"],average="macro",zero_division=0))\n    all_idx=np.arange(len(y)); observed=metrics(all_idx)\n    groups=[all_idx[y==v] for v in CLASSES]\n    rng=np.random.default_rng(seed)\n    boot=np.array([metrics(np.concatenate([rng.choice(g,size=len(g),replace=True) for g in groups]))\n                   for _ in range(n_boot)],dtype=float)\n    labels=["macro_f1_difference_expanded_minus_comparable","high_recall_difference_expanded_minus_comparable"]\n    return {"matched_students":len(y),"stratified_paired_bootstrap_resamples":n_boot,\n            "ci_type":"95% percentile paired bootstrap, stratified by observed risk class",\n            "comparison_note":"Uncertainty describes the fixed test population and predictions; does not account for the uncertainty of refitting/tuning or establish temporal generalisation.",\n            "results":{k:{"observed":float(observed[i]),"ci_95":[float(q) for q in np.quantile(boot[:,i],[.025,.975])]}\n                       for i,k in enumerate(labels)}}\n\ndef main():\n    p=argparse.ArgumentParser()\n    p.add_argument("--comparable",required=True)\n    p.add_argument("--expanded",required=True)\n    p.add_argument("--comparable-pred",required=True)\n    p.add_argument("--expanded-pred",required=True)\n    p.add_argument("--bootstrap",type=int,default=2000)\n    p.add_argument("--output",default="paired_differences.json")\n    args=p.parse_args()\n    if args.bootstrap < 200:\n        raise ValueError("Use at least 200 resamples for the real analysis; 2000 preferred")\n    a=pd.read_csv(args.comparable,dtype={"record_id":"string"})\n    b=pd.read_csv(args.expanded,dtype={"record_id":"string"})\n    r=paired_ci(a,b,args.comparable_pred,args.expanded_pred,args.bootstrap)\n    Path(args.output).write_text(json.dumps(r,indent=2))\n    print(json.dumps(r,indent=2))\n\nif __name__=="__main__":\n    main()\n', encoding="utf-8")
Path("config_hms_expanded_TEMPLATE.json").write_text('{\n  "documented_user_authorisation": false,\n  "id_col": "record_id",\n  "target_col": "risk_class",\n  "split_col": "official_split",\n  "numeric_cols": [],\n  "categorical_cols": [],\n  "baseline_cols": [],\n  "expected_candidate_count": 74,\n  "expected_baseline_count": 37,\n  "expected_development_n": 48878,\n  "expected_test_n": 20948,\n  "missingness_limit": 0.4,\n  "correlation_limit": 0.9,\n  "imbalance_trigger": 2.0,\n  "random_seed": 42,\n  "official_methods_frozen": false,\n  "official_search_grids": {\n    "Decision Tree": {},\n    "SVM": {},\n    "Gaussian Naive Bayes": {},\n    "Random Forest": {},\n    "KNN": {},\n    "Logistic Regression": {}\n  },\n  "audit_manifest": "hms_expanded_stage2ea_feature_audit.json",\n  "authorised_provenance_notes": "Stage 2E-A reported identical 69826 population and 48878/20948 split; original audit still must be checked under renewed permission. Final housing_worry addition requires renewed audit. Never infer how fingerprints were computed."\n}\n', encoding="utf-8")
print("Code files created:")
for p in ["hms_expanded.py", "compare_matched_predictions.py", "config_hms_expanded_TEMPLATE.json"]:
    print("-",p,Path(p).stat().st_size,"bytes")

# ============================================================================
# STEP 1 — INITIAL CONFIGURATION AND REGISTER UPLOAD
# Purpose: Display template settings and upload the private predictor register to the Colab session.
# ============================================================================
import json
from pathlib import Path

cfg = json.loads(
    Path("config_hms_expanded_TEMPLATE.json").read_text()
)

print("Expanded candidates:",
      len(cfg["numeric_cols"]) + len(cfg["categorical_cols"]))

print("Comparable predictors:",
      len(cfg["baseline_cols"]))

print("Methods frozen:", cfg["official_methods_frozen"])

from google.colab import files

uploaded = files.upload()

for filename in uploaded:
    print("Uploaded register:", filename)

# ============================================================================
# STEP 2 — BUILD THE DRAFT PREDICTOR CONFIGURATION
# Purpose: Validate the 74 Expanded / 37 Comparable predictor register and save a draft configuration.
# ============================================================================
import pandas as pd
import json
from pathlib import Path
from hms_expanded import validate_config

# 1. Load the predictor register
register = pd.read_csv(
    "HMS_Expanded_Predictor_Register_82_Rows_v1.csv",
    encoding="utf-8-sig",
    keep_default_na=False
)

# 2. Separate primary and Comparable predictors
primary = register[
    register["selection_status"] == "primary"
]

comparable = primary[
    primary["is_comparable_baseline"] == "yes"
]

# 3. Identify numerical and categorical predictors
numeric = primary.loc[
    primary["proposed_processing_type"] == "numeric",
    "variable"
].tolist()

categorical = primary.loc[
    primary["proposed_processing_type"] == "categorical",
    "variable"
].tolist()

# 4. Validate the register
assert register["variable"].is_unique
assert len(register) == 82
assert len(primary) == 74
assert len(comparable) == 37
assert len(numeric) + len(categorical) == 74
assert set(comparable["variable"]).issubset(
    set(primary["variable"])
)

# 5. Populate the existing configuration
cfg = json.loads(
    Path("config_hms_expanded_TEMPLATE.json").read_text()
)

cfg["numeric_cols"] = numeric
cfg["categorical_cols"] = categorical
cfg["baseline_cols"] = comparable["variable"].tolist()

# Keep official modelling disabled
cfg["official_methods_frozen"] = False
cfg["documented_user_authorisation"] = False

validate_config(cfg)

# 6. Save a new draft configuration
output_file = "config_hms_expanded_REGISTER_DRAFT.json"

Path(output_file).write_text(
    json.dumps(cfg, indent=2),
    encoding="utf-8"
)

# 7. Display the results
print("Register entries:", len(register))
print("Expanded candidates:", len(primary))
print("Comparable predictors:", len(comparable))
print("Numerical predictors:", len(numeric))
print("Categorical predictors:", len(categorical))
print("Methods frozen:", cfg["official_methods_frozen"])
print("Configuration saved:", output_file)
print("REGISTER CONFIGURATION CHECK PASSED")


# ============================================================================
# STEP 4 — PRE-FREEZE MODEL SEARCH SPACES
# Purpose: Record candidate hyperparameter grids and prepare a codebook-verification worksheet.
# ============================================================================
import json
import pandas as pd
from pathlib import Path
from math import prod

config_path = Path("config_hms_expanded_REGISTER_DRAFT.json")

cfg = json.loads(config_path.read_text())

register = pd.read_csv(
    "HMS_Expanded_Predictor_Register_82_Rows_v1.csv",
    keep_default_na=False
)

# Planned hyperparameter grids from CP1 Table 3.6
proposed_grids = {
    "Decision Tree": {
        "model__max_depth": [None, 3, 5, 10],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4]
    },
    "SVM": {
        "model__kernel": ["linear", "rbf"],
        "model__C": [0.1, 1, 10],
        "model__gamma": ["scale", "auto"]
    },
    "Gaussian Naive Bayes": {
        "model__var_smoothing": [1e-11, 1e-9, 1e-7]
    },
    "Random Forest": {
        "model__n_estimators": [100, 300, 500],
        "model__max_depth": [None, 10, 20],
        "model__min_samples_split": [2, 5]
    },
    "KNN": {
        "model__n_neighbors": [3, 5, 7, 11],
        "model__weights": ["uniform", "distance"],
        "model__metric": ["euclidean", "manhattan"]
    },
    "Logistic Regression": {
        "model__C": [0.1, 1, 10],
        "model__solver": ["lbfgs"],
        "model__max_iter": [1000]
    }
}

cfg["official_search_grids"] = proposed_grids

# Important: these are still draft configurations
cfg["official_methods_frozen"] = False
cfg["documented_user_authorisation"] = False

new_path = Path("config_hms_expanded_PREFREEZE.json")
new_path.write_text(json.dumps(cfg, indent=2))

# Create a checklist for verifying variable coding
primary = register[
    register["selection_status"] == "primary"
].copy()

review = primary[
    ["variable", "domain", "proposed_processing_type"]
].copy()

review["verified_processing_type"] = ""
review["codebook_coding_rule"] = ""
review["codebook_reference"] = ""
review["verification_notes"] = ""
review["verified"] = "no"

review.to_csv(
    "HMS_Expanded_Codebook_Review.csv",
    index=False
)

print("=== STEP 4 RESULTS ===")
print("Primary candidates:", len(primary))
print("Proposed model grids:", len(proposed_grids))

total = 0
for model, grid in proposed_grids.items():
    combinations = prod(len(v) for v in grid.values())
    total += combinations
    print(model, ":", combinations, "configurations")

print("Total base-model configurations:", total)
print("Official grids populated:",
      all(bool(g) for g in proposed_grids.values()))
print("Codebook review rows:", len(review))
print("Methods frozen:", cfg["official_methods_frozen"])
print("STEP 4 COMPLETED — NOT YET FROZEN")


# ============================================================================
# STEP 5A — CODEBOOK UPLOAD
# Purpose: Request the authorised codebook needed to verify predictor definitions.
# ============================================================================
from google.colab import files
from pathlib import Path

print("Upload the HMS 2024–2025 codebook.")
print("Accepted formats: PDF, CSV, XLSX")

uploaded = files.upload()

for filename in uploaded:
    path = Path(filename)
    print("Uploaded:", path.name)
    print("File type:", path.suffix.lower())
    print("File available:", path.exists())

print("STEP 5A COMPLETE")

# ============================================================================
# STEP 5B — CODEBOOK VARIABLE-NAME MATCHING
# Purpose: Locate registered predictor names in codebook text and save a preliminary matching report.
# ============================================================================
# Commented out IPython magic to ensure Python compatibility.

# %pip -q install pymupdf

import fitz
import pandas as pd
import re
from pathlib import Path

# 1. Locate the codebook uploaded to Colab
pdf_path = Path(
    "Final 2024-25 Codebook (Student)(1).pdf"
)

assert pdf_path.exists(), "Codebook PDF not found."

# 2. Load our predictor register
register = pd.read_csv(
    "HMS_Expanded_Predictor_Register_82_Rows_v1.csv",
    keep_default_na=False
)

# 3. Extract codebook text, retaining page numbers
doc = fitz.open(str(pdf_path))

pages = [
    (page_num + 1, page.get_text("text"))
    for page_num, page in enumerate(doc)
]

assert any(text.strip() for _, text in pages), (
    "No selectable text found in the PDF."
)

# 4. Find exact variable-name occurrences
results = []

for _, row in register.iterrows():
    variable = str(row["variable"]).strip()

    pattern = re.compile(
        r"(?<![A-Za-z0-9_])" +
        re.escape(variable) +
        r"(?![A-Za-z0-9_])",
        flags=re.IGNORECASE
    )

    matches = []

    for page_num, page_text in pages:
        match = pattern.search(page_text)

        if match:
            start = max(0, match.start() - 100)
            end = min(
                len(page_text),
                match.end() + 200
            )

            context = " ".join(
                page_text[start:end].split()
            )

            matches.append((page_num, context))

    results.append({
        "variable": variable,
        "selection_status": row["selection_status"],
        "proposed_type":
            row["proposed_processing_type"],
        "name_found": len(matches) > 0,
        "pages_found": ", ".join(
            str(m[0]) for m in matches[:10]
        ),
        "first_context":
            matches[0][1] if matches else "",
        "definition_verified": "no"
    })

# 5. Save the initial matching report
review = pd.DataFrame(results)

review.to_csv(
    "HMS_Codebook_Matching_Report.csv",
    index=False
)

# 6. Display results
primary = review[
    review["selection_status"] == "primary"
]

print("=== STEP 5B RESULTS ===")
print("Codebook pages:", len(pages))
print("Total variables checked:", len(review))
print("Primary predictors checked:", len(primary))

print(
    "Primary names found:",
    int(primary["name_found"].sum())
)

print(
    "Primary names not found:",
    int((~primary["name_found"]).sum())
)

print("\n=== UNMATCHED PRIMARY NAMES ===")

unmatched = primary.loc[
    ~primary["name_found"], "variable"
].tolist()

print(unmatched if unmatched else "None")

print("\n=== IMPORTANT VARIABLE MATCHES ===")

important = [
    "age", "lonesc", "flourish",
    "housing_worry", "ther_lifetime",
    "gr_A"
]

print(
    review.loc[
        review["variable"].isin(important),
        ["variable", "name_found", "pages_found"]
    ].to_string(index=False)
)

print("\nSaved: HMS_Codebook_Matching_Report.csv")
print("STEP 5B COMPLETED — DEFINITIONS NOT YET VERIFIED")

# ============================================================================
# STEP 5C — EXTRACT CANDIDATE CODEBOOK DEFINITIONS
# Purpose: Capture surrounding codebook passages for manual review; extraction alone does not prove correct coding.
# ============================================================================
import pymupdf
import pandas as pd
import re
from pathlib import Path
from google.colab import files

pdf = pymupdf.open(
    "Final 2024-25 Codebook (Student) (1).pdf"
)

register = pd.read_csv(
    "HMS_Expanded_Predictor_Register_82_Rows_v1.csv",
    keep_default_na=False
)

primary = register[
    register["selection_status"] == "primary"
].copy()

page_lines = [
    page.get_text("text", sort=True).splitlines()
    for page in pdf
]

records = []

for _, row in primary.iterrows():
    variable = row["variable"]

    pattern = re.compile(
        r"(?<![A-Za-z0-9_])" +
        re.escape(variable) +
        r"(?![A-Za-z0-9_])",
        re.IGNORECASE
    )

    matches = []

    for page_num, lines in enumerate(page_lines, 1):
        for i, line in enumerate(lines):
            if pattern.search(line):
                start = max(0, i - 8)
                end = min(len(lines), i + 18)

                context = "\n".join(lines[start:end])

                # Prefer definition-like entries
                score = 0
                if line.strip().lower() == variable.lower():
                    score += 100
                elif line.strip().lower().startswith(
                    variable.lower()
                ):
                    score += 50

                score += min(len(context), 1000) / 1000

                matches.append(
                    (score, page_num, context)
                )

    matches.sort(reverse=True)

    best = matches[0] if matches else (0, "", "")

    records.append({
        "variable": variable,
        "domain": row["domain"],
        "proposed_type":
            row["proposed_processing_type"],
        "codebook_page": best[1],
        "codebook_excerpt": best[2],
        "verified_type": "",
        "coding_decision": "",
        "review_status": "PENDING"
    })

review = pd.DataFrame(records)

output = "HMS_Expanded_Codebook_Definitions_74.csv"

review.to_csv(
    output,
    index=False,
    encoding="utf-8-sig"
)

print("=== STEP 5C RESULTS ===")
print("Primary predictors:", len(review))
print("Definitions extracted:",
      review["codebook_excerpt"].ne("").sum())
print("Manual verification completed: 0")
print("File created:", output)

files.download(output)


# ============================================================================
# STEP 5D — TARGETED CODEBOOK LOOKUPS
# Purpose: Inspect codebook descriptions for selected fields that require extra clarification.
# ============================================================================
import pymupdf
import re

doc = pymupdf.open(
    "Final 2024-25 Codebook (Student) (1).pdf"
)

for variable in ["international", "enroll"]:
    print(f"\n=== {variable.upper()} ===")
    matches = []

    pattern = re.compile(
        r"(?<![A-Za-z0-9_])" +
        re.escape(variable) +
        r"(?![A-Za-z0-9_])",
        re.IGNORECASE
    )

    for page_number, page in enumerate(doc, 1):
        lines = page.get_text(
            "text", sort=True
        ).splitlines()

        for i, line in enumerate(lines):
            if pattern.search(line):
                matches.append((
                    page_number,
                    " | ".join(
                        lines[max(0, i-1):i+2]
                    )[:400]
                ))

    print("Occurrences:", len(matches))

    for page_number, context in matches[:12]:
        print(f"Page {page_number}: {context}")

# ============================================================================
# STEP 5E — STRICT CODEBOOK ANCHOR CHECK
# Purpose: Find question-number anchors and list predictors requiring alternative verification.
# ============================================================================
import pymupdf
import pandas as pd
import re

doc = pymupdf.open(
    "Final 2024-25 Codebook (Student) (1).pdf"
)

register = pd.read_csv(
    "HMS_Expanded_Predictor_Register_82_Rows_v1.csv",
    keep_default_na=False
)

primary = register[
    register["selection_status"] == "primary"
]

pages = [
    page.get_text("text", sort=True)
    for page in doc
]

results = []

for variable in primary["variable"]:
    pattern = re.compile(
        r"(?<![A-Za-z0-9_])" +
        re.escape(variable) +
        r"\s*\(Q\d+[^)]{0,35}\)",
        re.IGNORECASE
    )

    matching_pages = [
        i + 1
        for i, text in enumerate(pages)
        if pattern.search(text)
    ]

    results.append({
        "variable": variable,
        "exact_question_anchor_found":
            bool(matching_pages),
        "codebook_pages":
            ", ".join(map(str, matching_pages))
    })

audit = pd.DataFrame(results)

audit.to_csv(
    "HMS_Expanded_Strict_Codebook_Audit.csv",
    index=False
)

print("=== STEP 5E RESULTS ===")
print("Primary candidates:", len(audit))

print(
    "Exact question anchors found:",
    audit["exact_question_anchor_found"].sum()
)

unmatched = audit.loc[
    ~audit["exact_question_anchor_found"],
    "variable"
].tolist()

print("\nVariables requiring alternative verification:")
print(unmatched if unmatched else "None")

print("\nMethods frozen: False")
print("STEP 5E COMPLETE")


# ============================================================================
# STEP 6A — HISTORICAL PROTOCOL FILE DISCOVERY
# Purpose: Check whether Comparable reference files and the pre-freeze configuration are present.
# ============================================================================
from pathlib import Path

print("=== COMPARABLE PROTOCOL FILE CHECK ===")

keywords = [
    "comparable",
    "pretest",
    "freeze",
    "protocol",
    "method"
]

files_found = []

for path in Path("/content").iterdir():
    if path.is_file():
        name = path.name.lower()

        if any(word in name for word in keywords):
            files_found.append(path.name)

if files_found:
    for filename in sorted(files_found):
        print(filename)
else:
    print("No Comparable protocol files found.")

print("\n=== EXPANDED CONFIGURATION ===")

print(
    "Expanded prefreeze config:",
    Path(
        "/content/config_hms_expanded_PREFREEZE.json"
    ).exists()
)

print("STEP 6A COMPLETE")

# ============================================================================
# STEP 6B — COMPARE PLANNED GRIDS WITH HISTORICAL SETTINGS
# Purpose: Document how proposed search spaces relate to previously recorded Comparable selections.
# ============================================================================
import json
from pathlib import Path

cfg = json.loads(
    Path("config_hms_expanded_PREFREEZE.json").read_text()
)

# Recorded from the completed HMS Comparable experiment.
# This is a reference, not a replacement for the original freeze JSON.

historical_models = {
    "Decision Tree": {
        "max_depth": 10,
        "min_samples_split": 2,
        "min_samples_leaf": 4
    },
    "SVM": {
        "kernel": "rbf",
        "C": 1.0,
        "gamma": "scale"
    },
    "Gaussian Naive Bayes": {
        "var_smoothing": 1e-11
    },
    "Random Forest": {
        "n_estimators": 500,
        "max_depth": 20,
        "min_samples_split": 5
    },
    "KNN": {
        "n_neighbors": 11,
        "weights": "uniform",
        "metric": "euclidean",
        "algorithm": "kd_tree"
    },
    "Logistic Regression": {
        "C": 1.0
    }
}

print("=== STEP 6B: METHOD RECONCILIATION ===")

issues = []

for model, parameters in historical_models.items():
    grid = cfg["official_search_grids"][model]
    print("\n" + model)

    for parameter, value in parameters.items():
        grid_key = "model__" + parameter

        if grid_key not in grid:
            result = "NOT IN PLANNED GRID"
            issues.append((model, parameter, result))
        elif value not in grid[grid_key]:
            result = "OUTSIDE PLANNED VALUES"
            issues.append((model, parameter, result))
        else:
            result = "MATCH"

        print(f"  {parameter}: {value} -> {result}")

reference = {
    "source": "HMS_Comparable_Analysis_Complete_Record.docx",
    "status": "HISTORICAL REFERENCE",
    "independent_freeze_json_verified_here": False,
    "development_n": 48878,
    "test_n": 20948,
    "cv_folds": 5,
    "random_state": 42,
    "primary_metric": "macro_f1",
    "selected_models": historical_models,
    "reconciliation_issues": issues
}

Path("HMS_Comparable_Methods_Reference.json").write_text(
    json.dumps(reference, indent=2)
)

print("\n=== SUMMARY ===")
print("Models compared:", len(historical_models))
print("Items requiring reconciliation:", len(issues))
print("Issues:", issues)
print("Expanded methodology frozen:",
      cfg["official_methods_frozen"])
print("STEP 6B COMPLETE")

# ============================================================================
# STEP 7 — REVIEW CRITICAL PREDICTOR DEFINITIONS
# Purpose: Display codebook notes for variables with important coding or interpretation considerations.
# ============================================================================

import pandas as pd
from pathlib import Path

path = Path("HMS_Expanded_Codebook_Definitions_74.csv")

assert path.exists(), "Codebook definitions file is missing."

definitions = pd.read_csv(path, keep_default_na=False)

important_variables = [
    "ther_lifetime",
    "housing_worry",
    "gr_A",
    "lonesc",
    "flourish",
    "inst_size",
    "living_sit",
    "pellgrant"
]

print("=== STEP 7: CRITICAL CODING REVIEW ===")

for variable in important_variables:
    match = definitions[
        definitions["variable"] == variable
    ]

    print(f"\n--- {variable} ---")

    if match.empty:
        print("NOT FOUND")
        continue

    row = match.iloc[0]

    print("Codebook page:", row["codebook_page"])
    print("Proposed type:", row["proposed_type"])
    print("Codebook excerpt:")
    print(str(row["codebook_excerpt"])[:650])

print("\nSTEP 7 REVIEW COMPLETE")

# ============================================================================
# STEP 7B — VISUAL CODEBOOK VERIFICATION
# Purpose: Render selected codebook page regions for manual confirmation of coding rules.
# ============================================================================
import pymupdf
from IPython.display import display, Image

pdf = pymupdf.open(
    "Final 2024-25 Codebook (Student) (1).pdf"
)

targets = {
    "ther_lifetime": 29,
    "housing_worry": 7,
    "gr_A": 10,
    "pellgrant": 8
}

print("=== STEP 7B: CODEBOOK VISUAL REVIEW ===")

for variable, page_number in targets.items():
    page = pdf[page_number - 1]
    matches = page.search_for(variable)

    print(f"\n{variable} — Page {page_number}")

    if not matches:
        print("Exact field not located on expected page.")
        continue

    rect = matches[0]

    # Crop across the entire table width to preserve
    # variable name, question, coding and notes.
    crop = pymupdf.Rect(
        0,
        max(0, rect.y0 - 85),
        page.rect.width,
        min(page.rect.height, rect.y1 + 110)
    )

    pix = page.get_pixmap(
        matrix=pymupdf.Matrix(1.8, 1.8),
        clip=crop,
        alpha=False
    )

    display(Image(data=pix.tobytes("png")))

print("\nSTEP 7B COMPLETE")

# ============================================================================
# STEP 7C — RECORD VERIFIED AND PENDING CODING DECISIONS
# Purpose: Save source-referenced decisions without changing any frozen Comparable outcomes.
# ============================================================================
import json
from pathlib import Path

decisions = {
    "gr_A": {
        "codebook_page": 10,
        "question": "Q2.21.0",
        "type": "binary selection indicator",
        "rule": "Select up to two grade categories",
        "important_note": (
            "Not administered to Tech School students. "
            "Distinguish unselected from not administered."
        ),
        "status": "DEFINITION_VERIFIED"
    },

    "pellgrant": {
        "codebook_page": 8,
        "type": "nominal categorical",
        "codes": {
            "0": "No",
            "1": "Yes",
            "2": "Don't know"
        },
        "status": "DEFINITION_VERIFIED"
    },

    "housing_worry": {
        "codebook_page": 7,
        "question": "Q2.46",
        "type": "ordinal categorical",
        "codes": {
            "1": "Never true",
            "2": "Sometimes true",
            "3": "Often true"
        },
        "important_note": (
            "Not administered when Financial Stress "
            "module is selected. Verify training-set "
            "coverage before retaining."
        ),
        "status": "DEFINITION_VERIFIED_COVERAGE_PENDING"
    },

    "ther_lifetime": {
        "codebook_page": 29,
        "type": "binary derived variable",
        "documented_positive_rule": "ther_ever > 2",
        "important_note": (
            "This appears to exclude students who "
            "received therapy only before college. "
            "Verify derivation without modifying "
            "frozen Comparable results."
        ),
        "status": "DERIVATION_REVIEW_REQUIRED"
    }
}

filename = "HMS_Expanded_Codebook_Decisions_v1.json"

Path(filename).write_text(
    json.dumps(decisions, indent=2),
    encoding="utf-8"
)

print("=== STEP 7C RESULTS ===")
print("Coding decisions recorded:", len(decisions))
print("File saved:", filename)

for variable, details in decisions.items():
    print(variable, ":", details["status"])

print("Official methodology frozen: False")
print("STEP 7C COMPLETE")


# ============================================================================
# STEP 8 — INSPECT THE PRIOR FEATURE-AUDIT STRUCTURE
# Purpose: Review historical audit fields to establish the original cohort and predictor-selection context.
# ============================================================================
import json
from pathlib import Path

audit_path = Path(
    "hms_expanded_stage2ea_feature_audit.json"
)

assert audit_path.exists(), "Historical audit file not found."

audit = json.loads(
    audit_path.read_text(encoding="utf-8")
)

print("=== STEP 8: HISTORICAL AUDIT STRUCTURE ===")

sections = [
    "population",
    "split",
    "candidate_features",
    "retained_features",
    "excluded_features",
    "select_all_recoding",
    "audit_lock"
]

for section_name in sections:
    section = audit.get(section_name)

    print(f"\n--- {section_name} ---")

    if isinstance(section, dict):
        print("Available fields:", list(section.keys()))

        for key, value in section.items():
            if isinstance(value, bool):
                print(f"  {key}: {value}")

            elif isinstance(value, (int, float)):
                print(f"  {key}: {value}")

            elif isinstance(value, str):
                if "hash" in key.lower() or "fingerprint" in key.lower():
                    print(f"  {key}: {value[:12]}...")
                elif len(value) <= 100:
                    print(f"  {key}: {value}")
                else:
                    print(f"  {key}: [long text omitted]")

            elif isinstance(value, (list, dict)):
                print(
                    f"  {key}: {type(value).__name__}, "
                    f"{len(value)} entries"
                )

    elif isinstance(section, list):
        print("Entries:", len(section))

    elif section is None:
        print("Section not available")

    else:
        print("Value type:", type(section).__name__)

print("\n=== CURRENT EXPANDED DESIGN ===")
print("Comparable predictors: 37")
print("Expanded candidates: 74")
print("Historical split matched:",
      audit.get("split", {}).get(
          "matches_official_comparable_split",
          "UNKNOWN"
      ))

print("\nOfficial methodology frozen: False")
print("STEP 8 COMPLETE")


# ============================================================================
# STEP 9 — RECONCILE CURRENT AND HISTORICAL PREDICTORS
# Purpose: Compare the primary register against previously retained and excluded features.
# ===========================================================================
import json
import pandas as pd
from pathlib import Path

audit = json.loads(
    Path("hms_expanded_stage2ea_feature_audit.json")
    .read_text(encoding="utf-8")
)

register = pd.read_csv(
    "HMS_Expanded_Predictor_Register_82_Rows_v1.csv",
    keep_default_na=False
)

# Safely read predictor names from audit entries
def extract_names(items):
    names = []
    unresolved = 0

    for item in items:
        if isinstance(item, str):
            names.append(item.strip())

        elif isinstance(item, dict):
            name = next(
                (
                    item[k]
                    for k in [
                        "variable", "feature",
                        "predictor", "column", "name"
                    ]
                    if isinstance(item.get(k), str)
                ),
                None
            )
            if name:
                names.append(name.strip())
            else:
                unresolved += 1
        else:
            unresolved += 1

    return set(names), unresolved

historical, unparsed_retained = extract_names(
    audit["retained_features"]["retained_predictors"]
)

missing_exclusions, unparsed_excluded = extract_names(
    audit["excluded_features"][
        "over_40pct_missing_development"
    ]
)

current_primary = set(
    register.loc[
        register["selection_status"] == "primary",
        "variable"
    ]
)

current_nonprimary = set(
    register.loc[
        register["selection_status"] != "primary",
        "variable"
    ]
)

print("=== STEP 9: FEATURE RECONCILIATION ===")

print("Historical retained:", len(historical))
print("Current primary:", len(current_primary))
print("Current non-primary:", len(current_nonprimary))

print("\nCURRENT PRIMARY NOT IN HISTORICAL RETAINED:")
print(sorted(current_primary - historical))

print("\nHISTORICAL RETAINED NOT IN CURRENT PRIMARY:")
print(sorted(historical - current_primary))

print("\nHISTORICAL MISSINGNESS EXCLUSIONS:")
print(sorted(missing_exclusions))

print("\nHISTORICAL RETAINED NOW NON-PRIMARY:")
print(sorted(historical & current_nonprimary))

print("\nHOUSING WORRY:")
print("Current primary:",
      "housing_worry" in current_primary)
print("Historical retained:",
      "housing_worry" in historical)

print("\nAUDIT COUNT CHECK:")
old_candidates = audit[
    "candidate_features"
]["candidate_total"]

old_retained = audit[
    "retained_features"
]["retained_total"]

print("Historical candidates:", old_candidates)
print("Historical retained:", old_retained)
print("Historical missingness exclusions:",
      len(missing_exclusions))
print("Unexplained count difference:",
      old_candidates
      - len(missing_exclusions)
      - old_retained)

print("\nUnparsed audit entries:",
      unparsed_retained + unparsed_excluded)

print("\nSTEP 9 COMPLETE — NO MODEL TRAINING")

# ============================================================================
# STEP 10 — DOCUMENT THE PRE-MODELLING FEATURE CHANGES
# Purpose: Create a change log for additions, exclusions and unresolved historical accounting.
# ============================================================================
import json
import pandas as pd
from pathlib import Path
from datetime import date

audit = json.loads(
    Path("hms_expanded_stage2ea_feature_audit.json").read_text()
)

register = pd.read_csv(
    "HMS_Expanded_Predictor_Register_82_Rows_v1.csv",
    keep_default_na=False
)

primary = register[
    register["selection_status"] == "primary"
]["variable"].tolist()

nonprimary = register[
    register["selection_status"] != "primary"
]

print("=== STEP 10: FINAL RECONCILIATION ===")

print("\nNon-primary variables:")
print(
    nonprimary[
        ["variable", "selection_status"]
    ].to_string(index=False)
)

print("\nHistorical group counts:")
print(audit["candidate_features"]["candidate_by_group"])

print("\nHistorical retained group counts:")
print(audit["retained_features"]["retained_by_group"])

change_log = {
    "record_date": date.today().isoformat(),
    "status": "PREFREEZE",
    "historical_retained": 75,
    "current_primary_candidates": len(primary),
    "added_before_modelling": {
        "housing_worry":
            "Housing insecurity predictor"
    },
    "excluded_from_primary": {
        "aca_impa":
            "Outcome-proximal academic impairment",
        "percneed":
            "Outcome-proximal perceived support need"
    },
    "historical_accounting_discrepancy":
        "One historical candidate not reconciled "
        "by retained and missingness counts",
    "primary_candidates": primary,
    "official_methods_frozen": False
}

Path("HMS_Expanded_Feature_Change_Log.json").write_text(
    json.dumps(change_log, indent=2)
)

print("\nPrimary candidates:", len(primary))
print("Comparable predictors: 37")
print("Change log saved successfully.")
print("STEP 10 COMPLETE")

# ============================================================================
# PART 2 — POPULATION, SPLIT AND DATA QUALITY | STEP 12B
# Purpose: Read historical split references, mount private Drive storage and locate prior workflow files.
# ============================================================================
import os
import json
from pathlib import Path

print("=== STEP 12B: ORIGINAL COHORT AND SPLIT SEARCH ===")

audit = json.loads(
    Path("/content/hms_expanded_stage2ea_feature_audit.json")
    .read_text(encoding="utf-8")
)

print("\nHistorical population definition:")
print(audit["population"]["population_definition"])

print("\nOriginal split fingerprints:")
print("Development:",
      audit["split"]["development_index_sha256"])
print("Test:",
      audit["split"]["test_index_sha256"])

# Connect your own Google Drive to Colab
from google.colab import drive

drive_root = Path("/content/drive")

if not (drive_root / "MyDrive").exists():
    drive.mount("/content/drive")

# Search filenames, not file contents
keywords = (
    "comparable", "pretest", "freeze",
    "split", "cohort", "stage2",
    "eligible", "analysis_complete"
)

extensions = (
    ".ipynb", ".py", ".json",
    ".npy", ".npz", ".pkl",
    ".pickle", ".parquet", ".csv"
)

found = []

for root_folder in [
    Path("/content"),
    drive_root / "MyDrive"
]:
    if not root_folder.exists():
        continue

    for root, dirs, filenames in os.walk(root_folder):
        relative = Path(root).relative_to(root_folder)

        # Avoid unnecessarily scanning deep folders
        if len(relative.parts) >= 6:
            dirs[:] = []

        dirs[:] = [
            d for d in dirs
            if d not in {
                ".git", ".Trash", "node_modules",
                "__pycache__", "sample_data"
            }
        ]

        for filename in filenames:
            lower = filename.lower()

            if (
                lower.endswith(extensions)
                and any(k in lower for k in keywords)
            ):
                found.append(
                    str(Path(root) / filename)
                )

print("\n=== POSSIBLE ORIGINAL EXPERIMENT FILES ===")

for path in sorted(set(found))[:40]:
    print(path)

print("\nTotal matching filenames:", len(set(found)))
print("Official methodology frozen: False")
print("STEP 12B COMPLETE")

# ============================================================================
# STEP 12D — RECONSTRUCT THE ELIGIBLE ANALYSIS POPULATION
# Purpose: Apply target-completeness and questionnaire-route rules to reproduce the locked cohort.
# ============================================================================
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


# ============================================================================
# STEP 12E — RECONSTRUCT AND VERIFY THE 70:30 SPLIT
# Purpose: Create the three-class target and stratified split; validate membership with historical index fingerprints.
# ============================================================================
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

# ============================================================================
# STEP 13 — DEVELOPMENT-ONLY MISSINGNESS SCREENING
# Purpose: Apply select-all recoding and evaluate predictor missingness using development rows only.
# ============================================================================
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

# ============================================================================
# STEP 14 — CHECK DEVELOPMENT PREDICTOR CODING
# Purpose: Validate key response codes and numeric ranges before model preprocessing.
# ============================================================================
import pandas as pd
import numpy as np
import json
from pathlib import Path

print("=== STEP 14: DEVELOPMENT CODING VALIDATION ===")

assert len(dev_data) == 48878
assert set(dev_data.index) == set(dev_idx)

register = pd.read_csv(
    "HMS_Expanded_Predictor_Register_82_Rows_v1.csv",
    keep_default_na=False
)

primary = register.loc[
    register["selection_status"] == "primary",
    "variable"
].tolist()

# Known codebook-based rules
allowed_codes = {
    "housing_worry": {1, 2, 3},
    "ther_lifetime": {0, 1},
    "pellgrant": {0, 1, 2},
    "yr_sch": {1, 2, 3, 4, 5, 6, 7}
}

numeric_ranges = {
    "age": (18, None),
    "lonesc": (3, 9),
    "flourish": (8, 56)
}

# Verify select-all indicators as binary
binary_columns = set()

for block_name, columns in blocks.items():
    binary_columns.update(columns)

for variable in binary_columns.intersection(primary):
    allowed_codes.setdefault(variable, {0, 1})

validation_results = []

for variable in primary:
    raw = dev_data[variable]
    numeric = pd.to_numeric(raw, errors="coerce")

    present = raw.notna()

    if variable in allowed_codes:
        invalid = (
            present
            & ~numeric.isin(allowed_codes[variable])
        )
        rule = "KNOWN_ALLOWED_CODES"

    elif variable in numeric_ranges:
        lower, upper = numeric_ranges[variable]

        invalid = present & (
            numeric.isna() | (numeric < lower)
        )

        if upper is not None:
            invalid = invalid | (
                present & (numeric > upper)
            )

        if variable in {"lonesc", "flourish"}:
            invalid = invalid | (
                present
                & numeric.notna()
                & (numeric % 1 != 0)
            )

        rule = "KNOWN_NUMERIC_RANGE"

    else:
        invalid = pd.Series(
            False, index=raw.index
        )
        rule = "CODEBOOK_REVIEW_PENDING"

    invalid_n = int(invalid.sum())

    validation_results.append({
        "variable": variable,
        "rule": rule,
        "invalid_n": invalid_n,
        "distinct_nonmissing": int(raw.nunique(dropna=True))
    })

validation = pd.DataFrame(validation_results)

checked = validation[
    validation["rule"] != "CODEBOOK_REVIEW_PENDING"
]

flagged = checked[checked["invalid_n"] > 0]

# Print privacy-safe aggregate summaries
print("\n--- VALIDATION COVERAGE ---")
print("Primary predictors:", len(primary))
print("Checked against explicit rules:", len(checked))
print("Other predictors pending codebook review:",
      len(primary) - len(checked))

print("\n--- IMPORTANT PREDICTORS ---")

for variable in [
    "housing_worry", "ther_lifetime",
    "pellgrant", "yr_sch",
    "age", "lonesc", "flourish"
]:
    row = validation.loc[
        validation["variable"] == variable
    ].iloc[0]

    count = int(row["invalid_n"])

    safe_count = (
        "0" if count == 0
        else "<10" if count < 10
        else str(count)
    )

    print(
        f"{variable}: invalid={safe_count}, "
        f"rule={row['rule']}"
    )

print("\n--- INVALID-CODE SUMMARY ---")
print("Variables with invalid codes:", len(flagged))
print("Affected variable names:",
      flagged["variable"].tolist()
      if len(flagged) else "None")

# Categorical cardinality is useful before one-hot encoding
categorical = register.loc[
    (register["selection_status"] == "primary")
    & (register["proposed_processing_type"] == "categorical"),
    "variable"
].tolist()

high_cardinality = validation.loc[
    validation["variable"].isin(categorical)
    & (validation["distinct_nonmissing"] > 30),
    "variable"
].tolist()

print("\n--- ENCODING READINESS ---")
print("Categorical predictors:", len(categorical))
print("Categorical predictors with >30 distinct values:",
      high_cardinality if high_cardinality else "None")

# Save metadata only, with small counts suppressed
safe_records = []

for _, row in validation.iterrows():
    n = int(row["invalid_n"])

    safe_records.append({
        "variable": row["variable"],
        "validation_rule": row["rule"],
        "invalid_code_count": (
            0 if n == 0
            else "<10" if n < 10
            else n
        ),
        "distinct_nonmissing": int(
            row["distinct_nonmissing"]
        )
    })

Path("HMS_Expanded_Step14_Validation.json").write_text(
    json.dumps({
        "status": "PREFREEZE",
        "development_only": True,
        "test_used": False,
        "predictors": safe_records,
        "official_methods_frozen": False
    }, indent=2)
)

print("\nOfficial methods frozen: False")
print("STEP 14 COMPLETE")

# ============================================================================
# STEP 15 — REVIEW REMAINING PREDICTOR CODE DOMAINS
# Purpose: Inspect allowable value patterns for predictors not yet fully checked against the codebook.
# ============================================================================
import pandas as pd
import numpy as np
import json
from pathlib import Path

print("=== STEP 15: REMAINING CODEBOOK REVIEW ===")

assert len(dev_data) == 48878
assert dev_data.index.equals(dev_idx)

# Automatically identify predictors not explicitly
# validated in Step 14
pending = validation.loc[
    validation["rule"] == "CODEBOOK_REVIEW_PENDING",
    "variable"
].tolist()

assert len(pending) == 17, (
    f"Expected 17 pending predictors, found {len(pending)}"
)

# Two response-code sets already confirmed
# from the HMS codebook review
confirmed_rules = {
    "international": {0, 1},
    "enroll": {1, 2}
}

results = []

for variable in pending:

    values = dev_data[variable]
    numeric = pd.to_numeric(values, errors="coerce")

    nonmissing = values.notna()
    nonnumeric_n = int(
        (nonmissing & numeric.isna()).sum()
    )

    observed = sorted(
        float(x)
        for x in numeric.dropna().unique()
        if np.isfinite(x)
    )

    rule = confirmed_rules.get(variable)

    if rule is not None:
        invalid_n = int(
            (
                nonmissing &
                ~numeric.isin(rule)
            ).sum()
        )
        status = (
            "CONFIRMED_CODES_PASS"
            if invalid_n == 0
            else "REVIEW_INVALID_CODES"
        )
    else:
        invalid_n = None
        status = "CODEBOOK_CONFIRMATION_PENDING"

    # Only display aggregate code domains.
    # Do not show individual responses.
    codes_display = (
        observed if len(observed) <= 25
        else "More than 25 numeric codes"
    )

    results.append({
        "variable": variable,
        "distinct_codes": int(
            values.nunique(dropna=True)
        ),
        "observed_numeric_codes": codes_display,
        "contains_non_numeric_values": bool(
            nonnumeric_n > 0
        ),
        "validation_status": status
    })

    print(f"\n{variable}")
    print("  Distinct values:",
          int(values.nunique(dropna=True)))
    print("  Observed numeric codes:", codes_display)
    print(
        "  Non-numeric responses present:",
        nonnumeric_n > 0
    )
    print("  Status:", status)

# Save code-domain metadata, not respondent data
output = {
    "stage": "PREFREEZE_CODEBOOK_REVIEW",
    "development_only": True,
    "test_data_inspected": False,
    "pending_predictors": len(pending),
    "variable_reviews": results,
    "official_methods_frozen": False
}

Path(
    "HMS_Expanded_Step15_Codebook_Domains.json"
).write_text(json.dumps(output, indent=2))

print("\n=== STEP 15 SUMMARY ===")
print("Pending predictors examined:", len(pending))
print("Individual student records displayed: 0")
print("Models trained: 0")
print("Official methodology frozen: False")
print("STEP 15 COMPLETE")


# ============================================================================
# STEP 16 — FINAL CODEBOOK DOMAIN VALIDATION
# Purpose: Apply the final allowed-code rules to the remaining predictors and save aggregate validation status.
# ============================================================================
import pandas as pd
import json
from pathlib import Path

print("=== STEP 16: FINAL CODEBOOK DOMAIN CHECK ===")

assert len(dev_data) == 48878

# Allowed values from the HMS 2024–2025 codebook.
# enroll=3 is a legitimate "Other" category.
allowed = {
    "sex_birth": {1, 2, 3},
    "international": {0, 1},
    "living_sit": {1, 2, 3, 4},
    "residenc": set(range(1, 9)),
    "enroll": {1, 2, 3},
    "persist": set(range(1, 7)),
    "fincur": set(range(1, 6)),
    "finpast": set(range(1, 6)),
    "food_worry": {1, 2, 3},
    "belong1": set(range(1, 7)),
    "knowwher": set(range(1, 7)),
    "stig_pcv_1": set(range(1, 7)),
    "stig_per_1": set(range(1, 7)),
    "inst_size": set(range(1, 6)),
    "inst_type": set(range(1, 6)),
    "inst_public": {0, 1},
    "inst_geo": set(range(1, 10))
}

pending = set(
    validation.loc[
        validation["rule"] == "CODEBOOK_REVIEW_PENDING",
        "variable"
    ]
)

assert pending == set(allowed), (
    "Pending variables do not match review register."
)

results = []
failed = []

for variable, valid_codes in allowed.items():

    raw = dev_data[variable]
    numeric = pd.to_numeric(raw, errors="coerce")

    invalid = (
        raw.notna()
        & ~numeric.isin(valid_codes)
    )

    invalid_count = int(invalid.sum())

    passed = invalid_count == 0

    results.append({
        "variable": variable,
        "codebook_allowed_codes": sorted(valid_codes),
        "status": "PASS" if passed else "REVIEW",
        "invalid_count_suppressed": (
            0 if invalid_count == 0
            else "<10" if invalid_count < 10
            else invalid_count
        )
    })

    if not passed:
        failed.append(variable)

    print(f"{variable}: {'PASS' if passed else 'REVIEW'}")

summary = {
    "stage": "FINAL_CODEBOOK_DOMAIN_CHECK",
    "development_only": True,
    "predictors_checked": 17,
    "predictors_passed": 17 - len(failed),
    "predictors_requiring_review": failed,
    "enroll_correction": (
        "Codes 1=Full-time, 2=Part-time, "
        "3=Other are valid under Q2.19."
    ),
    "official_methods_frozen": False,
    "results": results
}

Path(
    "HMS_Expanded_Step16_Codebook_Validation.json"
).write_text(json.dumps(summary, indent=2))

print("\n=== FINAL RESULT ===")
print("Previously checked:", 57)
print("Checked in this step:", 17)
print("Total coverage:", 74)
print("Step 16 passed:", len(failed) == 0)
print("Test set inspected:", False)
print("Methodology frozen:", False)
print("STEP 16 COMPLETE")


# ============================================================================
# PART 3 — FROZEN DEVELOPMENT MODELLING | STEP 17
# Purpose: Construct the 74-predictor development matrices and fold-safe preprocessing factory.
# ============================================================================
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

# ============================================================================
# STEP 18 — DEFINE CROSS-VALIDATION AND MODEL-SEARCH PROTOCOL
# Purpose: Specify five stratified folds, model grids, class-imbalance handling and ensemble design.
# ============================================================================

import json
from pathlib import Path

from sklearn.model_selection import (
    ParameterGrid,
    StratifiedKFold
)
from sklearn.metrics import (
    f1_score,
    make_scorer
)

print("=== STEP 18: HMS EXPANDED TRAINING PROTOCOL ===")

# -----------------------------------------------
# 1. Verify development-only preparation
# -----------------------------------------------

assert len(X_dev_expanded_private) == 48878
assert len(y_dev_expanded_private) == 48878
assert X_dev_expanded_private.shape[1] == 74

assert X_dev_expanded_private.index.equals(
    y_dev_expanded_private.index
)

assert not hasattr(
    expanded_preprocessor, "transformers_"
), "Preprocessor was already fitted unexpectedly."

# -----------------------------------------------
# 2. Load existing prespecified search grids
# -----------------------------------------------

config_path = Path(
    "/content/config_hms_expanded_PREFREEZE.json"
)

assert config_path.exists(), (
    "Existing prefreeze configuration is missing."
)

config = json.loads(
    config_path.read_text(encoding="utf-8")
)

grids = config["official_search_grids"]

required_models = [
    "Decision Tree",
    "Random Forest",
    "SVM",
    "KNN",
    "Logistic Regression",
    "Gaussian Naive Bayes"
]

assert set(grids) == set(required_models)

for model in required_models:
    assert grids[model], (
        f"Search grid missing for {model}"
    )

# -----------------------------------------------
# 3. Fix SVM's redundant parameter combinations
# -----------------------------------------------
# For a linear kernel, gamma has no effect.
# Original Comparable search: 3 linear + 6 RBF.
# Keep the SAME candidate values, without
# duplicating the linear-kernel configurations.

svm_unique_grid = [
    {
        "model__kernel": ["linear"],
        "model__C": [0.1, 1, 10]
    },
    {
        "model__kernel": ["rbf"],
        "model__C": [0.1, 1, 10],
        "model__gamma": ["scale", "auto"]
    }
]

original_svm_count = len(
    list(ParameterGrid(grids["SVM"]))
)

corrected_svm_count = len(
    list(ParameterGrid(svm_unique_grid))
)

assert corrected_svm_count == 9

grids["SVM"] = svm_unique_grid

# -----------------------------------------------
# 4. Verify all six search spaces
# -----------------------------------------------

expected_counts = {
    "Decision Tree": 36,
    "Random Forest": 18,
    "SVM": 9,
    "KNN": 16,
    "Logistic Regression": 3,
    "Gaussian Naive Bayes": 3
}

actual_counts = {
    name: len(list(ParameterGrid(grid)))
    for name, grid in grids.items()
}

assert actual_counts == expected_counts, (
    f"Unexpected search spaces: {actual_counts}"
)

# -----------------------------------------------
# 5. Construct CV rules (no model fitting)
# -----------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

macro_f1_scorer = make_scorer(
    f1_score,
    average="macro",
    zero_division=0
)

class_counts = (
    y_dev_expanded_private.value_counts()
)

imbalance_ratio = (
    int(class_counts.max()) /
    int(class_counts.min())
)

assert imbalance_ratio > 2.0

# -----------------------------------------------
# 6. Document model and ensemble protocol
# -----------------------------------------------

training_plan = {
    "status": "READY_FOR_FINAL_FREEZE",
    "official_methods_frozen": False,

    "population": {
        "analysis_n": 69826,
        "development_n": 48878,
        "test_n": 20948,
        "split_fingerprints_verified": True
    },

    "predictors": {
        "comparable_count": 37,
        "expanded_count": 74,
        "numeric": numeric_features,
        "binary": binary_features,
        "categorical": categorical_features
    },

    "model_selection": {
        "folds": 5,
        "shuffle": True,
        "random_seed": 42,
        "primary_metric": "macro_f1",
        "high_risk_recall": "supporting_metric",
        "preprocessing_inside_cv": True,
        "independent_test_selection": False
    },

    "class_imbalance": {
        "development_ratio": round(
            imbalance_ratio, 6
        ),
        "trigger": 2.0,
        "balanced_class_weight_models": [
            "Decision Tree",
            "Random Forest",
            "Logistic Regression",
            "SVM"
        ],
        "oversampled_models": [
            "KNN",
            "Gaussian Naive Bayes"
        ],
        "oversampling_rule": (
            "RandomOverSampler fitted only within "
            "training folds; never on validation/test."
        )
    },

    "individual_models": required_models,

    "search_spaces": grids,
    "search_configuration_counts": actual_counts,

    "search_strategy": {
        "Decision Tree": "GridSearchCV",
        "Random Forest": "GridSearchCV",
        "SVM": "HalvingGridSearchCV",
        "KNN": "GridSearchCV",
        "Logistic Regression": "GridSearchCV",
        "Gaussian Naive Bayes": "GridSearchCV"
    },

    "ensemble_models": {
        "soft_voting": {
            "base_models": [
                "Logistic Regression",
                "Random Forest",
                "SVM"
            ],
            "weights": "equal",
            "probability_based": True
        },
        "stacking": {
            "base_models": [
                "Logistic Regression",
                "Random Forest",
                "SVM"
            ],
            "meta_learner": "Logistic Regression",
            "meta_class_weight": "balanced",
            "meta_C": 1.0,
            "out_of_fold_training": True,
            "passthrough": False
        }
    },

    "therapy_history_policy": (
        "Retain original ther_lifetime coding in "
        "the primary setting for comparability. "
        "Document its derivation ambiguity."
    ),

    "sensitivity_analysis_policy": {
        "therapy_history_ablation": (
            "Prespecified analysis to finalise "
            "before primary test evaluation."
        ),
        "sleep_and_exercise": (
            "Separate, optional feasibility-gated "
            "analyses; each compared with baseline "
            "on the same eligible subgroup."
        )
    },

    "independent_test": {
        "expanded_models_evaluated": False,
        "test_used_for_model_selection": False
    }
}

output_path = Path(
    "/content/HMS_Expanded_Step18_Training_Plan.json"
)

output_path.write_text(
    json.dumps(training_plan, indent=2)
)

# -----------------------------------------------
# 7. Safe aggregate summary
# -----------------------------------------------

print("\n--- DEVELOPMENT DATA ---")
print("Students:", len(X_dev_expanded_private))
print("Predictors:", X_dev_expanded_private.shape[1])
print("Imbalance ratio:", round(imbalance_ratio, 4))

print("\n--- MODEL SEARCH SPACES ---")

for model in required_models:
    print(
        f"{model}: {actual_counts[model]} configurations"
    )

print(
    "Total configurations:",
    sum(actual_counts.values())
)

print("\n--- SVM COMPUTATION SAFEGUARD ---")
print("Original grid:", original_svm_count)
print("Unique configurations:", corrected_svm_count)
print("Search strategy: HalvingGridSearchCV")

print("\n--- ENSEMBLES ---")
print("Soft Voting: LR + RF + SVM")
print("Stacking: LR + RF + SVM -> LR meta-learner")

print("\n--- STATUS ---")
print("Training plan saved:", output_path.name)
print("Preprocessor fitted: False")
print("Models trained: False")
print("Independent test evaluated: False")
print("Official methods frozen: False")
print("STEP 18 COMPLETE")


# ============================================================================
# STEP 19 — FREEZE THE PRIMARY EXPERIMENTAL PROTOCOL
# Purpose: Verify prerequisite audits and seal the planned procedure before individual model training.
# ============================================================================

import json
import copy
import hashlib
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

print("=== STEP 19: PRIMARY METHODOLOGY FREEZE ===")

plan = json.loads(
    Path(
        "/content/HMS_Expanded_Step18_Training_Plan.json"
    ).read_text()
)

split = json.loads(
    Path(
        "/content/HMS_Expanded_Split_Verification.json"
    ).read_text()
)

missingness = json.loads(
    Path(
        "/content/HMS_Expanded_Step13_Summary.json"
    ).read_text()
)

codebook = json.loads(
    Path(
        "/content/HMS_Expanded_Step16_Codebook_Validation.json"
    ).read_text()
)

# Verify all previously completed gates
assert split["matches_official_comparable"] is True
assert missingness["candidate_count"] == 74
assert missingness["retained_count"] == 74
assert missingness["excluded_count"] == 0
assert codebook["predictors_passed"] == 17

assert len(X_dev_expanded_private) == 48878
assert X_dev_expanded_private.shape[1] == 74
assert len(y_dev_expanded_private) == 48878

assert not hasattr(
    expanded_preprocessor, "transformers_"
)

assert sum(
    plan["search_configuration_counts"].values()
) == 85

# Freeze primary model specifications
protocol = copy.deepcopy(plan)

protocol["status"] = "FROZEN_PRIMARY_BEFORE_TRAINING"
protocol["official_methods_frozen"] = True

protocol["research_scope"] = {
    "target": "Current PHQ-9/GAD-7 operational risk category",
    "not_a_diagnosis": True,
    "primary_comparison": (
        "Frozen HMS Comparable results versus "
        "HMS Expanded results on identical test members"
    ),
    "primary_metric": "macro_f1",
    "supporting_metric": "high_risk_recall",
    "model_selection_uses_test": False
}

protocol["sensitivity_analysis_policy"] = {
    "therapy_history_ablation": {
        "status": "PRESPECIFIED_DEVELOPMENT_ONLY",
        "models": [
            "Logistic Regression",
            "Random Forest"
        ],
        "comparison": (
            "Full Expanded predictor set versus "
            "the same set without ther_lifetime; "
            "use matching development folds and "
            "fixed primary-selected model settings."
        ),
        "used_to_change_primary_model": False
    },
    "sleep_and_exercise": {
        "status": "NOT_IN_PRIMARY",
        "plan": (
            "Separate analyses only if codebook "
            "and subgroup feasibility checks support "
            "them; each requires a matched-subgroup "
            "baseline and a documented protocol "
            "before independent test evaluation."
        )
    },
    "outcome_proximity": {
        "status": "NOT_IN_PRIMARY_COMPARISON_PLAN",
        "note": (
            "Further analyses require a clear, "
            "prespecified methodological hypothesis."
        )
    }
}

protocol["interpretation_constraints"] = [
    "Predictive classification, not causal inference",
    "Not clinical diagnosis or treatment advice",
    "Do not claim generalisation to unseen institutions",
    "Preserve historical ther_lifetime coding",
    "Document known Comparable test exposure"
]

# Deterministic fingerprint of the protocol itself
canonical = json.dumps(
    protocol,
    sort_keys=True,
    separators=(",", ":")
)

digest = hashlib.sha256(
    canonical.encode("utf-8")
).hexdigest()

freeze_path = Path(
    "/content/HMS_Expanded_OFFICIAL_PRIMARY_FREEZE.json"
)

if freeze_path.exists():
    existing = json.loads(freeze_path.read_text())
    assert existing["protocol_sha256"] == digest, (
        "Existing frozen protocol differs. "
        "STOP: do not overwrite it."
    )
    print("Identical frozen protocol already exists.")
else:
    protocol["protocol_sha256"] = digest
    protocol["frozen_at_malaysia"] = (
        datetime.now(
            ZoneInfo("Asia/Kuala_Lumpur")
        ).isoformat()
    )

    freeze_path.write_text(
        json.dumps(protocol, indent=2)
    )

    print("New primary protocol freeze created.")

print("\nPopulation: 69,826")
print("Development: 48,878")
print("Independent test: 20,948")
print("Primary predictors: 74")
print("Individual algorithms: 6")
print("Ensembles: 2")
print("Search configurations: 85")
print("Primary metric: Macro F1")
print("Official primary methodology frozen: True")
print("Training performed: False")
print("STEP 19 PASSED")

# ============================================================================
# STEP 20 — LOGISTIC REGRESSION DEVELOPMENT TRAINING
# Purpose: Fit the frozen Logistic Regression grid search exclusively on development data.
# ============================================================================

import json
from pathlib import Path

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold
)

print("=== STEP 20: LOGISTIC REGRESSION TRAINING ===")

freeze = json.loads(
    Path(
        "/content/HMS_Expanded_OFFICIAL_PRIMARY_FREEZE.json"
    ).read_text()
)

assert freeze["status"] == (
    "FROZEN_PRIMARY_BEFORE_TRAINING"
)
assert freeze["official_methods_frozen"] is True

assert len(X_dev_expanded_private) == 48878
assert X_dev_expanded_private.shape[1] == 74

# Full preprocessing + classifier pipeline
lr_pipeline = Pipeline([
    (
        "preprocessor",
        clone(expanded_preprocessor)
    ),
    (
        "model",
        LogisticRegression(
            class_weight="balanced",
            solver="lbfgs",
            max_iter=1000,
            random_state=42
        )
    )
])

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

lr_grid = freeze["search_spaces"][
    "Logistic Regression"
]

# Exactly three frozen candidate configurations
from sklearn.model_selection import ParameterGrid
assert len(list(ParameterGrid(lr_grid))) == 3

lr_search = GridSearchCV(
    estimator=lr_pipeline,
    param_grid=lr_grid,
    scoring="f1_macro",
    cv=cv,
    refit=True,
    n_jobs=2,
    verbose=1,
    return_train_score=False,
    error_score="raise"
)

# Train exclusively on development data
lr_search.fit(
    X_dev_expanded_private,
    y_dev_expanded_private
)

# Keep trained model in private Colab memory
hms_expanded_lr_private = lr_search.best_estimator_

best_params = {
    key: (
        value.item()
        if hasattr(value, "item")
        else value
    )
    for key, value in lr_search.best_params_.items()
}

# Save aggregate results only
result = {
    "model": "Logistic Regression",
    "experimental_setting": "HMS Expanded",
    "predictors": 74,
    "development_n": 48878,
    "selection": "5-fold GridSearchCV",
    "primary_metric": "macro_f1",
    "best_development_cv_macro_f1": float(
        lr_search.best_score_
    ),
    "best_parameters": best_params,
    "independent_test_evaluated": False,
    "primary_protocol_sha256": freeze[
        "protocol_sha256"
    ]
}

Path(
    "/content/HMS_Expanded_LR_Development_Result.json"
).write_text(json.dumps(result, indent=2))

print("\n=== LOGISTIC REGRESSION RESULTS ===")
print("Best development CV Macro F1:",
      round(lr_search.best_score_, 6))
print("Best parameters:", best_params)
print("CV folds:", 5)
print("Independent test evaluated:", False)
print("Model retained in private Colab memory:", True)
print("STEP 20 COMPLETE")

# ============================================================================
# STEP 21 — TRAIN AND CHECKPOINT NON-SVM CLASSIFIERS
# Purpose: Tune Decision Tree, Random Forest, Gaussian Naive Bayes and the initial KNN path; reuse valid saved checkpoints.
# ============================================================================

import json
import hashlib
import gc
from pathlib import Path

import numpy as np
import joblib

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    ParameterGrid
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

try:
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.over_sampling import RandomOverSampler
except ImportError:
    import subprocess
    import sys
    subprocess.check_call([
        sys.executable, "-m", "pip",
        "install", "-q", "imbalanced-learn"
    ])
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.over_sampling import RandomOverSampler

print("=" * 60)
print("STEP 21: BATCH TRAINING — NON-SVM MODELS")
print("=" * 60)

# --------------------------------------------------
# 1. VERIFY OFFICIAL FREEZE
# --------------------------------------------------

freeze = json.loads(
    Path(
        "/content/HMS_Expanded_OFFICIAL_PRIMARY_FREEZE.json"
    ).read_text()
)

assert freeze["official_methods_frozen"] is True
assert freeze["status"] == "FROZEN_PRIMARY_BEFORE_TRAINING"

# Verify that the frozen plan has not changed.
signed_content = {
    k: v for k, v in freeze.items()
    if k not in [
        "protocol_sha256",
        "frozen_at_malaysia"
    ]
}

calculated_hash = hashlib.sha256(
    json.dumps(
        signed_content,
        sort_keys=True,
        separators=(",", ":")
    ).encode("utf-8")
).hexdigest()

assert calculated_hash == freeze["protocol_sha256"], (
    "STOP: Official freeze integrity check failed."
)

assert len(X_dev_expanded_private) == 48878
assert X_dev_expanded_private.shape[1] == 74
assert len(y_dev_expanded_private) == 48878
assert X_dev_expanded_private.index.equals(
    y_dev_expanded_private.index
)

# Check existing Logistic Regression result
lr_result = json.loads(
    Path(
        "/content/HMS_Expanded_LR_Development_Result.json"
    ).read_text()
)

assert lr_result["primary_protocol_sha256"] == (
    freeze["protocol_sha256"]
)

assert "hms_expanded_lr_private" in globals(), (
    "Original trained Logistic Regression model "
    "is not available in current Colab memory."
)

# --------------------------------------------------
# 2. PRIVATE CHECKPOINT FOLDER
# --------------------------------------------------

# Your Google Drive was mounted in Step 12B.
drive_root = Path("/content/drive/MyDrive")

assert drive_root.exists(), (
    "Google Drive is not mounted. Mount it first."
)

save_dir = (
    drive_root /
    "HMS_Expanded_Private_Model_Checkpoints"
)

save_dir.mkdir(parents=True, exist_ok=True)

# Save completed Logistic Regression model.
lr_model_path = save_dir / "LR_model.joblib"

if not lr_model_path.exists():
    joblib.dump(
        hms_expanded_lr_private,
        lr_model_path,
        compress=3
    )
    print("Existing Logistic Regression checkpoint saved.")

# --------------------------------------------------
# 3. COMMON CROSS-VALIDATION
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

X = X_dev_expanded_private
y = y_dev_expanded_private

# --------------------------------------------------
# 4. DEFINE FOUR REMAINING NON-SVM MODELS
# --------------------------------------------------

models_to_train = [
    (
        "Decision Tree",
        "DT",
        DecisionTreeClassifier(
            class_weight="balanced",
            random_state=42
        ),
        False
    ),
    (
        "Random Forest",
        "RF",
        RandomForestClassifier(
            class_weight="balanced",
            random_state=42,
            n_jobs=1
        ),
        False
    ),
    (
        "Gaussian Naive Bayes",
        "GNB",
        GaussianNB(),
        True
    ),
    (
        "KNN",
        "KNN",
        KNeighborsClassifier(
            algorithm="auto",
            n_jobs=1
        ),
        True
    )
]

# --------------------------------------------------
# 5. TRAIN AND CHECKPOINT EACH MODEL
# --------------------------------------------------

results = {
    "Logistic Regression": {
        "best_development_cv_macro_f1": lr_result[
            "best_development_cv_macro_f1"
        ],
        "best_parameters": lr_result["best_parameters"]
    }
}

for model_name, abbreviation, estimator, needs_ros in models_to_train:

    result_path = (
        save_dir /
        f"{abbreviation}_Development_Result.json"
    )

    model_path = (
        save_dir /
        f"{abbreviation}_model.joblib"
    )

    print("\n" + "=" * 60)
    print("MODEL:", model_name)
    print("=" * 60, flush=True)

    # Skip completed models with valid checkpoints.
    if result_path.exists() and model_path.exists():

        previous = json.loads(
            result_path.read_text()
        )

        assert previous["protocol_sha256"] == (
            freeze["protocol_sha256"]
        ), "Checkpoint belongs to a different protocol."

        results[model_name] = {
            "best_development_cv_macro_f1": previous[
                "best_development_cv_macro_f1"
            ],
            "best_parameters": previous["best_parameters"]
        }

        print("Valid checkpoint found. Skipping retraining.")
        continue

    steps = [
        (
            "preprocessor",
            clone(expanded_preprocessor)
        )
    ]

    # Oversampling inside each training fold only
    if needs_ros:
        steps.append((
            "sampler",
            RandomOverSampler(random_state=42)
        ))

    steps.append(("model", estimator))

    if needs_ros:
        pipeline = ImbPipeline(steps)
    else:
        pipeline = Pipeline(steps)

    # Use original frozen search grid
    grid = freeze["search_spaces"][model_name]

    expected_count = freeze[
        "search_configuration_counts"
    ][model_name]

    actual_count = len(list(ParameterGrid(grid)))

    assert actual_count == expected_count

    # Sequential model searches.
    # Limited workers to reduce Colab RAM pressure.
    workers = (
        2 if model_name in [
            "Decision Tree",
            "Gaussian Naive Bayes"
        ]
        else 1
    )

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=grid,
        scoring="f1_macro",
        cv=cv,
        refit=True,
        n_jobs=workers,
        pre_dispatch=workers,
        verbose=1,
        return_train_score=False,
        error_score="raise"
    )

    print(
        f"Configurations: {actual_count}",
        flush=True
    )

    print(
        f"CV fits: {actual_count * 5}",
        flush=True
    )

    # Only development data used
    search.fit(X, y)

    selected_params = {
        k: (
            v.item()
            if isinstance(v, np.generic)
            else v
        )
        for k, v in search.best_params_.items()
    }

    score = float(search.best_score_)

    result = {
        "model": model_name,
        "experimental_setting": "HMS Expanded",
        "development_n": 48878,
        "predictor_count": 74,
        "selection": "5-fold GridSearchCV",
        "configurations": actual_count,
        "best_development_cv_macro_f1": score,
        "best_parameters": selected_params,
        "protocol_sha256": freeze["protocol_sha256"],
        "independent_test_evaluated": False
    }

    # Save fitted model privately to Drive.

    joblib.dump(
        search.best_estimator_,
        model_path,
        compress=3
    )

    # Save aggregate-only result after model checkpoint
    result_path.write_text(
        json.dumps(result, indent=2)
    )

    # Keep model available in current private memory
    globals()[
        "hms_expanded_" + abbreviation.lower() + "_private"
    ] = search.best_estimator_

    results[model_name] = {
        "best_development_cv_macro_f1": score,
        "best_parameters": selected_params
    }

    print("\nMODEL COMPLETED:", model_name)
    print("Best development Macro F1:", round(score, 6))
    print("Selected parameters:", selected_params)
    print("Private checkpoint saved.")

    del search
    gc.collect()

# --------------------------------------------------
# 6. FINAL AGGREGATE SUMMARY
# --------------------------------------------------

assert len(results) == 5

summary = {
    "stage": "NON_SVM_DEVELOPMENT_COMPLETE",
    "protocol_sha256": freeze["protocol_sha256"],
    "completed_models": list(results.keys()),
    "individual_results": results,
    "SVM_trained": False,
    "ensembles_trained": False,
    "independent_test_evaluated": False
}

summary_path = (
    save_dir /
    "Non_SVM_Development_Summary.json"
)

summary_path.write_text(
    json.dumps(summary, indent=2)
)

print("\n" + "=" * 60)
print("NON-SVM DEVELOPMENT RESULTS")
print("=" * 60)

for name, result in results.items():
    print(
        f"{name}: "
        f"{result['best_development_cv_macro_f1']:.6f}"
    )

print("\nCOMPLETED: 5 of 6 individual algorithms")
print("SVM: NOT TRAINED")
print("Soft Voting: NOT TRAINED")
print("Stacking: NOT TRAINED")
print("Independent test evaluated: False")
print("Official methodology frozen: True")
print("STEP 21 COMPLETE")

# ============================================================================
# STEP 21B — KNN INTEGER-LABEL RECOVERY
# Purpose: Preserve the original KNN recovery that uses numeric class labels and saves their mapping.
# ============================================================================

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.base import clone
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    ParameterGrid
)
from sklearn.preprocessing import LabelEncoder
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler

print("=" * 60)
print("STEP 21B: KNN RECOVERY — NUMERIC CLASS LABELS")
print("=" * 60)

# ---------------------------------------------
# 1. Confirm the existing frozen protocol
# ---------------------------------------------

freeze = json.loads(
    Path(
        "/content/HMS_Expanded_OFFICIAL_PRIMARY_FREEZE.json"
    ).read_text(encoding="utf-8")
)

assert freeze["official_methods_frozen"] is True
assert freeze["status"] == "FROZEN_PRIMARY_BEFORE_TRAINING"

signed_content = {
    k: v for k, v in freeze.items()
    if k not in {
        "protocol_sha256",
        "frozen_at_malaysia"
    }
}

calculated_hash = hashlib.sha256(
    json.dumps(
        signed_content,
        sort_keys=True,
        separators=(",", ":")
    ).encode("utf-8")
).hexdigest()

assert calculated_hash == freeze["protocol_sha256"], (
    "Frozen protocol integrity check failed."
)

assert len(X_dev_expanded_private) == 48878
assert X_dev_expanded_private.shape[1] == 74
assert len(y_dev_expanded_private) == 48878
assert X_dev_expanded_private.index.equals(
    y_dev_expanded_private.index
)

# ---------------------------------------------
# 2. Define a fixed label mapping
# ---------------------------------------------

encoder = LabelEncoder()

encoder.fit([
    "High",
    "Low",
    "Medium"
])

assert list(encoder.classes_) == [
    "High", "Low", "Medium"
]

assert set(
    y_dev_expanded_private.astype(str).unique()
) == set(encoder.classes_)

y_knn_encoded = pd.Series(
    encoder.transform(
        y_dev_expanded_private.astype(str)
    ),
    index=y_dev_expanded_private.index,
    name="Risk_Category_encoded"
)

assert set(y_knn_encoded.unique()) == {0, 1, 2}

print("\nFIXED LABEL MAPPING:")
for number, label in enumerate(encoder.classes_):
    print(f"{label} -> {number}")

# ---------------------------------------------
# 3. Prepare private checkpoint locations
# ---------------------------------------------

save_dir = Path(
    "/content/drive/MyDrive/"
    "HMS_Expanded_Private_Model_Checkpoints"
)

assert save_dir.exists(), (
    "Expected private Drive checkpoint folder missing."
)

model_path = save_dir / "KNN_model.joblib"

result_path = (
    save_dir / "KNN_Development_Result.json"
)

mapping_path = save_dir / "KNN_Label_Mapping.json"

# ---------------------------------------------
# 4. Reuse checkpoint if already completed
# ---------------------------------------------

if result_path.exists() or model_path.exists():

    assert result_path.exists() and model_path.exists(), (
        "Partial KNN checkpoint detected. "
        "Review before proceeding."
    )

    previous = json.loads(result_path.read_text())

    assert previous["protocol_sha256"] == (
        freeze["protocol_sha256"]
    )

    assert previous.get("target_encoding") == (
        "High=0,Low=1,Medium=2"
    ), "Existing checkpoint uses a different label setup."

    assert mapping_path.exists(), (
        "KNN class mapping checkpoint missing."
    )

    print("\nValid encoded KNN checkpoint found.")
    print("Retraining skipped.")
    print(
        "Best CV Macro F1:",
        previous["best_development_cv_macro_f1"]
    )
    print("Best parameters:", previous["best_parameters"])

else:

    # -----------------------------------------
    # 5. Construct unchanged frozen pipeline
    # -----------------------------------------

    knn_pipeline = ImbPipeline([
        (
            "preprocessor",
            clone(expanded_preprocessor)
        ),
        (
            "sampler",
            RandomOverSampler(random_state=42)
        ),
        (
            "model",
            KNeighborsClassifier(
                algorithm="auto",
                n_jobs=1
            )
        )
    ])

    knn_grid = freeze["search_spaces"]["KNN"]

    assert len(list(ParameterGrid(knn_grid))) == 16

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    search = GridSearchCV(
        estimator=knn_pipeline,
        param_grid=knn_grid,
        scoring="f1_macro",
        cv=cv,
        refit=True,
        n_jobs=1,
        pre_dispatch=1,
        verbose=1,
        return_train_score=False,
        error_score="raise"
    )

    print("\nTraining KNN with integer-coded targets.")
    print("Candidates: 16")
    print("CV folds: 5")
    print("Training/validation fits: 80")

    # Only development data.
    search.fit(
        X_dev_expanded_private,
        y_knn_encoded
    )

    best_model = search.best_estimator_

    # Verify fitted KNN class representation
    assert np.array_equal(
        best_model.classes_,
        np.array([0, 1, 2])
    )

    selected_params = {
        k: (
            v.item()
            if isinstance(v, np.generic)
            else v
        )
        for k, v in search.best_params_.items()
    }

    result = {
        "model": "KNN",
        "experimental_setting": "HMS Expanded",
        "development_n": 48878,
        "predictor_count": 74,
        "selection": "5-fold GridSearchCV",
        "configurations": 16,
        "best_development_cv_macro_f1": float(
            search.best_score_
        ),
        "best_parameters": selected_params,
        "target_encoding": "High=0,Low=1,Medium=2",
        "encoding_note": (
            "Numeric representation for sklearn "
            "KNN runtime compatibility only. "
            "Original three-class definitions unchanged."
        ),
        "protocol_sha256": freeze[
            "protocol_sha256"
        ],
        "independent_test_evaluated": False
    }

    mapping = {
        "0": "High",
        "1": "Low",
        "2": "Medium"
    }

    # Save fitted estimator privately.
    joblib.dump(
        best_model,
        model_path,
        compress=3
    )

    # Save mapping before marking model completed.
    mapping_path.write_text(
        json.dumps(mapping, indent=2)
    )

    result_path.write_text(
        json.dumps(result, indent=2)
    )

    hms_expanded_knn_private = best_model
    hms_expanded_knn_label_encoder = encoder

    print("\n=== KNN RESULTS ===")
    print(
        "Best development CV Macro F1:",
        round(search.best_score_, 6)
    )
    print("Best parameters:", selected_params)
    print("Private checkpoint saved: True")

# ---------------------------------------------
# 6. Verify other models remain checkpointed
# ---------------------------------------------

checkpoint_names = [
    "LR_model.joblib",
    "DT_model.joblib",
    "RF_model.joblib",
    "GNB_model.joblib",
    "KNN_model.joblib"
]

checkpoint_ok = all(
    (save_dir / name).exists()
    for name in checkpoint_names
)

print("\n=== FINAL STATUS ===")
print("Five non-SVM model checkpoints:", checkpoint_ok)
print("Frozen model grids changed: False")
print("SVM trained in this step: False")
print("Independent test evaluated: False")

if checkpoint_ok:
    print("STEP 21B PASSED")
else:
    print("STEP 21B NEEDS CHECKPOINT REVIEW")

# ============================================================================
# STEP 22 — SVM HALVING SEARCH AND FINAL REFIT
# Purpose: Select the SVM configuration on development folds, then fit the probability-enabled checkpoint needed by ensembles.
# ============================================================================

import json
import hashlib
from pathlib import Path

import numpy as np
import joblib

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, ParameterGrid
from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import HalvingGridSearchCV

print("=== STEP 22: OPTIMIZED SVM RECOVERY ===")

freeze = json.loads(Path(
    "/content/HMS_Expanded_OFFICIAL_PRIMARY_FREEZE.json"
).read_text())

signed = {
    k: v for k, v in freeze.items()
    if k not in {"protocol_sha256", "frozen_at_malaysia"}
}

digest = hashlib.sha256(
    json.dumps(
        signed, sort_keys=True, separators=(",", ":")
    ).encode()
).hexdigest()

assert digest == freeze["protocol_sha256"]
assert freeze["official_methods_frozen"] is True

assert X_dev_expanded_private.shape == (48878, 74)
assert len(y_dev_expanded_private) == 48878

grid = freeze["search_spaces"]["SVM"]
assert len(list(ParameterGrid(grid))) == 9

save_dir = Path(
    "/content/drive/MyDrive/"
    "HMS_Expanded_Private_Model_Checkpoints"
)
assert save_dir.exists()

model_path = save_dir / "SVM_model.joblib"
result_path = save_dir / "SVM_Development_Result.json"

# Never overwrite an already completed result.
assert not model_path.exists() and not result_path.exists(), (
    "An SVM checkpoint already exists. "
    "Check the previous run before proceeding."
)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Faster search: probabilities are unnecessary
# for the Macro F1 scoring procedure.
search_pipeline = Pipeline([
    ("preprocessor", clone(expanded_preprocessor)),
    ("model", SVC(
        class_weight="balanced",
        probability=False,
        random_state=42,
        cache_size=1000
    ))
])

search = HalvingGridSearchCV(
    estimator=search_pipeline,
    param_grid=grid,
    factor=2,
    resource="n_samples",
    min_resources="exhaust",
    scoring="f1_macro",
    cv=cv,
    refit=False,
    n_jobs=1,
    verbose=2,
    error_score="raise",
    return_train_score=False,
    random_state=42
)

print("Starting faster SVM model selection...")
print("Nine configurations: unchanged")
print("Five folds: unchanged")
print("Macro F1: unchanged")
print("Probabilities during search: disabled")
print("Independent test accessed: False")

search.fit(
    X_dev_expanded_private,
    y_dev_expanded_private
)

selected_params = {
    k: v.item() if isinstance(v, np.generic) else v
    for k, v in search.best_params_.items()
}

print("\nSearch completed.")
print("Best CV Macro F1:", round(search.best_score_, 6))
print("Selected parameters:", selected_params)

# Final SVM requires probabilities for the
# already-planned Soft Voting and Stacking.
final_pipeline = clone(search_pipeline)
final_pipeline.set_params(
    **search.best_params_,
    model__probability=True
)

print("\nFitting final probability-enabled SVM...")

final_pipeline.fit(
    X_dev_expanded_private,
    y_dev_expanded_private
)

assert hasattr(
    final_pipeline.named_steps["model"],
    "predict_proba"
)

result = {
    "model": "SVM",
    "experimental_setting": "HMS Expanded",
    "development_n": 48878,
    "predictor_count": 74,
    "selection": "5-fold HalvingGridSearchCV",
    "initial_candidates": 9,
    "candidate_counts_per_iteration": [
        int(x) for x in search.n_candidates_
    ],
    "resources_per_iteration": [
        int(x) for x in search.n_resources_
    ],
    "best_development_cv_macro_f1": float(
        search.best_score_
    ),
    "best_parameters": selected_params,
    "computational_implementation": (
        "SVM probability calibration disabled during "
        "hard-prediction Macro F1 hyperparameter search; "
        "enabled for final development-data refit."
    ),
    "original_search_space_unchanged": True,
    "protocol_sha256": freeze["protocol_sha256"],
    "independent_test_evaluated": False
}

# Save private fitted estimator and aggregate results.
joblib.dump(final_pipeline, model_path, compress=3)
result_path.write_text(json.dumps(result, indent=2))

hms_expanded_svm_private = final_pipeline

print("\n=== FINAL SVM RESULTS ===")
print("CV Macro F1:", round(search.best_score_, 6))
print("Best parameters:", selected_params)
print("Final probabilities available: True")
print("Private checkpoint saved: True")
print("Independent test evaluated: False")
print("STEP 22 COMPLETE")

# ============================================================================
# PART 4 — OUT-OF-FOLD ENSEMBLES | STEP 23A
# Purpose: Generate or restore SVM out-of-fold class probabilities with fold and fingerprint checks.
# ============================================================================
import json
import hashlib
import gc
from pathlib import Path

import numpy as np
import joblib

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

print("=" * 60)
print("STEP 23A: HMS EXPANDED — SVM OOF CHECKPOINTS")
print("=" * 60)

# ---------------------------------------------
# 1. Verify original population and split
# ---------------------------------------------

EXPECTED_DEV_FINGERPRINT = (
    "ca3284aec3ab6e2094cbaf1e9c781d5151b460119617cba4d8f7859cee277cb5"
)

def index_fingerprint(index):
    h = hashlib.sha256()
    for value in index:
        h.update(str(value).encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()

X = X_dev_expanded_private
y = y_dev_expanded_private

assert X.shape == (48878, 74)
assert len(y) == 48878
assert X.index.equals(y.index)

dev_fp = index_fingerprint(X.index)
assert dev_fp == EXPECTED_DEV_FINGERPRINT, (
    "STOP: Development split does not match "
    "the original HMS Comparable split."
)

expected_counts = {
    "High": 10923,
    "Low": 12318,
    "Medium": 25637
}

assert y.value_counts().to_dict() == expected_counts

# ---------------------------------------------
# 2. Verify frozen protocol and SVM checkpoint
# ---------------------------------------------

freeze = json.loads(Path(
    "/content/HMS_Expanded_OFFICIAL_PRIMARY_FREEZE.json"
).read_text())

assert freeze["official_methods_frozen"] is True

save_dir = Path(
    "/content/drive/MyDrive/"
    "HMS_Expanded_Private_Model_Checkpoints"
)

svm_path = save_dir / "SVM_model.joblib"
svm_result_path = (
    save_dir / "SVM_Development_Result.json"
)

assert svm_path.exists()
assert svm_result_path.exists()

svm_result = json.loads(
    svm_result_path.read_text()
)

assert svm_result["protocol_sha256"] == (
    freeze["protocol_sha256"]
)

# Load only your own trusted checkpoint.
svm_model = joblib.load(svm_path)

assert svm_model.named_steps["model"].probability is True

for parameter, value in svm_result[
    "best_parameters"
].items():
    assert svm_model.get_params()[parameter] == value

class_order = np.array(["High", "Low", "Medium"])

assert np.array_equal(
    svm_model.classes_,
    class_order
)

# ---------------------------------------------
# 3. Prepare fold-by-fold private checkpoints
# ---------------------------------------------

oof_dir = save_dir / "SVM_OOF_Private"
oof_dir.mkdir(parents=True, exist_ok=True)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

oof_prob = np.full(
    (len(X), len(class_order)),
    np.nan,
    dtype=np.float32
)

# ---------------------------------------------
# 4. Fit missing folds or load saved folds
# ---------------------------------------------

for fold_number, (train_pos, valid_pos) in enumerate(
    cv.split(X, y),
    start=1
):

    fold_path = oof_dir / (
        f"SVM_OOF_Fold_{fold_number}.npz"
    )

    print(
        f"\nFold {fold_number}/5",
        flush=True
    )

    if fold_path.exists():

        with np.load(
            fold_path,
            allow_pickle=False
        ) as saved:

            assert str(
                saved["protocol_sha256"].item()
            ) == freeze["protocol_sha256"]

            assert str(
                saved["dev_fingerprint"].item()
            ) == dev_fp

            assert np.array_equal(
                saved["valid_positions"],
                valid_pos
            )

            assert np.array_equal(
                saved["class_order"],
                class_order
            )

            probabilities = saved[
                "probabilities"
            ].copy()

        print("Valid saved fold found. Skipping fit.")

    else:

        print(
            "Fitting selected SVM on this "
            "training fold...",
            flush=True
        )

        fold_model = clone(svm_model)

        fold_model.fit(
            X.iloc[train_pos],
            y.iloc[train_pos]
        )

        assert np.array_equal(
            fold_model.classes_,
            class_order
        )

        probabilities = fold_model.predict_proba(
            X.iloc[valid_pos]
        ).astype(np.float32)

        assert probabilities.shape == (
            len(valid_pos), 3
        )

        assert np.isfinite(probabilities).all()

        assert np.allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1e-4
        )

        # Atomic checkpoint: a partially written
        # file must never count as a saved fold.
        temporary_path = fold_path.with_suffix(
            ".npz.tmp"
        )

        with temporary_path.open("wb") as f:
            np.savez_compressed(
                f,
                valid_positions=valid_pos,
                probabilities=probabilities,
                class_order=class_order,
                protocol_sha256=np.array(
                    freeze["protocol_sha256"]
                ),
                dev_fingerprint=np.array(dev_fp)
            )

        temporary_path.replace(fold_path)

        del fold_model
        gc.collect()

        print(
            "Fold fitted and privately checkpointed."
        )

    assert probabilities.shape == (
        len(valid_pos), 3
    )

    assert np.isfinite(probabilities).all()

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-4
    )

    oof_prob[valid_pos, :] = probabilities

    print(
        "Students validated in this fold:",
        len(valid_pos)
    )

# ---------------------------------------------
# 5. Verify complete OOF predictions
# ---------------------------------------------

assert np.isfinite(oof_prob).all()

assert oof_prob.shape == (48878, 3)

assert np.allclose(
    oof_prob.sum(axis=1),
    1.0,
    atol=1e-4
)

# Private memory only; no probabilities printed.
hms_expanded_svm_oof_private = oof_prob

safe_summary = {
    "stage": "SVM_OOF_COMPLETE",
    "folds_completed": 5,
    "development_students": 48878,
    "probability_columns": 3,
    "protocol_sha256": freeze["protocol_sha256"],
    "development_fingerprint_matches": True,
    "independent_test_evaluated": False
}

summary_path = (
    oof_dir / "SVM_OOF_Safe_Summary.json"
)

summary_path.write_text(
    json.dumps(safe_summary, indent=2)
)

print("\n" + "=" * 60)
print("SVM OOF FINAL STATUS")
print("=" * 60)
print("Completed folds: 5/5")
print("Development students covered: 48878")
print("Probability classes: 3")
print("Original split fingerprint: MATCHED")
print("SVM hyperparameters retuned: False")
print("Independent test evaluated: False")
print("All five folds checkpointed: True")
print("STEP 23A COMPLETE")

# ============================================================================
# STEP 23B.1 — CHECK ENSEMBLE INPUT AVAILABILITY
# Purpose: Confirm private development matrices, SVM probabilities and model checkpoints are ready.
# ============================================================================

from pathlib import Path
import numpy as np
import joblib

print("=" * 60)
print("STEP 23B.1: ENSEMBLE INPUT PREFLIGHT")
print("=" * 60)

required_objects = [
    "X_dev_expanded_private",
    "y_dev_expanded_private",
    "hms_expanded_svm_oof_private"
]

for name in required_objects:
    print(f"{name}: {'AVAILABLE' if name in globals() else 'MISSING'}")

assert all(name in globals() for name in required_objects), (
    "STOP: Required private development objects are missing."
)

X = X_dev_expanded_private
y = y_dev_expanded_private
svm_oof = np.asarray(hms_expanded_svm_oof_private)

assert len(X) == len(y) == 48878
assert svm_oof.shape == (48878, 3)
assert np.isfinite(svm_oof).all()
assert np.allclose(svm_oof.sum(axis=1), 1.0, atol=1e-5)

checkpoint_root = (
    Path("/content/drive/MyDrive")
    / "HMS_Expanded_Private_Model_Checkpoints"
)

assert checkpoint_root.exists(), "STOP: Checkpoint directory missing."

print("\nExisting model checkpoint filenames:")
for path in sorted(checkpoint_root.glob("*.joblib")):
    print(" -", path.name)

print("\nPreviously completed SVM OOF: VERIFIED")
print("Independent test evaluated in this cell: False")
print("Models fitted in this cell: 0")
print("STEP 23B.1 COMPLETE")

# ============================================================================
# STEP 23B.3 — GENERATE LR AND RF OUT-OF-FOLD PROBABILITIES
# Purpose: Refit selected LR/RF pipelines within development folds and save their validation probabilities privately.
# ============================================================================

print("=" * 60)
print("STEP 23B.3: LR AND RF OOF GENERATION")
print("=" * 60)

from pathlib import Path
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
import numpy as np
import joblib
import os

X = X_dev_expanded_private
y = y_dev_expanded_private

classes = np.array(["High", "Low", "Medium"])

assert len(X) == len(y) == 48878

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Preserve original row ordering.
# Positional slicing works for pandas and NumPy.
def subset_rows(data, indices):
    if hasattr(data, "iloc"):
        return data.iloc[indices]
    return data[indices]

checkpoint_root = Path(checkpoint_root)
assert checkpoint_root.is_dir()

oof_dir = checkpoint_root / "ensemble_oof"
oof_dir.mkdir(parents=True, exist_ok=True)

for model_name in ["LR", "RF"]:

    print("\n" + "=" * 60)
    print(f"MODEL: {model_name}")
    print("=" * 60)

    saved_model = joblib.load(
        checkpoint_root / f"{model_name}_model.joblib"
    )

    assert np.array_equal(saved_model.classes_, classes)
    assert saved_model.n_features_in_ == X.shape[1]

    oof = np.full(
        (len(X), len(classes)),
        np.nan,
        dtype=np.float64
    )

    validation_counts = np.zeros(len(X), dtype=int)

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y), start=1
    ):

        print(f"\nFold {fold}/5")

        fold_path = (
            oof_dir / f"{model_name}_fold_{fold}.joblib"
        )

        if fold_path.exists():
            print("Recovering checkpoint...")
            saved = joblib.load(fold_path)

            assert np.array_equal(
                saved["validation_indices"], val_idx
            )

            probabilities = saved["probabilities"]

        else:
            print("Fitting selected pipeline...")

            fold_model = clone(saved_model)

            fold_model.fit(
                subset_rows(X, train_idx),
                subset_rows(y, train_idx)
            )

            assert np.array_equal(
                fold_model.classes_, classes
            )

            probabilities = fold_model.predict_proba(
                subset_rows(X, val_idx)
            )

            assert probabilities.shape == (
                len(val_idx), 3
            )

            assert np.isfinite(probabilities).all()

            assert np.allclose(
                probabilities.sum(axis=1),
                1.0,
                atol=1e-5
            )

            temp_path = fold_path.with_suffix(".tmp")

            joblib.dump(
                {
                    "validation_indices": val_idx,
                    "probabilities": probabilities,
                    "classes": classes
                },
                temp_path
            )

            os.replace(temp_path, fold_path)

            print("Fold fitted and privately checkpointed.")

        assert np.array_equal(saved["classes"], classes) if fold_path.exists() and 'saved' in locals() and saved.get("classes") is not None else True
        assert probabilities.shape == (len(val_idx), 3)
        assert np.isfinite(probabilities).all()
        assert np.allclose(
            probabilities.sum(axis=1), 1.0, atol=1e-5
        )

        oof[val_idx] = probabilities
        validation_counts[val_idx] += 1

        print("Students validated:", len(val_idx))

    assert np.all(validation_counts == 1)
    assert np.isfinite(oof).all()

    joblib.dump(
        {
            "probabilities": oof,
            "classes": classes,
            "validation_counts": validation_counts
        },
        oof_dir / f"{model_name}_OOF_COMPLETE.joblib"
    )

    print(f"\n{model_name} OOF COMPLETE")
    print("Students covered:", len(oof))
    print("Folds completed: 5/5")

print("\n" + "=" * 60)
print("STEP 23B.3 COMPLETE")
print("Hyperparameters retuned: False")
print("Independent test evaluated: False")

# ============================================================================
# STEP 23B.4 — VALIDATE ENSEMBLE PROBABILITY MATRICES
# Purpose: Check classes, probability ranges, row counts and fold coverage for LR, RF and SVM.
# ============================================================================

import numpy as np
import joblib

print("=" * 60)
print("STEP 23B.4: ENSEMBLE OOF VALIDATION")
print("=" * 60)

expected_classes = np.array(["High", "Low", "Medium"])
n_students = 48878

oof_matrices = {}

for name in ["LR", "RF"]:
    path = oof_dir / f"{name}_OOF_COMPLETE.joblib"
    saved = joblib.load(path)

    probabilities = np.asarray(saved["probabilities"])
    counts = np.asarray(saved["validation_counts"])

    assert probabilities.shape == (n_students, 3)
    assert np.array_equal(saved["classes"], expected_classes)
    assert np.all(counts == 1)
    assert np.isfinite(probabilities).all()
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)
    assert np.allclose(
        probabilities.sum(axis=1), 1.0, atol=1e-5
    )

    oof_matrices[name] = probabilities

    print(f"{name}: VERIFIED")
    print(" Shape:", probabilities.shape)
    print(" Unique validation coverage:", np.all(counts == 1))
    print(" Classes:", list(saved["classes"]))

svm_probabilities = np.asarray(
    hms_expanded_svm_oof_private
)

assert svm_probabilities.shape == (n_students, 3)
assert np.isfinite(svm_probabilities).all()
assert np.all(
    (svm_probabilities >= 0) &
    (svm_probabilities <= 1)
)
assert np.allclose(
    svm_probabilities.sum(axis=1), 1.0, atol=1e-5
)

oof_matrices["SVM"] = svm_probabilities

print("SVM: VERIFIED")
print(" Shape:", svm_probabilities.shape)

print("\nENSEMBLE INPUT STATUS")
print("Models available:", list(oof_matrices.keys()))
print("Probability classes:", list(expected_classes))
print("Development students:", n_students)
print("All probability matrices numerically valid: True")
print("Independent test evaluated: False")
print("Models fitted: 0")
print("STEP 23B.4 COMPLETE")

# ============================================================================
# STEP 23B.5 — VERIFY LR/RF FOLD ALIGNMENT
# Purpose: Match saved fold positions against the original stratified cross-validation indices.
# ============================================================================
import numpy as np
import joblib
from sklearn.model_selection import StratifiedKFold

print("=" * 60)
print("STEP 23B.5: OOF FOLD ALIGNMENT VERIFICATION")
print("=" * 60)

expected_classes = np.array(["High", "Low", "Medium"])
n_students = 48878

assert len(X_dev_expanded_private) == n_students
assert len(y_dev_expanded_private) == n_students

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

expected_folds = list(
    cv.split(
        X_dev_expanded_private,
        y_dev_expanded_private
    )
)

for model_name in ["LR", "RF"]:

    print(f"\nChecking {model_name} fold alignment...")

    combined_indices = []

    for fold_number, (_, val_idx) in enumerate(
        expected_folds, start=1
    ):

        checkpoint = joblib.load(
            oof_dir /
            f"{model_name}_fold_{fold_number}.joblib"
        )

        saved_idx = np.asarray(
            checkpoint["validation_indices"]
        )

        saved_probabilities = np.asarray(
            checkpoint["probabilities"]
        )

        assert np.array_equal(saved_idx, val_idx), (
            f"{model_name} fold {fold_number}: "
            "validation indices mismatch"
        )

        assert saved_probabilities.shape == (
            len(val_idx), 3
        )

        if "classes" in checkpoint:
            assert np.array_equal(
                checkpoint["classes"],
                expected_classes
            )

        np.testing.assert_allclose(
            oof_matrices[model_name][val_idx],
            saved_probabilities,
            rtol=0,
            atol=0
        )

        combined_indices.extend(saved_idx.tolist())

        print(f" Fold {fold_number}: MATCHED")

    combined_indices = np.asarray(combined_indices)

    assert len(combined_indices) == n_students
    assert len(np.unique(combined_indices)) == n_students

    print(f"{model_name}: ALL FOLDS ALIGNED")

print("\nChecking SVM provenance...")

svm_alignment_verified = False

# The SVM array was generated in Step 23A.
# Its original fold-index checkpoints must be inspected
# before claiming full cross-model alignment.

print("SVM probability matrix: NUMERICALLY VERIFIED")
print("SVM fold-index provenance: NOT YET VERIFIED")

print("\n" + "=" * 60)
print("STEP 23B.5 STATUS")
print("=" * 60)

print("LR/RF fold alignment: verified if no assertions failed")
print("SVM fold alignment verified:", svm_alignment_verified)
print("Independent test evaluated: False")
print("Models fitted: 0")

print("\nSVM-related checkpoint filenames:")

for path in sorted(checkpoint_root.rglob("*")):
    if path.is_file() and "svm" in path.name.lower():
        print(" -", path.relative_to(checkpoint_root))

print("\nSTEP 23B.5 COMPLETE")

# ============================================================================
# STEP 23B.6 — INSPECT SVM FOLD CHECKPOINT STRUCTURE
# Purpose: Check the saved SVM out-of-fold arrays and metadata before full alignment verification.
# ============================================================================
import numpy as np
from pathlib import Path

print("=" * 60)
print("STEP 23B.6: SVM OOF CHECKPOINT INSPECTION")
print("=" * 60)

svm_dir = checkpoint_root / "SVM_OOF_Private"

assert svm_dir.is_dir(), "SVM checkpoint directory missing"

for fold in range(1, 6):

    path = svm_dir / f"SVM_OOF_Fold_{fold}.npz"

    assert path.exists(), (
        f"Missing SVM checkpoint for fold {fold}"
    )

    print(f"\nFold {fold}/5")

    with np.load(path, allow_pickle=False) as saved:

        print("Stored arrays:", saved.files)

        for key in saved.files:

            array = saved[key]

            print(
                f"  {key}: "
                f"shape={array.shape}, "
                f"dtype={array.dtype}"
            )

print("\n" + "=" * 60)
print("STEP 23B.6 COMPLETE")
print("Models fitted: 0")
print("Independent test evaluated: False")
print("Student-level values displayed: False")

# ============================================================================
# STEP 23B.7 — RECONSTRUCT AND VERIFY SVM OOF ALIGNMENT
# Purpose: Reassemble saved SVM fold predictions and confirm consistent positions, classes and protocol references.
# ============================================================================
import numpy as np

print("=" * 60)
print("STEP 23B.7: FINAL SVM ALIGNMENT VERIFICATION")
print("=" * 60)

expected_classes = np.array(["High", "Low", "Medium"])
n_students = 48878

reconstructed_svm = np.full(
    (n_students, 3),
    np.nan,
    dtype=np.float32
)

coverage = np.zeros(n_students, dtype=np.int32)
protocol_hashes = set()
development_hashes = set()

for fold_number, (_, expected_val_idx) in enumerate(
    expected_folds, start=1
):

    path = (
        svm_dir /
        f"SVM_OOF_Fold_{fold_number}.npz"
    )

    with np.load(path, allow_pickle=False) as saved:

        positions = saved["valid_positions"].copy()
        probabilities = saved["probabilities"].copy()
        classes = saved["class_order"].copy()

        protocol_hash = str(
            saved["protocol_sha256"].item()
        )

        development_hash = str(
            saved["dev_fingerprint"].item()
        )

    assert np.array_equal(
        positions, expected_val_idx
    ), f"SVM fold {fold_number}: positions mismatch"

    assert np.array_equal(
        classes, expected_classes
    ), f"SVM fold {fold_number}: class mismatch"

    assert probabilities.shape == (
        len(expected_val_idx), 3
    )

    assert np.isfinite(probabilities).all()
    assert np.all(
        (probabilities >= 0) &
        (probabilities <= 1)
    )

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-5
    )

    reconstructed_svm[positions] = probabilities
    coverage[positions] += 1

    protocol_hashes.add(protocol_hash)
    development_hashes.add(development_hash)

    print(f"SVM Fold {fold_number}/5: ALIGNED")

assert np.all(coverage == 1)
assert np.isfinite(reconstructed_svm).all()

np.testing.assert_allclose(
    reconstructed_svm,
    np.asarray(hms_expanded_svm_oof_private),
    rtol=1e-5,
    atol=1e-6
)

assert len(protocol_hashes) == 1, (
    "SVM checkpoint protocol hashes differ."
)

assert len(development_hashes) == 1, (
    "SVM development fingerprints differ."
)

protocol_value = next(iter(protocol_hashes))
development_value = next(iter(development_hashes))

assert len(protocol_value) == 64
assert len(development_value) == 64

print("\n" + "=" * 60)
print("STEP 23B.7 VERIFICATION RESULTS")
print("=" * 60)

print("SVM fold alignment: 5/5 MATCHED")
print("Development students covered:", n_students)
print("Unique validation coverage:", np.all(coverage == 1))
print("Assembled SVM OOF reproduced: True")
print("Class ordering: MATCHED")
print("Protocol hash consistent across folds: True")
print("Development fingerprint consistent across folds: True")

print("\nREFERENCE FINGERPRINT STATUS")
print(
    "Saved fingerprint internally consistent; "
    "comparison with original authoritative reference "
    "still required."
)

print("\nIndependent test evaluated: False")
print("Models fitted: 0")
print("STEP 23B.7 COMPLETE")

# ============================================================================
# STEP 23B.9 — COMPARE SVM PROTOCOL REFERENCES
# Purpose: Cross-check development, fold checkpoint and out-of-fold summary metadata.
# ============================================================================
import json
import numpy as np

print("=" * 60)
print("STEP 23B.9: FINAL PROTOCOL VERIFICATION")
print("=" * 60)

with open(
    checkpoint_root / "SVM_Development_Result.json",
    "r",
    encoding="utf-8"
) as f:
    development_summary = json.load(f)

with open(
    svm_dir / "SVM_OOF_Safe_Summary.json",
    "r",
    encoding="utf-8"
) as f:
    oof_summary = json.load(f)

original_protocol = development_summary["protocol_sha256"]
oof_protocol = oof_summary["protocol_sha256"]

assert original_protocol == oof_protocol, (
    "Development and OOF protocol hashes differ."
)

assert protocol_value == original_protocol, (
    "SVM fold protocol hash differs from development reference."
)

assert oof_summary["development_fingerprint_matches"] is True, (
    "Original development fingerprint was not confirmed."
)

assert oof_summary["folds_completed"] == 5

assert oof_summary["development_students"] == 48878

assert oof_summary["probability_columns"] == 3

assert oof_summary["independent_test_evaluated"] is False

assert development_summary["independent_test_evaluated"] is False

assert development_summary["development_n"] == 48878

print("Development protocol vs OOF summary: MATCHED")
print("SVM fold protocol vs development record: MATCHED")
print("Recorded development fingerprint check: PASSED")
print("Completed SVM folds: 5/5")
print("Development students: 48878")
print("Probability classes: 3")
print("Independent test evaluated: False")
print("Models fitted: 0")

print("\nSTEP 23B.9 COMPLETE")

# ============================================================================
# STEP 23B.10 — CONSTRUCT SOFT VOTING AND STACKING FEATURES
# Purpose: Average LR/RF/SVM probabilities for voting and concatenate them as stacking meta-features.
# ============================================================================
import numpy as np
import joblib
import os

print("=" * 60)
print("STEP 23B.10: ENSEMBLE CONSTRUCTION")
print("=" * 60)

classes = np.array(["High", "Low", "Medium"])

lr_oof = np.asarray(
    oof_matrices["LR"], dtype=np.float64
)

rf_oof = np.asarray(
    oof_matrices["RF"], dtype=np.float64
)

svm_oof = np.asarray(
    oof_matrices["SVM"], dtype=np.float64
)

for name, matrix in [
    ("LR", lr_oof),
    ("RF", rf_oof),
    ("SVM", svm_oof)
]:
    assert matrix.shape == (48878, 3), name
    assert np.isfinite(matrix).all(), name
    assert np.all((matrix >= 0) & (matrix <= 1)), name
    assert np.allclose(
        matrix.sum(axis=1), 1.0, atol=1e-5
    ), name

# Equal-weight Soft Voting:
# The arithmetic mean of all three probability vectors.
soft_voting_oof = (
    lr_oof + rf_oof + svm_oof
) / 3.0

assert soft_voting_oof.shape == (48878, 3)
assert np.isfinite(soft_voting_oof).all()
assert np.allclose(
    soft_voting_oof.sum(axis=1), 1.0, atol=1e-5
)

# Stacking meta-features:
# LR (3) + RF (3) + SVM (3) = 9 features.
stacking_X_oof = np.hstack([
    lr_oof,
    rf_oof,
    svm_oof
])

assert stacking_X_oof.shape == (48878, 9)
assert np.isfinite(stacking_X_oof).all()

feature_names = [
    f"{model}_{class_name}"
    for model in ["LR", "RF", "SVM"]
    for class_name in classes
]

# Save to the existing private ensemble directory.
artifacts = {
    "SoftVoting_OOF.joblib": {
        "probabilities": soft_voting_oof,
        "classes": classes,
        "base_models": ["LR", "RF", "SVM"],
        "weights": [1/3, 1/3, 1/3]
    },
    "Stacking_MetaFeatures_OOF.joblib": {
        "features": stacking_X_oof,
        "feature_names": feature_names,
        "classes": classes,
        "base_models": ["LR", "RF", "SVM"]
    }
}

for filename, artifact in artifacts.items():
    output_path = oof_dir / filename
    temp_path = output_path.with_suffix(".tmp")

    joblib.dump(artifact, temp_path)
    os.replace(temp_path, output_path)

    print("Saved:", filename)

print("\n" + "=" * 60)
print("STEP 23B.10 RESULTS")
print("=" * 60)

print("Soft Voting shape:", soft_voting_oof.shape)
print("Soft Voting weights:", [1/3, 1/3, 1/3])
print("Stacking feature shape:", stacking_X_oof.shape)
print("Stacking feature count:", len(feature_names))
print("Base models:", ["LR", "RF", "SVM"])
print("Class ordering:", list(classes))
print("Models fitted: 0")
print("Hyperparameters retuned: False")
print("Independent test evaluated: False")
print("STEP 23B.10 COMPLETE")

# ============================================================================
# STEP 23B.11 — FIT STACKING META-LEARNER
# Purpose: Fit the frozen Logistic Regression meta-model to development-only out-of-fold features.
# ============================================================================
import numpy as np
import joblib
import os

from sklearn.linear_model import LogisticRegression

print("=" * 60)
print("STEP 23B.11: STACKING META-MODEL FITTING")
print("=" * 60)

# Recover the saved OOF meta-features.
stacking_artifact = joblib.load(
    oof_dir / "Stacking_MetaFeatures_OOF.joblib"
)

X_meta = np.asarray(
    stacking_artifact["features"],
    dtype=np.float64
)

y_meta = np.asarray(y_dev_expanded_private)

classes = np.array(["High", "Low", "Medium"])

assert X_meta.shape == (48878, 9)
assert y_meta.shape == (48878,)
assert np.isfinite(X_meta).all()

assert np.array_equal(
    np.unique(y_meta), classes
), "Unexpected development target classes."

# Locked stacking meta-model configuration.
meta_model = LogisticRegression(
    C=1.0,
    class_weight="balanced",
    solver="lbfgs",
    penalty="l2",
    max_iter=1000,
    random_state=42
)

print("Meta-model: LogisticRegression")
print("C: 1.0")
print("Class weight: balanced")
print("Meta-features: 9")
print("Development students:", len(y_meta))

print("\nFitting meta-model on development OOF features...")

meta_model.fit(X_meta, y_meta)

assert np.array_equal(
    meta_model.classes_, classes
)

assert meta_model.n_features_in_ == 9

# Save the fitted meta-model privately.
output_path = oof_dir / "Stacking_MetaModel.joblib"
temp_path = output_path.with_suffix(".tmp")

joblib.dump(
    {
        "model": meta_model,
        "classes": classes,
        "feature_names": stacking_artifact["feature_names"],
        "base_models": ["LR", "RF", "SVM"],
        "passthrough": False
    },
    temp_path
)

os.replace(temp_path, output_path)

print("\n" + "=" * 60)
print("STEP 23B.11 RESULTS")
print("=" * 60)

print("Meta-model fitted: True")
print("Meta-model checkpoint saved: True")
print("Meta-feature count:", meta_model.n_features_in_)
print("Class ordering:", list(meta_model.classes_))
print("Passthrough: False")
print("Base-model hyperparameters retuned: False")
print("Independent test evaluated: False")
print("STEP 23B.11 COMPLETE")

# ============================================================================
# STEP 23B.12 — VERIFY THE SAVED ENSEMBLE ARTIFACTS
# Purpose: Check consistency of voting probabilities, stacking features and the fitted meta-model.
# ============================================================================
import joblib
import numpy as np
from sklearn.pipeline import Pipeline

print("=" * 60)
print("STEP 23B.12: FINAL ENSEMBLE INTEGRITY CHECK")
print("=" * 60)

expected_classes = np.array(
    ["High", "Low", "Medium"]
)

# 1. Verify Soft Voting artifact.
soft = joblib.load(
    oof_dir / "SoftVoting_OOF.joblib"
)

soft_probs = np.asarray(
    soft["probabilities"]
)

assert soft_probs.shape == (48878, 3)
assert np.isfinite(soft_probs).all()
assert np.all((soft_probs >= 0) & (soft_probs <= 1))
assert np.allclose(
    soft_probs.sum(axis=1), 1.0, atol=1e-5
)
assert np.array_equal(
    soft["classes"], expected_classes
)
assert soft["base_models"] == ["LR", "RF", "SVM"]
assert np.allclose(soft["weights"], [1/3] * 3)

print("Soft Voting artifact: VERIFIED")

# 2. Verify Stacking meta-features.
stacking = joblib.load(
    oof_dir / "Stacking_MetaFeatures_OOF.joblib"
)

meta_features = np.asarray(
    stacking["features"]
)

assert meta_features.shape == (48878, 9)
assert np.isfinite(meta_features).all()
assert len(stacking["feature_names"]) == 9
assert np.array_equal(
    stacking["classes"], expected_classes
)
assert stacking["base_models"] == ["LR", "RF", "SVM"]

np.testing.assert_allclose(
    meta_features,
    np.hstack([
        oof_matrices["LR"],
        oof_matrices["RF"],
        oof_matrices["SVM"]
    ]),
    rtol=1e-12,
    atol=1e-12
)

print("Stacking meta-feature artifact: VERIFIED")

# 3. Verify fitted meta-model.
meta_artifact = joblib.load(
    oof_dir / "Stacking_MetaModel.joblib"
)

meta_model = meta_artifact["model"]

assert meta_model.n_features_in_ == 9
assert np.array_equal(
    meta_model.classes_, expected_classes
)
assert meta_artifact["passthrough"] is False
assert meta_artifact["feature_names"] == stacking["feature_names"]
assert meta_artifact["base_models"] == ["LR", "RF", "SVM"]

assert meta_model.get_params()["C"] == 1.0
assert meta_model.get_params()["class_weight"] == "balanced"

print("Fitted Stacking meta-model: VERIFIED")

# 4. Verify base pipelines.
for name in ["LR", "RF", "SVM"]:

    model = joblib.load(
        checkpoint_root / f"{name}_model.joblib"
    )

    assert isinstance(model, Pipeline)
    assert "preprocessor" in model.named_steps
    assert "model" in model.named_steps

    assert np.array_equal(
        model.classes_, expected_classes
    )

    assert model.n_features_in_ == 74

    assert hasattr(
        model.named_steps["model"], "predict_proba"
    )

    print(f"{name} full-development pipeline: VERIFIED")

print("\n" + "=" * 60)
print("STEP 23B.12 FINAL STATUS")
print("=" * 60)

print("Soft Voting artifact: READY")
print("Stacking meta-features: READY")
print("Stacking meta-model: READY")
print("Base pipelines: 3/3 VERIFIED")
print("Hyperparameters retuned: False")
print("Models fitted in this step: 0")
print("Independent test evaluated: False")
print("STEP 23B.12 COMPLETE")

# ============================================================================
# STEP 23B.13 — FINAL ENSEMBLE READINESS CHECK
# Purpose: Confirm required ensemble checkpoints and class ordering before independent evaluation.
# ============================================================================
import json
import joblib
import sklearn
import numpy as np
from pathlib import Path

print("=" * 60)
print("STEP 23B.13: FINAL ENSEMBLE READINESS")
print("=" * 60)

expected_classes = np.array(["High", "Low", "Medium"])

required_files = [
    checkpoint_root / "LR_model.joblib",
    checkpoint_root / "RF_model.joblib",
    checkpoint_root / "SVM_model.joblib",
    oof_dir / "SoftVoting_OOF.joblib",
    oof_dir / "Stacking_MetaFeatures_OOF.joblib",
    oof_dir / "Stacking_MetaModel.joblib"
]

for path in required_files:
    assert path.is_file(), f"Missing: {path.name}"
    print(f"Available: {path.name}")

print("\nMODEL INFERENCE CONTRACT")

for name in ["LR", "RF", "SVM"]:
    model = joblib.load(
        checkpoint_root / f"{name}_model.joblib"
    )

    assert np.array_equal(
        model.classes_, expected_classes
    )

    assert model.n_features_in_ == 74
    assert callable(model.predict_proba)

    print(
        f"{name}: 74 input features, "
        "3 aligned probability outputs"
    )

meta = joblib.load(
    oof_dir / "Stacking_MetaModel.joblib"
)

assert meta["model"].n_features_in_ == 9
assert np.array_equal(
    meta["model"].classes_, expected_classes
)

assert meta["base_models"] == ["LR", "RF", "SVM"]
assert meta["passthrough"] is False

print("\nStacking meta-model: 9 input features")
print("Meta-feature order: LR → RF → SVM")
print("Class order: High → Low → Medium")

print("\nEnvironment")
print("scikit-learn:", sklearn.__version__)
print("NumPy:", np.__version__)

print("\n" + "=" * 60)
print("FINAL READINESS STATUS")
print("=" * 60)
print("Required artifacts available: 6/6")
print("Base inference contracts: VERIFIED")
print("Stacking inference contract: VERIFIED")
print("Models fitted: 0")
print("Independent test evaluated: False")
print("STEP 23B.13 COMPLETE")

# ============================================================================
# PART 5 — MODEL REGISTRATION AND PROVENANCE | STEP 24A
# Purpose: Record the frozen model and ensemble artifact locations for the later evaluation stage.
# ============================================================================
import json
import hashlib
import os
from datetime import datetime, timezone

print("=" * 60)
print("STEP 24A: FINAL EVALUATION MANIFEST")
print("=" * 60)

model_paths = {
    "LR": checkpoint_root / "LR_model.joblib",
    "RF": checkpoint_root / "RF_model.joblib",
    "SVM": checkpoint_root / "SVM_model.joblib",
    "SoftVoting": oof_dir / "SoftVoting_OOF.joblib",
    "StackingMetaFeatures": oof_dir / "Stacking_MetaFeatures_OOF.joblib",
    "StackingMetaModel": oof_dir / "Stacking_MetaModel.joblib"
}

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

artifact_hashes = {}

for name, path in model_paths.items():
    assert path.is_file(), f"Missing artifact: {name}"
    artifact_hashes[name] = sha256_file(path)
    print(f"{name}: SHA-256 recorded")

manifest = {
    "stage": "HMS Expanded Final Evaluation",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "development_n": 48878,
    "class_order": ["High", "Low", "Medium"],
    "base_models": ["DT", "GNB", "KNN", "LR", "RF", "SVM"],
    "ensembles": ["SoftVoting", "Stacking"],
    "soft_voting_members": ["LR", "RF", "SVM"],
    "soft_voting_weights": [1/3, 1/3, 1/3],
    "stacking_meta_model": "LogisticRegression",
    "stacking_C": 1.0,
    "stacking_class_weight": "balanced",
    "stacking_passthrough": False,
    "primary_metric": "macro_f1",
    "secondary_metrics": [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "weighted_f1",
        "confusion_matrix"
    ],
    "independent_test_evaluated_at_freeze": False,
    "artifact_sha256": artifact_hashes
}

manifest_path = (
    checkpoint_root / "HMS_Final_Evaluation_Manifest.json"
)

assert not manifest_path.exists(), (
    "A frozen manifest already exists. "
    "Stop rather than overwrite it."
)

temporary_path = manifest_path.with_suffix(".tmp")

with open(temporary_path, "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)

os.replace(temporary_path, manifest_path)

print("\n" + "=" * 60)
print("STEP 24A STATUS")
print("=" * 60)
print("Manifest created: True")
print("Tracked artifacts:", len(artifact_hashes))
print("Individual models declared: 6")
print("Ensembles declared: 2")
print("Primary metric: macro_f1")
print("Independent test evaluated: False")
print("STEP 24A COMPLETE")

# ============================================================================
# STEP 24B — HISTORICAL FIRST MODEL-REGISTRY ATTEMPT
# Purpose: Preserve the initial registry logic for provenance; its text-label expectation conflicts with integer-encoded KNN.
# ============================================================================
import json
import hashlib
import os
import joblib
import numpy as np
from pathlib import Path

print("=" * 60)
print("STEP 24B: COMPLETE MODEL ARTIFACT REGISTRY")
print("=" * 60)

expected_classes = np.array(["High", "Low", "Medium"])

model_names = ["DT", "GNB", "KNN", "LR", "RF", "SVM"]

manifest_path = (
    checkpoint_root / "HMS_Final_Evaluation_Manifest.json"
)

assert manifest_path.is_file(), "Original manifest missing"

with open(manifest_path, "r", encoding="utf-8") as f:
    original_manifest = json.load(f)

assert original_manifest["independent_test_evaluated_at_freeze"] is False
assert original_manifest["base_models"] == model_names

def calculate_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024), b""
        ):
            digest.update(chunk)
    return digest.hexdigest()

# Ensure none of the original six artifact hashes changed.
for name, old_hash in original_manifest[
    "artifact_sha256"
].items():

    if name in model_names:
        path = checkpoint_root / f"{name}_model.joblib"
    else:
        filename_map = {
            "SoftVoting": "SoftVoting_OOF.joblib",
            "StackingMetaFeatures":
                "Stacking_MetaFeatures_OOF.joblib",
            "StackingMetaModel":
                "Stacking_MetaModel.joblib"
        }
        path = oof_dir / filename_map[name]

    assert calculate_sha256(path) == old_hash, (
        f"Frozen artifact changed: {name}"
    )

print("Original six artifact hashes: UNCHANGED")

registry = {}

for name in model_names:

    path = checkpoint_root / f"{name}_model.joblib"

    assert path.is_file(), f"Missing checkpoint: {name}"

    model = joblib.load(path)

    assert hasattr(model, "predict_proba"), (
        f"{name} does not support probability prediction"
    )

    assert np.array_equal(model.classes_, expected_classes), (
        f"{name}: class-order mismatch"
    )

    assert model.n_features_in_ == 74, (
        f"{name}: unexpected input feature count"
    )

    registry[name] = {
        "filename": path.name,
        "sha256": calculate_sha256(path),
        "input_features": 74,
        "class_order": expected_classes.tolist()
    }

    print(f"{name}: VERIFIED")

supplement = {
    "stage": "HMS Expanded Final Evaluation",
    "parent_manifest_sha256":
        calculate_sha256(manifest_path),
    "model_registry": registry,
    "independent_test_evaluated": False
}

output_path = (
    checkpoint_root /
    "HMS_Final_Evaluation_Model_Registry.json"
)

assert not output_path.exists(), (
    "Model registry already exists; refusing to overwrite."
)

temp_path = output_path.with_suffix(".tmp")

with open(temp_path, "w", encoding="utf-8") as f:
    json.dump(supplement, f, indent=2)

os.replace(temp_path, output_path)

print("\n" + "=" * 60)
print("STEP 24B FINAL STATUS")
print("=" * 60)

print("Original manifest preserved: True")
print("Previously frozen artifacts unchanged: True")
print("Individual model checkpoints verified: 6/6")
print("Model registry saved: True")
print("Independent test evaluated: False")
print("Models fitted: 0")
print("STEP 24B COMPLETE")

# ============================================================================
# STEP 24B.1 — DIAGNOSE KNN CLASS LABELS
# Purpose: Inspect KNN checkpoint class ordering after the first registry attempt.
# ============================================================================
import joblib
import numpy as np

print("=" * 60)
print("STEP 24B.1: KNN CLASS-ORDER DIAGNOSTIC")
print("=" * 60)

expected_classes = np.array(["High", "Low", "Medium"])

knn = joblib.load(
    checkpoint_root / "KNN_model.joblib"
)

actual_classes = np.asarray(knn.classes_)

print("Model type:", type(knn).__name__)
print("Expected classes:", expected_classes.tolist())
print("Saved KNN classes:", actual_classes.tolist())

print("\nClass verification:")
print(
    "Exact order matches:",
    np.array_equal(actual_classes, expected_classes)
)

print(
    "Same class labels:",
    set(actual_classes.tolist()) ==
    set(expected_classes.tolist())
)

print("Number of classes:", len(actual_classes))

if (
    len(actual_classes) == len(expected_classes)
    and set(actual_classes.tolist()) ==
        set(expected_classes.tolist())
):
    reorder_indices = [
        actual_classes.tolist().index(label)
        for label in expected_classes
    ]

    print("\nDiagnosis: CLASS ORDER DIFFERENCE ONLY")
    print("Reordering indices:", reorder_indices)
    print("Checkpoint modification required: False")

else:
    print("\nDiagnosis: CLASS LABEL MISMATCH")
    print("STOP: Further investigation required.")

print("\nModels fitted: 0")
print("Independent test evaluated: False")
print("STEP 24B.1 COMPLETE")

# ============================================================================
# STEP 24B.2 — INVESTIGATE KNN TARGET ENCODING
# Purpose: Compare checkpoint classes with the intended risk labels and search for the recovery mapping.
# ============================================================================
import joblib
import numpy as np

print("=" * 60)
print("STEP 24B.2: KNN TARGET ENCODING INVESTIGATION")
print("=" * 60)

knn = joblib.load(
    checkpoint_root / "KNN_model.joblib"
)

print("\n1. KNN PIPELINE STRUCTURE")

print("Pipeline steps:")

for name, step in knn.steps:
    print(f" - {name}: {type(step).__name__}")

print("\n2. KNN TARGET CLASSES")
print("Saved classes:", knn.classes_.tolist())

print("\n3. POTENTIAL ENCODERS IN MEMORY")

encoder_names = [
    "label_encoder",
    "target_encoder",
    "le",
    "y_encoder",
    "class_encoder",
    "label_encoder_private",
    "hms_label_encoder_private"
]

found_encoders = 0

for name in encoder_names:

    if name in globals():

        obj = globals()[name]

        print(f"\nFound object: {name}")
        print("Type:", type(obj).__name__)

        if hasattr(obj, "classes_"):
            print(
                "Encoder classes:",
                np.asarray(obj.classes_).tolist()
            )
            found_encoders += 1

        elif hasattr(obj, "categories_"):
            print(
                "Encoder categories:",
                [
                    np.asarray(c).tolist()
                    for c in obj.categories_
                ]
            )
            found_encoders += 1

print("\n4. SAVED MODEL METADATA")

print("KNN input features:", knn.n_features_in_)
print("KNN final estimator:", type(knn.steps[-1][1]).__name__)

print("\n" + "=" * 60)
print("STEP 24B.2 COMPLETE")
print("Recognised encoder objects found:", found_encoders)
print("Models fitted: 0")
print("Independent test evaluated: False")

# ============================================================================
# STEP 24B.3 — DISCOVER KNN LABEL MAPPING
# Purpose: Trace the numeric-to-text KNN class correspondence without retraining.
# ============================================================================
import numpy as np

print("=" * 60)
print("STEP 24B.3: KNN LABEL-MAPPING DISCOVERY")
print("=" * 60)

# 1. Inspect development target metadata only.
y_dev = np.asarray(y_dev_expanded_private)

print("\n1. DEVELOPMENT TARGET STRUCTURE")
print("Target shape:", y_dev.shape)
print("Target dtype:", y_dev.dtype)
print("Unique target classes:", np.unique(y_dev).tolist())

# 2. Inspect fitted KNN estimator class metadata.
print("\n2. KNN FITTED CLASS INFORMATION")

knn_estimator = knn.named_steps["model"]

print("Estimator:", type(knn_estimator).__name__)
print("Classes:", knn_estimator.classes_.tolist())

# 3. Discover possible target-mapping objects by name.
print("\n3. POSSIBLE ENCODING OBJECTS")

keywords = [
    "encoder",
    "mapping",
    "class_map",
    "label_map",
    "target_map"
]

candidate_names = [
    name for name in globals()
    if not name.startswith("_")
    and any(keyword in name.lower() for keyword in keywords)
]

for name in sorted(candidate_names):
    obj = globals()[name]

    print(f"{name}: {type(obj).__name__}")

    if hasattr(obj, "classes_"):
        print("  classes:", np.asarray(obj.classes_).tolist())

    if isinstance(obj, dict):
        if len(obj) <= 10 and all(
            isinstance(k, (str, int, np.integer))
            for k in obj.keys()
        ):
            print("  dictionary keys:", list(obj.keys()))

print("\n4. EXPERIMENT STATUS")
print("Models fitted: 0")
print("Independent test evaluated: False")
print("Checkpoint modified: False")
print("STEP 24B.3 COMPLETE")

# ============================================================================
# STEP 24B.4 — VERIFY THE RECOVERED KNN ENCODER
# Purpose: Confirm the expected text class names and integer coding.
# ============================================================================
import numpy as np
from sklearn.preprocessing import LabelEncoder

print("=" * 60)
print("STEP 24B.4: KNN LABEL ENCODING VERIFICATION")
print("=" * 60)

expected_classes = np.array(["High", "Low", "Medium"])

assert isinstance(encoder, LabelEncoder), (
    "The discovered encoder is not a LabelEncoder."
)

assert np.array_equal(
    encoder.classes_,
    expected_classes
), "Encoder class order differs from expected."

encoded = encoder.transform(expected_classes)
decoded = encoder.inverse_transform(
    np.array([0, 1, 2])
)

assert np.array_equal(encoded, [0, 1, 2])
assert np.array_equal(decoded, expected_classes)

assert np.array_equal(
    knn.classes_,
    [0, 1, 2]
)

print("\nVERIFIED ENCODER MAPPING")

for number, label in enumerate(decoded):
    print(f"{number} -> {label}")

print("\nKNN model classes:", knn.classes_.tolist())
print("Encoder mapping matches KNN class values: True")

print("\nOriginal KNN training-code linkage:")
print("NOT YET INDEPENDENTLY VERIFIED")

print("\nModels fitted: 0")
print("Checkpoint modified: False")
print("Independent test evaluated: False")
print("STEP 24B.4 COMPLETE")

# ============================================================================
# STEP 24B.5 — CHECK KNN MAPPING PROVENANCE
# Purpose: Identify the saved mapping and document its source.
# ============================================================================
from pathlib import Path
import json

print("=" * 60)
print("STEP 24B.5: KNN MAPPING PROVENANCE")
print("=" * 60)

if "mapping_path" not in globals():
    print("Mapping path variable: NOT FOUND")
else:
    path = Path(mapping_path)

    print("Mapping filename:", path.name)
    print("Mapping file exists:", path.is_file())

    if path.is_file():

        print("File extension:", path.suffix.lower())

        if path.suffix.lower() == ".json":

            with open(path, "r", encoding="utf-8") as f:
                mapping_data = json.load(f)

            print("Mapping structure:", type(mapping_data).__name__)

            if isinstance(mapping_data, dict):
                print("Mapping fields:", sorted(mapping_data.keys()))

                for key, value in mapping_data.items():
                    if any(term in key.lower() for term in [
                        "class", "label", "mapping", "encoder"
                    ]):
                        print(f"{key}: {value}")

        else:
            print(
                "Non-JSON artifact detected. "
                "No contents loaded automatically."
            )

print("\nModels fitted: 0")
print("Checkpoint modified: False")
print("Independent test evaluated: False")
print("STEP 24B.5 COMPLETE")

# ============================================================================
# STEP 24B.6 — VERIFY THE SAVED KNN MAPPING
# Purpose: Validate the stored integer-to-risk-class mapping against the original encoder.
# ============================================================================
import json
import numpy as np
from pathlib import Path

print("=" * 60)
print("STEP 24B.6: SAVED KNN MAPPING VERIFICATION")
print("=" * 60)

path = Path(mapping_path)

assert path.is_file(), "KNN mapping file missing"

with open(path, "r", encoding="utf-8") as f:
    mapping = json.load(f)

expected_mapping = {
    "0": "High",
    "1": "Low",
    "2": "Medium"
}

assert isinstance(mapping, dict)
assert mapping == expected_mapping, (
    "Saved KNN mapping differs from expected labels."
)

assert np.array_equal(
    knn.classes_,
    [0, 1, 2]
)

assert np.array_equal(
    encoder.inverse_transform([0, 1, 2]),
    ["High", "Low", "Medium"]
)

print("Saved mapping file: VERIFIED")
print("KNN encoded classes: MATCHED")
print("Fitted encoder mapping: MATCHED")

for key, value in mapping.items():
    print(f"{key} -> {value}")

print("\nCheckpoint modified: False")
print("Models fitted: 0")
print("Independent test evaluated: False")
print("STEP 24B.6 COMPLETE")

# ============================================================================
# STEP 24B.7 — CREATE THE CORRECTED SIX-MODEL REGISTRY
# Purpose: Register the frozen checkpoints while handling KNN numeric classes correctly.
# ============================================================================
import json
import hashlib
import os
import joblib
import numpy as np
from pathlib import Path

print("=" * 60)
print("STEP 24B.7: COMPLETE SIX-MODEL REGISTRY")
print("=" * 60)

expected_classes = ["High", "Low", "Medium"]
model_names = ["DT", "GNB", "KNN", "LR", "RF", "SVM"]

manifest_path = (
    checkpoint_root / "HMS_Final_Evaluation_Manifest.json"
)

registry_path = (
    checkpoint_root / "HMS_Final_Evaluation_Model_Registry.json"
)

def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(chunk)
    return digest.hexdigest()

assert manifest_path.is_file()
assert not registry_path.exists(), (
    "Registry already exists. Do not overwrite it."
)

with open(manifest_path, "r", encoding="utf-8") as f:
    manifest = json.load(f)

assert manifest["base_models"] == model_names
assert manifest["class_order"] == expected_classes
assert manifest["independent_test_evaluated_at_freeze"] is False

# Verify all previously frozen artifact hashes.
artifact_paths = {
    "LR": checkpoint_root / "LR_model.joblib",
    "RF": checkpoint_root / "RF_model.joblib",
    "SVM": checkpoint_root / "SVM_model.joblib",
    "SoftVoting": oof_dir / "SoftVoting_OOF.joblib",
    "StackingMetaFeatures":
        oof_dir / "Stacking_MetaFeatures_OOF.joblib",
    "StackingMetaModel":
        oof_dir / "Stacking_MetaModel.joblib"
}

assert set(manifest["artifact_sha256"]) == set(artifact_paths)

for name, path in artifact_paths.items():
    assert file_sha256(path) == manifest["artifact_sha256"][name], (
        f"Frozen artifact changed: {name}"
    )

print("Original six artifact hashes: UNCHANGED")

# Verify the authoritative saved KNN mapping.
mapping_file = Path(mapping_path)
assert mapping_file.is_file()

with open(mapping_file, "r", encoding="utf-8") as f:
    knn_mapping = json.load(f)

assert knn_mapping == {
    "0": "High",
    "1": "Low",
    "2": "Medium"
}

registry = {}

for name in model_names:
    path = checkpoint_root / f"{name}_model.joblib"
    assert path.is_file()

    model = joblib.load(path)
    actual_classes = np.asarray(model.classes_).tolist()

    assert model.n_features_in_ == 74
    assert callable(model.predict_proba)

    if name == "KNN":
        assert actual_classes == [0, 1, 2]
        decoded_classes = [
            knn_mapping[str(value)]
            for value in actual_classes
        ]
    else:
        decoded_classes = actual_classes

    assert decoded_classes == expected_classes, (
        f"{name}: unresolved label order"
    )

    registry[name] = {
        "filename": path.name,
        "sha256": file_sha256(path),
        "input_features": 74,
        "stored_classes": actual_classes,
        "decoded_classes": decoded_classes,
        "label_mapping": (
            knn_mapping if name == "KNN" else None
        )
    }

    print(f"{name}: VERIFIED")

supplement = {
    "stage": "HMS Expanded Final Evaluation",
    "parent_manifest_sha256": file_sha256(manifest_path),
    "model_registry": registry,
    "knn_mapping_file": mapping_file.name,
    "knn_mapping_sha256": file_sha256(mapping_file),
    "knn_training_mapping_provenance":
        "Mapping agreement verified; original training linkage not independently established",
    "independent_test_evaluated": False
}

temporary_path = registry_path.with_suffix(".tmp")

with open(temporary_path, "w", encoding="utf-8") as f:
    json.dump(supplement, f, indent=2)

os.replace(temporary_path, registry_path)

# Verify the saved registry can be reopened.
with open(registry_path, "r", encoding="utf-8") as f:
    recovered = json.load(f)

assert len(recovered["model_registry"]) == 6
assert recovered["parent_manifest_sha256"] == file_sha256(
    manifest_path
)

print("\n" + "=" * 60)
print("STEP 24B.7 FINAL STATUS")
print("=" * 60)
print("Original manifest preserved: True")
print("Frozen artifact hashes unchanged: True")
print("Individual models registered: 6/6")
print("KNN encoding handled: True")
print("KNN original checkpoint preserved: True")
print("Model registry saved: True")
print("Models fitted: 0")
print("Independent test evaluated: False")
print("STEP 24B.7 COMPLETE")

# ============================================================================
# STEP 24C.1 — INSPECT METHODOLOGY METADATA
# Purpose: Read summary-file metadata to verify protocol provenance; this is a diagnostic audit.
# ============================================================================
import json

print("=" * 60)
print("STEP 24C.1: FINAL METHODOLOGY METADATA AUDIT")
print("=" * 60)

files_to_check = {
    "Original SVM Development": (
        checkpoint_root / "SVM_Development_Result.json"
    ),
    "Non-SVM Development": (
        checkpoint_root / "Non_SVM_Development_Summary.json"
    ),
    "Final Evaluation Manifest": (
        checkpoint_root / "HMS_Final_Evaluation_Manifest.json"
    ),
    "Model Registry": (
        checkpoint_root / "HMS_Final_Evaluation_Model_Registry.json"
    )
}

keywords = [
    "metric",
    "scor",
    "split",
    "protocol",
    "target",
    "label",
    "class",
    "seed",
    "fold",
    "test",
    "preprocess",
    "development"
]

for title, path in files_to_check.items():

    print(f"\n{'-' * 50}")
    print(title)
    print("-" * 50)

    assert path.is_file(), f"Missing metadata: {path.name}"

    with open(path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    assert isinstance(metadata, dict)

    for key, value in metadata.items():

        if any(word in key.lower() for word in keywords):

            if isinstance(value, (str, int, float, bool)):
                if "sha256" in key.lower():
                    print(f"{key}: SHA-256 present")
                else:
                    print(f"{key}: {value}")

            elif isinstance(value, list):
                if len(value) <= 12:
                    print(f"{key}: {value}")
                else:
                    print(f"{key}: list ({len(value)} entries)")

            else:
                print(f"{key}: {type(value).__name__}")

print("\n" + "=" * 60)
print("STEP 24C.1 COMPLETE")
print("=" * 60)
print("Models fitted: 0")
print("Independent test evaluated: False")
print("Frozen artifacts modified: False")

# ============================================================================
# STEP 24C.2 — CROSS-MODEL PROTOCOL CONSISTENCY
# Purpose: Compare saved protocol references across the individual development models.
# ============================================================================
import json

print("=" * 60)
print("STEP 24C.2: CROSS-MODEL PROTOCOL AUDIT")
print("=" * 60)

with open(
    checkpoint_root / "SVM_Development_Result.json",
    "r", encoding="utf-8"
) as f:
    svm_summary = json.load(f)

with open(
    checkpoint_root / "Non_SVM_Development_Summary.json",
    "r", encoding="utf-8"
) as f:
    non_svm_summary = json.load(f)

with open(
    checkpoint_root / "HMS_Final_Evaluation_Manifest.json",
    "r", encoding="utf-8"
) as f:
    manifest = json.load(f)

with open(
    checkpoint_root / "HMS_Final_Evaluation_Model_Registry.json",
    "r", encoding="utf-8"
) as f:
    registry = json.load(f)

print("\n1. PROTOCOL HASH COMPARISON")

svm_hash = svm_summary["protocol_sha256"]
non_svm_hash = non_svm_summary["protocol_sha256"]

assert isinstance(svm_hash, str) and len(svm_hash) == 64
assert isinstance(non_svm_hash, str) and len(non_svm_hash) == 64

protocol_match = svm_hash == non_svm_hash

print("SVM protocol hash: PRESENT")
print("Non-SVM protocol hash: PRESENT")
print("Protocol hashes identical:", protocol_match)

# Differences may represent model-specific protocols.
# Do not automatically reject or assume equivalence.

print("\n2. EVALUATION METRICS")

expected_primary = "macro_f1"

expected_secondary = [
    "accuracy",
    "macro_precision",
    "macro_recall",
    "weighted_f1",
    "confusion_matrix"
]

assert manifest["primary_metric"] == expected_primary
assert manifest["secondary_metrics"] == expected_secondary

print("Primary metric:", manifest["primary_metric"])
print("Secondary metrics:", manifest["secondary_metrics"])
print("Manifest metric configuration: VERIFIED")
print("Original-methodology agreement: NOT YET VERIFIED")

print("\n3. MODEL REGISTRY")

expected_models = ["DT", "GNB", "KNN", "LR", "RF", "SVM"]

assert sorted(registry["model_registry"]) == sorted(
    expected_models
)

assert manifest["base_models"] == expected_models

print("Registered individual models: 6/6")
print("Declared ensembles:", manifest["ensembles"])

print("\n4. INDEPENDENT TEST SAFEGUARD")

assert svm_summary["independent_test_evaluated"] is False
assert non_svm_summary["independent_test_evaluated"] is False
assert manifest["independent_test_evaluated_at_freeze"] is False
assert registry["independent_test_evaluated"] is False

print("Recorded independent test evaluation: False")

print("\n" + "=" * 60)
print("STEP 24C.2 RESULTS")
print("=" * 60)

print("Cross-model protocol hashes identical:", protocol_match)
print("Model registry: VERIFIED")
print("Frozen metric manifest: VERIFIED")
print("Models fitted: 0")
print("Independent test evaluated: False")
print("STEP 24C.2 COMPLETE")

# ============================================================================
# STEP 24C.3 — TRAINING PROVENANCE FIELD DISCOVERY
# Purpose: Identify available source and method metadata in saved result files.
# ============================================================================
import json

print("=" * 60)
print("STEP 24C.3: TRAINING PROVENANCE DISCOVERY")
print("=" * 60)

sources = {
    "SVM Development": (
        checkpoint_root / "SVM_Development_Result.json"
    ),
    "Non-SVM Development": (
        checkpoint_root / "Non_SVM_Development_Summary.json"
    ),
    "SVM OOF Summary": (
        svm_dir / "SVM_OOF_Safe_Summary.json"
    ),
    "Final Evaluation Manifest": (
        checkpoint_root / "HMS_Final_Evaluation_Manifest.json"
    )
}

for title, path in sources.items():
    print("\n" + "-" * 50)
    print(title)
    print("-" * 50)

    with open(path, "r", encoding="utf-8") as f:
        record = json.load(f)

    print("Available metadata fields:")

    for key in sorted(record.keys()):
        print(" -", key)

    print("\nTraining/protocol evidence:")

    for key, value in record.items():
        lower = key.lower()

        if any(term in lower for term in [
            "training",
            "fitted",
            "development",
            "split",
            "selection",
            "protocol",
            "test",
            "preprocess",
            "metric"
        ]):
            if isinstance(value, bool):
                print(f" {key}: {value}")
            elif isinstance(value, (int, float)):
                print(f" {key}: {value}")
            elif isinstance(value, str):
                if len(value) == 64:
                    print(f" {key}: SHA-256 PRESENT")
                elif len(value) <= 100:
                    print(f" {key}: {value}")
                else:
                    print(f" {key}: text metadata present")
            else:
                print(f" {key}: {type(value).__name__}")

print("\n" + "=" * 60)
print("STEP 24C.3 COMPLETE")
print("=" * 60)
print("Models fitted: 0")
print("Independent test evaluated: False")
print("Existing artifacts modified: False")

# ============================================================================
# STEP 24C.4 — FIND TRAINING EVIDENCE FILES
# Purpose: Locate historical run evidence without executing any training.
# ============================================================================
from pathlib import Path

print("=" * 60)
print("STEP 24C.4: TRAINING EVIDENCE DISCOVERY")
print("=" * 60)

keywords = [
    "protocol",
    "training",
    "development",
    "split",
    "selection",
    "config",
    "manifest",
    "metadata",
    "fingerprint",
    "mapping",
    "notebook"
]

matches = []

for path in checkpoint_root.rglob("*"):
    if not path.is_file():
        continue

    name = path.name.lower()

    if any(keyword in name for keyword in keywords):
        matches.append(path)

print("\nPotential evidence files:")

for path in sorted(matches):
    print(" -", path.relative_to(checkpoint_root))

print("\nTotal candidate files:", len(matches))

print("\nSTEP 24C.4 COMPLETE")
print("File contents accessed: False")
print("Models fitted: 0")
print("Independent test evaluated: False")

# ============================================================================
# STEP 24C.5 — AUDIT DEVELOPMENT MODEL DECISIONS
# Purpose: Inspect historical selected-model decisions recorded in development summaries.
# ============================================================================
import json

print("=" * 60)
print("STEP 24C.5: ORIGINAL DEVELOPMENT DECISION AUDIT")
print("=" * 60)

files = [
    "DT_Development_Result.json",
    "GNB_Development_Result.json",
    "KNN_Development_Result.json",
    "RF_Development_Result.json",
    "SVM_Development_Result.json",
    "Non_SVM_Development_Summary.json"
]

for filename in files:

    path = checkpoint_root / filename
    assert path.is_file(), f"Missing: {filename}"

    with open(path, "r", encoding="utf-8") as f:
        record = json.load(f)

    print("\n" + "-" * 55)
    print(filename)
    print("-" * 55)

    print("Available fields:", sorted(record.keys()))

    for key in [
        "model",
        "selection",
        "experimental_setting",
        "development_n",
        "predictor_count",
        "best_parameters",
        "best_development_cv_macro_f1",
        "original_search_space_unchanged",
        "completed_models",
        "individual_results",
        "SVM_trained",
        "ensembles_trained",
        "independent_test_evaluated"
    ]:

        if key not in record:
            continue

        value = record[key]

        if isinstance(value, dict):
            print(f"{key}:")
            for subkey, subvalue in value.items():
                if isinstance(subvalue, (str, int, float, bool, type(None))):
                    print(f"  {subkey}: {subvalue}")
                else:
                    print(f"  {subkey}: {type(subvalue).__name__}")

        elif isinstance(value, list):
            print(f"{key}: {value if len(value) <= 12 else 'List present'}")

        else:
            print(f"{key}: {value}")

print("\n" + "=" * 60)
print("STEP 24C.5 COMPLETE")
print("=" * 60)
print("Raw HMS data accessed: False")
print("Models fitted: 0")
print("Independent test evaluated: False")
print("Existing artifacts modified: False")

# ============================================================================
# STEP 24C.6 — COMPLETE LR AND KNN METHODOLOGY REVIEW
# Purpose: Reconcile Logistic Regression and KNN metadata against the documented experiment.
# ============================================================================
import json

print("=" * 60)
print("STEP 24C.6: LR AND KNN METHODOLOGY COMPLETION")
print("=" * 60)

with open(
    checkpoint_root / "Non_SVM_Development_Summary.json",
    "r", encoding="utf-8"
) as f:
    summary = json.load(f)

with open(
    checkpoint_root / "KNN_Development_Result.json",
    "r", encoding="utf-8"
) as f:
    knn_record = json.load(f)

print("\n1. LOGISTIC REGRESSION DEVELOPMENT RECORD")

lr_record = summary["individual_results"]["Logistic Regression"]

print("LR fields:", sorted(lr_record.keys()))

for key, value in lr_record.items():
    if isinstance(value, (str, int, float, bool)):
        print(f"{key}: {value}")
    elif isinstance(value, dict):
        print(f"{key}: {value}")
    else:
        print(f"{key}: {type(value).__name__}")

print("\n2. KNN ORIGINAL ENCODING DOCUMENTATION")

for key in ["encoding_note", "target_encoding"]:
    value = knn_record.get(key, "NOT RECORDED")
    print(f"{key}: {value}")

print("\n" + "=" * 60)
print("STEP 24C.6 COMPLETE")
print("Models fitted: 0")
print("Independent test evaluated: False")
print("Existing artifacts modified: False")

# ============================================================================
# STEP 24D.1 — LOCATE ORIGINAL TRAINING CODE
# Purpose: Search for historical notebook/source files that document the training implementation.
# ============================================================================
print("=" * 60)
print("STEP 24D.1: ORIGINAL TRAINING CODE DISCOVERY")
print("=" * 60)

from pathlib import Path

notebook_roots = [
    Path("/content"),
    Path("/content/drive/MyDrive")
]

candidates = []

for root in notebook_roots:
    if not root.exists():
        continue

    for path in root.glob("*.ipynb"):
        candidates.append(path)

# Avoid duplicate paths.
candidates = sorted(set(candidates))

print("Notebook files found:", len(candidates))

for path in candidates:
    print(" -", path.name)

print("\nTraining code inspected: False")
print("Raw HMS data accessed: False")
print("Independent test evaluated: False")
print("STEP 24D.1 COMPLETE")

# ============================================================================
# STEP 24D.2 — INSPECT SAVED TRAINING SOURCE
# Purpose: Read historical source-code representations to identify the recorded training logic.
# ============================================================================
import json
from pathlib import Path

print("=" * 60)
print("STEP 24D.2: TRAINING CODE INSPECTION")
print("=" * 60)

roots = [
    Path("/content"),
    Path("/content/drive/MyDrive")
]

notebooks = sorted(set(
    p
    for root in roots if root.exists()
    for p in root.glob("*.ipynb")
))

keywords = [
    ".fit(",
    ".search(",
    "GridSearchCV(",
    "HalvingGridSearchCV(",
    "train_test_split(",
    "X_dev",
    "y_dev",
    "X_test",
    "y_test"
]

for path in notebooks:

    print("\n" + "=" * 60)
    print("NOTEBOOK:", path.name)
    print("=" * 60)

    with open(path, "r", encoding="utf-8") as f:
        notebook = json.load(f)

    cells = notebook.get("cells", [])
    code_cells = [
        (i, "".join(cell.get("source", [])))
        for i, cell in enumerate(cells)
        if cell.get("cell_type") == "code"
    ]

    print("Total code cells:", len(code_cells))

    matches = []

    for index, source in code_cells:
        found = [
            word for word in keywords
            if word in source
        ]

        if found:
            matches.append((index, found))

    print("Relevant code cells:", len(matches))

    for index, found in matches:
        print(
            f" Cell {index}:",
            ", ".join(found)
        )

print("\n" + "=" * 60)
print("STEP 24D.2 COMPLETE")
print("=" * 60)
print("Notebook cells executed: 0")
print("Raw HMS data accessed: False")
print("Independent test evaluated: False")
print("Models fitted: 0")

# ============================================================================
# STEP 24D.3 — DEVELOPMENT-ONLY TRAINING AUDIT
# Purpose: Statically check historical training code for fit operations and data partition handling.
# ============================================================================
import json
import ast
from pathlib import Path

print("=" * 60)
print("STEP 24D.3: DEVELOPMENT-ONLY TRAINING AUDIT")
print("=" * 60)

notebook_names = [
    "HMS_Expanded_Google_Colab_Starter.ipynb",
    "HMS_Expanded_Google_Colab_Starter (1).ipynb"
]

def find_notebook(name):
    locations = [
        Path("/content") / name,
        Path("/content/drive/MyDrive") / name
    ]
    matches = [p for p in locations if p.is_file()]
    assert len(matches) == 1, (
        f"Expected one matching notebook for {name}; "
        f"found {len(matches)}"
    )
    return matches[0]

for notebook_name in notebook_names:

    path = find_notebook(notebook_name)

    with open(path, "r", encoding="utf-8") as f:
        notebook = json.load(f)

    cells = notebook.get("cells", [])

    assert len(cells) > 4
    assert cells[4].get("cell_type") == "code"

    source = "".join(cells[4].get("source", []))

    print("\n" + "-" * 55)
    print("NOTEBOOK:", notebook_name)
    print("-" * 55)

    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        print("Python syntax could not be parsed:", error)
        continue

    for node in ast.walk(tree):

        if not isinstance(node, ast.Call):
            continue

        if isinstance(node.func, ast.Attribute):
            method = node.func.attr
        elif isinstance(node.func, ast.Name):
            method = node.func.id
        else:
            continue

        if method not in [
            "fit",
            "train_test_split",
            "GridSearchCV",
            "HalvingGridSearchCV"
        ]:
            continue

        # Only display the relevant call expression,
        # not surrounding dataset-processing code.
        call_text = ast.get_source_segment(source, node)

        if call_text is None:
            continue

        # Avoid printing large calls or embedded data.
        if len(call_text) > 500:
            print(
                f"Line {node.lineno}: "
                f"{method} call present (long expression)"
            )
        else:
            print(
                f"Line {node.lineno}: "
                f"{call_text}"
            )

print("\n" + "=" * 60)
print("STEP 24D.3 COMPLETE")
print("=" * 60)
print("Notebook code executed: False")
print("Raw HMS data accessed: False")
print("Independent test evaluated: False")
print("Models fitted: 0")

# ============================================================================
# STEP 24D.4 — INSPECT TRAINING SOURCE LINES
# Purpose: Locate relevant code lines used for training provenance verification.
# ============================================================================
import json
from pathlib import Path

print("=" * 60)
print("STEP 24D.4: TRAINING SOURCE-LINE INSPECTION")
print("=" * 60)

notebook_names = [
    "HMS_Expanded_Google_Colab_Starter.ipynb",
    "HMS_Expanded_Google_Colab_Starter (1).ipynb"
]

keywords = [
    ".fit(",
    "GridSearchCV(",
    "HalvingGridSearchCV(",
    "train_test_split(",
    "X_dev",
    "y_dev",
    "X_test",
    "y_test"
]

for name in notebook_names:

    path = find_notebook(name)

    with open(path, "r", encoding="utf-8") as f:
        notebook = json.load(f)

    source = "".join(
        notebook["cells"][4].get("source", [])
    )

    print("\n" + "-" * 55)
    print("NOTEBOOK:", name)
    print("-" * 55)

    lines = source.splitlines()
    matches = 0

    for line_number, line in enumerate(lines, start=1):

        if any(keyword in line for keyword in keywords):

            matches += 1

            # Display only a short source-code excerpt.
            excerpt = line.strip()

            if len(excerpt) > 200:
                excerpt = excerpt[:200] + "..."

            print(f"Line {line_number}: {excerpt}")

    print("Matching lines:", matches)

print("\n" + "=" * 60)
print("STEP 24D.4 COMPLETE")
print("=" * 60)
print("Notebook code executed: False")
print("Raw HMS data accessed: False")
print("Independent test evaluated: False")
print("Models fitted: 0")

# ============================================================================
# STEP 24D.5 — INSPECT GENERATED MODULE SOURCE
# Purpose: Inspect the generated preliminary module without running it as the official experiment.
# ============================================================================
import ast
from pathlib import Path

print("=" * 60)
print("STEP 24D.5: GENERATED MODULE INSPECTION")
print("=" * 60)

candidate_paths = [
    Path("/content/hms_expanded.py"),
    Path("/content/drive/MyDrive/hms_expanded.py")
]

existing_paths = [
    path for path in candidate_paths
    if path.is_file()
]

print("Generated module files found:", len(existing_paths))

if not existing_paths:
    print(
        "Generated module not found at expected locations. "
        "No files modified."
    )

else:
    for path in existing_paths:

        print("\nModule:", path.name)

        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)

        print("Python syntax: VALID")
        print("Source lines:", len(source.splitlines()))

        function_names = []

        for node in ast.walk(tree):
            if isinstance(
                node,
                (ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                function_names.append(node.name)

        print("\nFunctions found:")

        for name in sorted(set(function_names)):
            print(" -", name)

        print("\nTraining-related calls:")

        relevant_methods = {
            "fit",
            "fit_transform",
            "train_test_split",
            "GridSearchCV",
            "HalvingGridSearchCV"
        }

        for node in ast.walk(tree):

            if not isinstance(node, ast.Call):
                continue

            if isinstance(node.func, ast.Attribute):
                method = node.func.attr
            elif isinstance(node.func, ast.Name):
                method = node.func.id
            else:
                continue

            if method in relevant_methods:

                print(
                    f" Line {node.lineno}: {method}"
                )

print("\n" + "=" * 60)
print("STEP 24D.5 COMPLETE")
print("=" * 60)
print("Module imported or executed: False")
print("Raw HMS data accessed: False")
print("Models fitted: 0")
print("Independent test evaluated: False")

# ============================================================================
# STEP 24D.6 — CROSS-CHECK TRAINING LOGIC
# Purpose: Verify recorded training details against the expected primary workflow.
# ============================================================================
from pathlib import Path

print("=" * 60)
print("STEP 24D.6: TRAINING LOGIC VERIFICATION")
print("=" * 60)

module_path = Path("/content/hms_expanded.py")

assert module_path.is_file(), (
    "Expected training module not found."
)

source_lines = module_path.read_text(
    encoding="utf-8"
).splitlines()

regions = [
    (245, 290),
    (310, 345)
]

for start, end in regions:

    print("\n" + "-" * 60)
    print(f"SOURCE LINES {start}–{end}")
    print("-" * 60)

    for line_number in range(start, min(end, len(source_lines)) + 1):

        line = source_lines[line_number - 1]

        print(f"{line_number:03d}: {line}")

print("\n" + "=" * 60)
print("STEP 24D.6 COMPLETE")
print("=" * 60)
print("Module executed: False")
print("Models fitted: 0")
print("Independent test evaluated: False")

# ============================================================================
# PART 6 — PRE-EVALUATION VALIDATION | STEP 25A.1
# Purpose: Check frozen development artifacts and prerequisites without evaluating the independent test.
# ============================================================================
import json
import hashlib
import joblib
import numpy as np

print("=" * 60)
print("STEP 25A.1: INDEPENDENT TEST PRE-EVALUATION CHECK")
print("=" * 60)

manifest_path = (
    checkpoint_root / "HMS_Final_Evaluation_Manifest.json"
)

registry_path = (
    checkpoint_root / "HMS_Final_Evaluation_Model_Registry.json"
)

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(chunk)
    return digest.hexdigest()

with open(manifest_path, "r", encoding="utf-8") as f:
    manifest = json.load(f)

with open(registry_path, "r", encoding="utf-8") as f:
    registry = json.load(f)

assert registry["parent_manifest_sha256"] == sha256_file(
    manifest_path
)

expected_models = ["DT", "GNB", "KNN", "LR", "RF", "SVM"]
expected_classes = ["High", "Low", "Medium"]

assert manifest["base_models"] == expected_models
assert manifest["ensembles"] == ["SoftVoting", "Stacking"]
assert manifest["class_order"] == expected_classes

assert manifest["primary_metric"] == "macro_f1"
assert manifest["independent_test_evaluated_at_freeze"] is False

assert registry["independent_test_evaluated"] is False

# Verify all six model files are unchanged.
for name in expected_models:
    record = registry["model_registry"][name]
    path = checkpoint_root / record["filename"]

    assert path.is_file()
    assert sha256_file(path) == record["sha256"]
    assert record["decoded_classes"] == expected_classes

    print(f"{name}: FROZEN ARTIFACT VERIFIED")

# Verify the original ensemble artifacts.
ensemble_paths = {
    "SoftVoting": oof_dir / "SoftVoting_OOF.joblib",
    "StackingMetaFeatures":
        oof_dir / "Stacking_MetaFeatures_OOF.joblib",
    "StackingMetaModel":
        oof_dir / "Stacking_MetaModel.joblib"
}

for name, path in ensemble_paths.items():
    assert sha256_file(path) == (
        manifest["artifact_sha256"][name]
    )
    print(f"{name}: FROZEN ARTIFACT VERIFIED")

assert manifest["soft_voting_members"] == ["LR", "RF", "SVM"]
assert np.allclose(
    manifest["soft_voting_weights"],
    [1/3, 1/3, 1/3]
)
assert manifest["stacking_passthrough"] is False
assert manifest["stacking_C"] == 1.0
assert manifest["stacking_class_weight"] == "balanced"

print("\n" + "=" * 60)
print("STEP 25A.1 STATUS")
print("=" * 60)
print("Individual model artifacts: 6/6 VERIFIED")
print("Ensemble artifacts: 3/3 VERIFIED")
print("Frozen class mapping: VERIFIED")
print("Manifest and registry linkage: VERIFIED")
print("Primary metric: macro_f1")
print("Original training provenance: NOT FULLY VERIFIED")
print("Approved methodology agreement: NOT FULLY VERIFIED")
print("Independent test accessed in this step: False")
print("Models fitted: 0")
print("STEP 25A.1 COMPLETE")

# ============================================================================
# STEP 25A.2 — ALIGN EVALUATION METRICS WITH THE PROPOSAL
# Purpose: Verify required metric names and evaluation contract before the separate final-evaluation script.
# ============================================================================
import json
import hashlib
import os
from pathlib import Path

print("=" * 60)
print("STEP 25A.2: PROPOSAL METRIC ALIGNMENT")
print("=" * 60)

manifest_path = (
    checkpoint_root / "HMS_Final_Evaluation_Manifest.json"
)

supplement_path = (
    checkpoint_root / "HMS_Proposal_Metric_Alignment.json"
)

assert manifest_path.is_file(), (
    "Original evaluation manifest missing."
)

assert not supplement_path.exists(), (
    "Alignment supplement already exists. "
    "Do not overwrite an existing record."
)

def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()

with open(manifest_path, "r", encoding="utf-8") as handle:
    frozen = json.load(handle)

assert frozen["primary_metric"] == "macro_f1"
assert frozen["independent_test_evaluated_at_freeze"] is False
assert frozen["class_order"] == ["High", "Low", "Medium"]

alignment = {
    "stage": "HMS Expanded Proposal Metric Alignment",
    "source": "CP1 Proposal dated 2026-10-20",
    "source_sections": ["3.7", "3.8", "3.9"],
    "parent_manifest_sha256": sha256_file(manifest_path),

    "primary_metric": "macro_f1",

    "evaluation_metrics": [
        "accuracy",
        "per_class_precision",
        "per_class_recall",
        "per_class_f1",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "multiclass_roc_auc_ovr",
        "per_class_specificity_ovr",
        "multiclass_mcc",
        "confusion_matrix"
    ],

    "supporting_criteria": [
        "high_risk_recall",
        "multiclass_mcc",
        "roc_auc_ovr",
        "confusion_matrix_error_patterns",
        "cv_stability",
        "interpretability"
    ],

    "internal_probability_class_order": [
        "High", "Low", "Medium"
    ],

    "report_display_class_order": [
        "Low", "Medium", "High"
    ],

    "independent_test_evaluated": False
}

temporary_path = supplement_path.with_suffix(".tmp")

with open(temporary_path, "w", encoding="utf-8") as handle:
    json.dump(alignment, handle, indent=2)

os.replace(temporary_path, supplement_path)

# Verify successful recovery.
with open(supplement_path, "r", encoding="utf-8") as handle:
    saved = json.load(handle)

assert saved["primary_metric"] == "macro_f1"

assert saved["parent_manifest_sha256"] == (
    sha256_file(manifest_path)
)

assert len(saved["evaluation_metrics"]) == 12

print("\n" + "=" * 60)
print("STEP 25A.2 RESULTS")
print("=" * 60)

print("Original manifest preserved: True")
print("Proposal metric alignment saved: True")
print("Evaluation metric entries:", len(saved["evaluation_metrics"]))
print("Primary metric:", saved["primary_metric"])
print("Class ordering preserved: True")
print("Models fitted: 0")
print("Independent test accessed: False")
print("STEP 25A.2 COMPLETE")
