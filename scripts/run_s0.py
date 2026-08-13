import os
import sys
import yaml
import json
import hashlib
import pandas as pd
import lightgbm as lgb

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.lgbm_model import optimize_lgbm, train_final_lgbm, fit_calibrator, evaluate_model
from src.explainability.shap_extraction import extract_evidence, save_evidence
from src.utils.manifest import create_manifest

def calculate_sha256(filepath):
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()

def df_hash(df):
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values).hexdigest()

def main():
    print("Loading Phase 1 Configuration...")
    with open('configs/phase1_config.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    print("Loading datasets from data/processed...")
    data_dir = 'data/processed'
    train = pd.read_parquet(os.path.join(data_dir, 'train.parquet'))
    val = pd.read_parquet(os.path.join(data_dir, 'val.parquet'))
    test = pd.read_parquet(os.path.join(data_dir, 'test.parquet'))
    
    with open(os.path.join(data_dir, 'manifest.json'), 'r') as f:
        ingest_manifest = json.load(f)
        
    print("Verifying datasets...")
    # 1. Feature Whitelist Enforcement
    whitelist = config['features']['whitelist']
    assert set(whitelist).issubset(train.columns), "Missing whitelist features"
    
    # 2. Leakage check
    post_origination = [
        "recoveries", "collection_recovery_fee", "total_pymnt", 
        "total_rec_prncp", "total_rec_int", "last_pymnt_d", 
        "last_pymnt_amnt", "settlement_status", "hardship_status", 
        "debt_settlement_flag", "next_pymnt_d", "loan_status"
    ]
    for col in post_origination:
        assert col not in train.columns, f"Leakage found: {col}"
        
    # Preprocessing: Convert categoricals to pandas 'category'
    cat_cols = ["term", "grade", "emp_length", "home_ownership", "verification_status"]
    for c in cat_cols:
        train[c] = train[c].astype('category')
        val[c] = val[c].astype('category')
        test[c] = test[c].astype('category')
        
    X_train = train[whitelist]
    y_train = train['target']
    X_val = val[whitelist]
    y_val = val['target']
    X_test = test[whitelist]
    y_test = test['target']
    
    print("Step 4: LightGBM Optuna Tuning (Train/Val ONLY)...")
    best_params = optimize_lgbm(X_train, y_train, X_val, y_val, config)
    print("Best params:", best_params)
    
    print("Step 5: Train Final S0 LightGBM...")
    model = train_final_lgbm(X_train, y_train, X_val, y_val, best_params, config)
    
    print("Step 6: Isotonic Calibration (Validation ONLY)...")
    iso = fit_calibrator(model, X_val, y_val)
    
    print("Step 7: Evaluation on TEST...")
    metrics = evaluate_model(model, iso, X_test, y_test)
    print("TEST Metrics:", metrics)
    
    print("Step 8: SHAP Extraction on TEST...")
    # X_test has standard integer index from reset_index during ingestion.
    # But extract_evidence uses X_test.index, so we will assign loan_id as index
    # to ensure it comes through properly.
    X_test_w_idx = X_test.copy()
    X_test_w_idx.index = test['loan_id']
    
    # Extract evidence
    evidence_list = extract_evidence(model, iso, X_train, X_test_w_idx, config)
    
    print("Step 9: Artifact Freezing & Lineage...")
    artifacts_dir = config['global']['artifacts_dir']
    evidence_path = os.path.join(artifacts_dir, 'evidence_test.jsonl')
    save_evidence(evidence_list, evidence_path)
    
    evidence_hash = calculate_sha256(evidence_path)
    
    manifest_path = os.path.join(artifacts_dir, 'manifest.json')
    
    # Save model and get hash
    model_path = os.path.join(artifacts_dir, 's0_lightgbm.txt')
    model.save_model(model_path)
    model_hash = calculate_sha256(model_path)
    
    # Raw / Calibrated hashes
    uncalibrated_probs_test = model.predict(X_test)
    calibrated_pd_test = iso.predict(uncalibrated_probs_test)
    
    raw_hash = hashlib.sha256(uncalibrated_probs_test.tobytes()).hexdigest()
    cal_hash = hashlib.sha256(calibrated_pd_test.tobytes()).hexdigest()
    
    manifest = create_manifest(
        source_dataset_sha256=ingest_manifest["dataset_sha256"],
        processed_hashes={
            "train": df_hash(train),
            "val": df_hash(val),
            "test": df_hash(test)
        },
        row_ids={
            "train": train['loan_id'].tolist(),
            "val": val['loan_id'].tolist(),
            "test": test['loan_id'].tolist()
        },
        feature_whitelist=whitelist,
        feature_order=list(X_train.columns),
        preprocessing_config={"categorical_encoding": "pandas.astype('category')"},
        imputation_stats=ingest_manifest["imputation_stats_from_train"],
        random_seed=config['global']['random_seed'],
        optuna_sampler="TPESampler",
        optuna_objective=config['modeling']['lgbm']['metric'],
        optuna_search_space={
            'learning_rate': [1e-3, 0.1],
            'num_leaves': [15, 63],
            'max_depth': [3, 10],
            'min_child_samples': [20, 500],
            'subsample': [0.5, 1.0],
            'colsample_bytree': [0.5, 1.0],
            'scale_pos_weight': [1.0, 10.0]
        },
        num_trials=config['modeling']['optuna']['n_trials'],
        best_hyperparameters=best_params,
        calibration_method="IsotonicRegression(out_of_bounds='clip')",
        calibration_config={"fit_on": "validation"},
        shap_config={"explainer": "TreeExplainer", "feature_perturbation": "tree_path_dependent"},
        model_hash=model_hash,
        raw_prediction_hash=raw_hash,
        calibrated_prediction_hash=cal_hash,
        evidence_hash=evidence_hash,
        temporal_boundaries=ingest_manifest["temporal_boundaries"],
        target_definition=ingest_manifest["target_mapping"],
        metrics=metrics,
        output_path=manifest_path
    )
    
    print("Phase F Execution Complete.")

if __name__ == "__main__":
    main()
