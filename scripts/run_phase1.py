import yaml
import sys
import os

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.pipeline import load_and_clean_data, temporal_split, preprocess_features
from src.models.lgbm_model import optimize_lgbm, train_final_lgbm, fit_calibrator, evaluate_model
from src.explainability.shap_extraction import extract_evidence, save_evidence
from src.utils.manifest import create_manifest

def main():
    print("Loading Phase 1 Configuration...")
    with open('configs/phase1_config.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    print("Step 1: Data Ingestion & Target Mapping...")
    df = load_and_clean_data(config['global']['raw_data_path'], config)
    
    print("Step 2: Temporal Split...")
    train, val, test = temporal_split(df, config)
    print(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    
    print("Step 3: Preprocessing...")
    train_prep = preprocess_features(train)
    val_prep = preprocess_features(val)
    test_prep = preprocess_features(test)
    
    # Split features and target
    X_train = train_prep.drop(columns=['is_default', 'id'], errors='ignore')
    y_train = train_prep['is_default']
    
    X_val = val_prep.drop(columns=['is_default', 'id'], errors='ignore')
    y_val = val_prep['is_default']
    
    X_test = test_prep.drop(columns=['is_default', 'id'], errors='ignore')
    y_test = test_prep['is_default']
    
    print("Step 4: LightGBM Optuna Tuning...")
    best_params = optimize_lgbm(X_train, y_train, X_val, y_val, config)
    print("Best params:", best_params)
    
    print("Step 5: Train Final S0 LightGBM...")
    model = train_final_lgbm(X_train, y_train, X_val, y_val, best_params, config)
    
    print("Step 6: Isotonic Calibration...")
    iso = fit_calibrator(model, X_val, y_val)
    
    print("Step 7: S0 Quality Gates...")
    metrics = evaluate_model(model, iso, X_val, y_val)
    print("Metrics:", metrics)
    
    if metrics['val_auc'] <= config['gates']['min_val_auc']:
        print(f"FAILED GATE: val_auc {metrics['val_auc']} <= {config['gates']['min_val_auc']}")
        sys.exit(1)
        
    if metrics['val_brier'] >= metrics['baseline_brier']:
        print("FAILED GATE: Model Brier score is worse than baseline.")
        sys.exit(1)
        
    print("Gates PASSED.")
    
    print("Step 8: SHAP Extraction & Evidence Package Generation...")
    evidence_list = extract_evidence(model, iso, X_train, X_test, config)
    
    # Save artifacts
    print("Step 9: Artifact Freezing...")
    artifacts_dir = config['global']['artifacts_dir']
    save_evidence(evidence_list, os.path.join(artifacts_dir, 'evidence_test.jsonl'))
    create_manifest(X_train, X_val, X_test, model, config, os.path.join(artifacts_dir, 'manifest.json'))
    
    print("Phase 1 Execution Complete.")

if __name__ == "__main__":
    main()
