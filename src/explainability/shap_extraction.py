import shap
import pandas as pd
import numpy as np
import json
import os

def extract_evidence(model, iso, X_train, X_test, config):
    # 1. SHAP TreeExplainer
    # Since we use LightGBM native categoricals, shap requires tree_path_dependent.
    # This inherently uses the Train set (via tree node covers) for expected values,
    # satisfying the EDD v1.4 constraint against Test leakage without an explicit X_bg.
    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
    
    # 2. SHAP on raw margin for Test
    # LightGBM predict with raw_score=True returns log-odds margin
    shap_values = explainer.shap_values(X_test, check_additivity=False)
    
    # 3. Calibrated PD
    uncalibrated_probs_test = model.predict(X_test)
    calibrated_pd_test = iso.predict(uncalibrated_probs_test)
    
    # 4. Generate JSONL Evidence Package
    evidence_list = []
    top_k = config['explainability']['top_k_features']
    
    for i in range(len(X_test)):
        idx = X_test.index[i]
        loan_shap = shap_values[i]
        
        # Get top K indices by absolute SHAP magnitude
        top_k_idx = np.argsort(np.abs(loan_shap))[-top_k:][::-1]
        
        top_features = []
        for feat_idx in top_k_idx:
            feat_name = X_test.columns[feat_idx]
            feat_val = X_test.iloc[i, feat_idx]
            shap_val = loan_shap[feat_idx]
            
            impact_str = f"{shap_val:+.2f} (Increases Risk)" if shap_val > 0 else f"{shap_val:+.2f} (Decreases Risk)"
            
            top_features.append({
                "feature": feat_name,
                "value": str(feat_val), # Convert to string to ensure JSON serialization
                "impact": impact_str
            })
            
        evidence = {
            "loan_id": str(idx),
            "calibrated_pd": float(np.round(calibrated_pd_test[i], 4)),
            "top_shap_features": top_features
        }
        evidence_list.append(evidence)
        
    return evidence_list

def save_evidence(evidence_list, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        for ev in evidence_list:
            f.write(json.dumps(ev) + '\n')
