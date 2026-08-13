import json
import os
import sys
import datetime
import pandas as pd
import lightgbm as lgb
import shap

def create_manifest(
    source_dataset_sha256: str,
    processed_hashes: dict,
    row_ids: dict,
    feature_whitelist: list,
    feature_order: list,
    preprocessing_config: dict,
    imputation_stats: dict,
    random_seed: int,
    optuna_sampler: str,
    optuna_objective: str,
    optuna_search_space: dict,
    num_trials: int,
    best_hyperparameters: dict,
    calibration_method: str,
    calibration_config: dict,
    shap_config: dict,
    model_hash: str,
    raw_prediction_hash: str,
    calibrated_prediction_hash: str,
    evidence_hash: str,
    temporal_boundaries: dict,
    target_definition: dict,
    metrics: dict,
    output_path: str
):
    manifest = {
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "versions": {
            "python": sys.version,
            "pandas": pd.__version__,
            "lightgbm": lgb.__version__,
            "shap": shap.__version__
        },
        "lineage": {
            "source_dataset_sha256": source_dataset_sha256,
            "processed_hashes": processed_hashes,
            "model_hash": model_hash,
            "raw_prediction_hash": raw_prediction_hash,
            "calibrated_prediction_hash": calibrated_prediction_hash,
            "evidence_hash": evidence_hash
        },
        "data": {
            "temporal_boundaries": temporal_boundaries,
            "row_counts": {k: len(v) for k, v in row_ids.items()},
            "row_ids": row_ids,
            "feature_whitelist": feature_whitelist,
            "feature_order": feature_order,
            "target_definition": target_definition,
            "preprocessing_config": preprocessing_config,
            "imputation_stats": imputation_stats
        },
        "modeling": {
            "random_seed": random_seed,
            "optuna": {
                "sampler": optuna_sampler,
                "objective": optuna_objective,
                "search_space": optuna_search_space,
                "num_trials": num_trials,
                "best_hyperparameters": best_hyperparameters
            },
            "calibration": {
                "method": calibration_method,
                "config": calibration_config
            },
            "shap": shap_config
        },
        "test_metrics": metrics
    }
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(manifest, f, indent=2)
        
    return manifest
