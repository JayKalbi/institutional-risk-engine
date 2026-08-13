import os
import json
import pandas as pd
import pytest
import datetime

ARTIFACTS_DIR = r"d:\Credit-Risk-LLM-Mistral-7B\credit-risk-llm\artifacts\phase1"
EVIDENCE_FILE = os.path.join(ARTIFACTS_DIR, "evidence_test.jsonl")
MANIFEST_FILE = os.path.join(ARTIFACTS_DIR, "manifest.json")
DATA_DIR = r"d:\Credit-Risk-LLM-Mistral-7B\credit-risk-llm\data\processed"

WHITELIST_FEATURES = [
    "loan_amnt", "term", "int_rate", "installment", "grade", 
    "emp_length", "home_ownership", "annual_inc", 
    "verification_status", "dti", "fico_range_low", "fico_range_high"
]

POST_ORIGINATION_LEAKAGE = [
    "recoveries", "collection_recovery_fee", "total_pymnt", 
    "total_rec_prncp", "total_rec_int", "last_pymnt_d", 
    "last_pymnt_amnt", "settlement_status", "hardship_status", 
    "debt_settlement_flag", "next_pymnt_d", "loan_status"
]

@pytest.fixture(scope="module")
def artifacts():
    assert os.path.exists(MANIFEST_FILE), "Manifest missing"
    assert os.path.exists(EVIDENCE_FILE), "Evidence missing"
    
    with open(MANIFEST_FILE, "r") as f:
        manifest = json.load(f)
        
    evidence = []
    with open(EVIDENCE_FILE, "r") as f:
        for line in f:
            evidence.append(json.loads(line))
            
    return {
        "manifest": manifest,
        "evidence": evidence
    }

def test_manifest_completeness(artifacts):
    manifest = artifacts["manifest"]
    assert "lineage" in manifest
    assert "source_dataset_sha256" in manifest["lineage"]
    assert "model_hash" in manifest["lineage"]
    assert "evidence_hash" in manifest["lineage"]
    assert "optuna" in manifest["modeling"]
    assert "calibration" in manifest["modeling"]

def test_evidence_schema(artifacts):
    for ev in artifacts["evidence"]:
        assert "loan_id" in ev
        assert "calibrated_pd" in ev
        assert "top_shap_features" in ev
        assert 0.0 <= ev["calibrated_pd"] <= 1.0
        
        for feat in ev["top_shap_features"]:
            assert "feature" in feat
            assert "value" in feat
            assert "impact" in feat

def test_evidence_coverage(artifacts):
    manifest = artifacts["manifest"]
    test_ids_manifest = set(manifest["data"]["row_ids"]["test"])
    evidence_ids = {ev["loan_id"] for ev in artifacts["evidence"]}
    
    assert evidence_ids == test_ids_manifest, "Evidence loan IDs do not exactly match TEST IDs"

def test_no_leakage_in_whitelist(artifacts):
    manifest = artifacts["manifest"]
    used_features = manifest["data"]["feature_whitelist"]
    assert set(used_features) == set(WHITELIST_FEATURES)
    
    for leak in POST_ORIGINATION_LEAKAGE:
        assert leak not in used_features

def test_temporal_split(artifacts):
    manifest = artifacts["manifest"]
    # Check boundaries match the ones strictly defined in the frozen spec
    bounds = manifest["data"]["temporal_boundaries"]
    assert bounds["train"] == "2012-2013"
    assert bounds["validation"] == "2014"
    assert bounds["test"] == "2015"

def test_shap_methodology(artifacts):
    manifest = artifacts["manifest"]
    shap_config = manifest["modeling"]["shap"]
    assert shap_config["explainer"] == "TreeExplainer"
    assert shap_config["feature_perturbation"] == "tree_path_dependent"
