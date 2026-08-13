import os
import json
import pandas as pd
import pytest

DATA_DIR = r"d:\Credit-Risk-LLM-Mistral-7B\credit-risk-llm\data\processed"
TRAIN_FILE = os.path.join(DATA_DIR, "train.parquet")
VAL_FILE = os.path.join(DATA_DIR, "val.parquet")
TEST_FILE = os.path.join(DATA_DIR, "test.parquet")
MANIFEST_FILE = os.path.join(DATA_DIR, "manifest.json")

WHITELIST_FEATURES = [
    "loan_amnt", "term", "int_rate", "installment", "grade", 
    "emp_length", "home_ownership", "annual_inc", 
    "verification_status", "dti", "fico_range_low", "fico_range_high"
]

POST_ORIGINATION_LEAKAGE = [
    "recoveries", "collection_recovery_fee", "total_pymnt", 
    "total_rec_prncp", "total_rec_int", "last_pymnt_d", 
    "last_pymnt_amnt", "settlement_status", "hardship_status", 
    "debt_settlement_flag", "next_pymnt_d"
]

@pytest.fixture(scope="module")
def data():
    assert os.path.exists(TRAIN_FILE), "Train file missing"
    assert os.path.exists(VAL_FILE), "Val file missing"
    assert os.path.exists(TEST_FILE), "Test file missing"
    assert os.path.exists(MANIFEST_FILE), "Manifest missing"
    
    with open(MANIFEST_FILE, "r") as f:
        manifest = json.load(f)
        
    train_df = pd.read_parquet(TRAIN_FILE)
    val_df = pd.read_parquet(VAL_FILE)
    test_df = pd.read_parquet(TEST_FILE)
    
    return {
        "train": train_df,
        "val": val_df,
        "test": test_df,
        "manifest": manifest
    }

def test_dataset_exists_and_hashed(data):
    manifest = data["manifest"]
    assert "dataset_sha256" in manifest
    assert len(manifest["dataset_sha256"]) == 64

def test_loan_id_unique(data):
    all_ids = pd.concat([data["train"]["loan_id"], data["val"]["loan_id"], data["test"]["loan_id"]])
    assert all_ids.is_unique, "loan_id is not unique across splits"
    assert all_ids.notnull().all(), "loan_id contains nulls"

def test_issue_d_not_null(data):
    for split in ["train", "val", "test"]:
        assert data[split]["issue_d"].notnull().all(), f"issue_d contains nulls in {split}"

def test_only_36_months(data):
    for split in ["train", "val", "test"]:
        terms = data[split]["term"].astype(str).unique()
        assert all("36" in str(t) for t in terms), f"Non-36-month loans found in {split}"

def test_target_values(data):
    for split in ["train", "val", "test"]:
        targets = data[split]["target"].unique()
        assert set(targets).issubset({0, 1}), f"Target contains values other than 0 and 1 in {split}"

def test_loan_status_absent_from_x(data):
    for split in ["train", "val", "test"]:
        assert "loan_status" not in data[split].columns, f"loan_status leaked into {split}"

def test_leakage_absent(data):
    for split in ["train", "val", "test"]:
        for leak in POST_ORIGINATION_LEAKAGE:
            assert leak not in data[split].columns, f"{leak} leaked into {split}"

def test_whitelist_features(data):
    expected_cols = set(["loan_id", "issue_d", "target"] + WHITELIST_FEATURES)
    for split in ["train", "val", "test"]:
        assert set(data[split].columns) == expected_cols, f"Columns in {split} do not match whitelist exactly"

def test_temporal_split(data):
    train_dates = pd.to_datetime(data["train"]["issue_d"], format='%b-%Y')
    val_dates = pd.to_datetime(data["val"]["issue_d"], format='%b-%Y')
    test_dates = pd.to_datetime(data["test"]["issue_d"], format='%b-%Y')
    
    assert train_dates.dt.year.isin([2012, 2013]).all()
    assert (val_dates.dt.year == 2014).all()
    assert (test_dates.dt.year == 2015).all()
    
    assert train_dates.max() < val_dates.min(), "Train overlaps Validation"
    assert val_dates.max() < test_dates.min(), "Validation overlaps Test"

def test_missing_value_handling_deterministic(data):
    # Just checking there are no nulls in numeric columns
    numeric_cols = ["loan_amnt", "int_rate", "installment", "annual_inc", "dti", "fico_range_low", "fico_range_high"]
    for split in ["train", "val", "test"]:
        for col in numeric_cols:
            assert data[split][col].notnull().all(), f"Null values in {col} for {split} - imputation failed"
            
    cat_cols = ["term", "grade", "emp_length", "home_ownership", "verification_status"]
    for split in ["train", "val", "test"]:
        for col in cat_cols:
            assert data[split][col].notnull().all(), f"Null values in {col} for {split}"
