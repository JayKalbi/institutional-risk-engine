import os
import hashlib
import json
import pandas as pd
import numpy as np

# Constraints from Design B
FROZEN_SEED = 42
RAW_DATA_PATH = r"d:\Credit-Risk-LLM-Mistral-7B\credit-risk-llm\data\raw\accepted_2007_to_2018Q4.csv.gz"
OUTPUT_DIR = r"d:\Credit-Risk-LLM-Mistral-7B\credit-risk-llm\data\processed"
MANIFEST_PATH = os.path.join(OUTPUT_DIR, "manifest.json")

WHITELIST_FEATURES = [
    "loan_amnt", "term", "int_rate", "installment", "grade", 
    "emp_length", "home_ownership", "annual_inc", 
    "verification_status", "dti", "fico_range_low", "fico_range_high"
]
TARGET_COL = "loan_status"
SPLIT_COL = "issue_d"

POST_ORIGINATION_LEAKAGE = [
    "recoveries", "collection_recovery_fee", "total_pymnt", 
    "total_rec_prncp", "total_rec_int", "last_pymnt_d", 
    "last_pymnt_amnt", "settlement_status", "hardship_status", 
    "debt_settlement_flag", "next_pymnt_d"
]

def calculate_sha256(filepath):
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()

def ingest_data():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    print(f"Reading dataset: {RAW_DATA_PATH}")
    dataset_sha256 = calculate_sha256(RAW_DATA_PATH)
    file_size = os.path.getsize(RAW_DATA_PATH)
    
    # We will read chunks, apply filters, and concatenate
    chunks = pd.read_csv(RAW_DATA_PATH, chunksize=100000, low_memory=False)
    
    processed_dfs = []
    
    raw_row_count = 0
    excluded_status_counts = {}
    term_counts = {}
    
    for i, chunk in enumerate(chunks):
        if i == 0:
            raw_column_count = chunk.shape[1]
            columns_present = chunk.columns.tolist()
            
            # Id normalization
            if 'id' in chunk.columns and 'loan_id' not in chunk.columns:
                id_col_source = 'id'
            elif 'loan_id' in chunk.columns:
                id_col_source = 'loan_id'
            else:
                raise ValueError("No ID column found")
                
        raw_row_count += len(chunk)
        
        # Track term distribution before filtering
        if 'term' in chunk.columns:
            for t, c in chunk['term'].value_counts(dropna=False).items():
                term_counts[str(t)] = term_counts.get(str(t), 0) + c
                
        # 1. Term Filter
        mask_36 = chunk['term'].astype(str).str.contains('36')
        chunk = chunk[mask_36]
        
        # 2. Target filter & status tracking
        for st, c in chunk['loan_status'].value_counts(dropna=False).items():
            excluded_status_counts[str(st)] = excluded_status_counts.get(str(st), 0) + c
            
        mask_status = chunk['loan_status'].isin(["Fully Paid", "Charged Off"])
        chunk = chunk[mask_status]
        
        # Keep only whitelist + identity
        cols_to_keep = WHITELIST_FEATURES + [TARGET_COL, SPLIT_COL, id_col_source]
        cols_to_keep = [c for c in cols_to_keep if c in chunk.columns]
        chunk = chunk[cols_to_keep].copy()
        
        # Normalize id -> loan_id
        if id_col_source == 'id' and 'id' in chunk.columns:
            chunk = chunk.rename(columns={'id': 'loan_id'})
            
        processed_dfs.append(chunk)

    df = pd.concat(processed_dfs, ignore_index=True)
    filtered_row_count = len(df)
    
    # 3. Target mapping
    df['target'] = df['loan_status'].map({"Fully Paid": 0, "Charged Off": 1})
    
    # 4. Temporal Split
    df['issue_d_dt'] = pd.to_datetime(df['issue_d'], format='%b-%Y', errors='coerce')
    df = df.dropna(subset=['issue_d_dt'])
    df['year'] = df['issue_d_dt'].dt.year
    
    train_mask = df['year'].isin([2012, 2013])
    val_mask = df['year'] == 2014
    test_mask = df['year'] == 2015
    
    df_train = df[train_mask].copy()
    df_val = df[val_mask].copy()
    df_test = df[test_mask].copy()
    
    # Sort deterministically
    df_train = df_train.sort_values(by=['issue_d_dt', 'loan_id']).reset_index(drop=True)
    df_val = df_val.sort_values(by=['issue_d_dt', 'loan_id']).reset_index(drop=True)
    df_test = df_test.sort_values(by=['issue_d_dt', 'loan_id']).reset_index(drop=True)
    
    # 5. Missing value handling (deterministic from train)
    numeric_cols = ["loan_amnt", "int_rate", "installment", "annual_inc", "dti", "fico_range_low", "fico_range_high"]
    cat_cols = ["term", "grade", "emp_length", "home_ownership", "verification_status"]
    
    # Impute missing numeric with Train median
    imputation_stats = {}
    for col in numeric_cols:
        if col in df_train.columns:
            # Clean before median
            if col == 'int_rate' and df_train[col].dtype == object:
                df_train[col] = df_train[col].astype(str).str.replace('%', '', regex=False).astype(float)
                df_val[col] = df_val[col].astype(str).str.replace('%', '', regex=False).astype(float)
                df_test[col] = df_test[col].astype(str).str.replace('%', '', regex=False).astype(float)
                
            median_val = pd.to_numeric(df_train[col], errors='coerce').median()
            # Must convert numpy type to native Python type for JSON serialization
            imputation_stats[col] = float(median_val) if not pd.isna(median_val) else None
            
            df_train[col] = pd.to_numeric(df_train[col], errors='coerce').fillna(median_val)
            df_val[col] = pd.to_numeric(df_val[col], errors='coerce').fillna(median_val)
            df_test[col] = pd.to_numeric(df_test[col], errors='coerce').fillna(median_val)
            
    for col in cat_cols:
        if col in df_train.columns:
            df_train[col] = df_train[col].fillna("Missing")
            df_val[col] = df_val[col].fillna("Missing")
            df_test[col] = df_test[col].fillna("Missing")
            
    df_train['loan_id'] = df_train['loan_id'].astype(str)
    df_val['loan_id'] = df_val['loan_id'].astype(str)
    df_test['loan_id'] = df_test['loan_id'].astype(str)
    
    # Format and save
    final_cols = ['loan_id', 'issue_d'] + WHITELIST_FEATURES + ['target']
    
    # Ensure no leakage or raw status in X
    assert 'loan_status' not in final_cols[2:-1], "loan_status found in features"
    assert not any(l in final_cols for l in POST_ORIGINATION_LEAKAGE), "leakage column in features"
    
    df_train = df_train[final_cols]
    df_val = df_val[final_cols]
    df_test = df_test[final_cols]
    
    df_train.to_parquet(os.path.join(OUTPUT_DIR, "train.parquet"), index=False)
    df_val.to_parquet(os.path.join(OUTPUT_DIR, "val.parquet"), index=False)
    df_test.to_parquet(os.path.join(OUTPUT_DIR, "test.parquet"), index=False)
    
    train_ids = df_train['loan_id'].tolist()
    val_ids = df_val['loan_id'].tolist()
    test_ids = df_test['loan_id'].tolist()
    
    # Calculate dataset statistics
    train_defaults = df_train['target'].sum()
    val_defaults = df_val['target'].sum()
    test_defaults = df_test['target'].sum()
    
    # 6. Generate Manifest
    manifest = {
        "dataset_filename": os.path.basename(RAW_DATA_PATH),
        "dataset_absolute_path": os.path.abspath(RAW_DATA_PATH),
        "dataset_sha256": dataset_sha256,
        "raw_row_count": raw_row_count,
        "raw_column_count": raw_column_count,
        "filtered_row_count": filtered_row_count,
        "train_row_count": len(df_train),
        "validation_row_count": len(df_val),
        "test_row_count": len(df_test),
        "train_defaults": int(train_defaults),
        "validation_defaults": int(val_defaults),
        "test_defaults": int(test_defaults),
        "feature_whitelist": WHITELIST_FEATURES,
        "target_mapping": {"Fully Paid": 0, "Charged Off": 1},
        "term_filter": " 36 months",
        "temporal_boundaries": {
            "train": "2012-2013",
            "validation": "2014",
            "test": "2015"
        },
        "excluded_status_counts": excluded_status_counts,
        "term_counts": term_counts,
        "random_seed": FROZEN_SEED,
        "imputation_stats_from_train": imputation_stats,
        "train_ids": train_ids,
        "validation_ids": val_ids,
        "test_ids": test_ids
    }
    
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)
        
    print(f"Ingestion complete. Train: {len(df_train)}, Val: {len(df_val)}, Test: {len(df_test)}")
    print(f"Test leakage verified. Output saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    ingest_data()
