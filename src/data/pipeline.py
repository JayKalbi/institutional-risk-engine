import pandas as pd
import numpy as np

def load_and_clean_data(file_path, config):
    df = pd.read_csv(file_path)
    
    # Target Mapping
    pos_classes = ['Charged Off', 'Default', 'Does not meet the credit policy. Status:Charged Off', 'Late (31-120 days)']
    neg_classes = ['Fully Paid', 'Does not meet the credit policy. Status:Fully Paid']
    
    df = df[df['loan_status'].isin(pos_classes + neg_classes)].copy()
    df['is_default'] = df['loan_status'].apply(lambda x: 1 if x in pos_classes else 0)
    
    # Feature whitelist & Target
    allowed = config['features']['whitelist'] + [config['features']['split_only'], 'is_default']
    
    # Ensure all allowed columns exist, then filter
    available_cols = [c for c in allowed if c in df.columns]
    df = df[available_cols].copy()
    
    return df

def temporal_split(df, config):
    df['issue_d'] = pd.to_datetime(df['issue_d'])
    
    train_start = pd.to_datetime(config['data_split']['train_start'])
    val_start = pd.to_datetime(config['data_split']['val_start'])
    test_start = pd.to_datetime(config['data_split']['test_start'])
    test_end = pd.to_datetime(config['data_split']['test_end'])
    
    train_mask = (df['issue_d'] >= train_start) & (df['issue_d'] < val_start)
    val_mask = (df['issue_d'] >= val_start) & (df['issue_d'] < test_start)
    test_mask = (df['issue_d'] >= test_start) & (df['issue_d'] < test_end)
    
    train = df[train_mask].copy()
    val = df[val_mask].copy()
    test = df[test_mask].copy()
    
    # Drop issue_d
    train = train.drop(columns=['issue_d'])
    val = val.drop(columns=['issue_d'])
    test = test.drop(columns=['issue_d'])
    
    return train, val, test

def preprocess_features(df):
    df = df.copy()
    
    # Clean term
    if 'term' in df.columns:
        df['term'] = df['term'].astype(str).str.replace(' months', '', regex=False).astype(float)
        
    # Clean int_rate
    if 'int_rate' in df.columns and df['int_rate'].dtype == object:
        df['int_rate'] = df['int_rate'].astype(str).str.replace('%', '', regex=False).astype(float)
        
    # Clean emp_length
    if 'emp_length' in df.columns:
        mapping = {
            '< 1 year': 0, '1 year': 1, '2 years': 2, '3 years': 3,
            '4 years': 4, '5 years': 5, '6 years': 6, '7 years': 7,
            '8 years': 8, '9 years': 9, '10+ years': 10, 'n/a': np.nan
        }
        df['emp_length'] = df['emp_length'].map(mapping)
        
    # Categoricals to pd.Categorical for LightGBM
    cat_cols = ['grade', 'home_ownership', 'verification_status']
    for c in cat_cols:
        if c in df.columns:
            df[c] = df[c].astype('category')
            
    return df
