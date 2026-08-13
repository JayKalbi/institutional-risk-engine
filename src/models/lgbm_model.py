import lightgbm as lgb
import optuna
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, brier_score_loss

def optimize_lgbm(X_train, y_train, X_val, y_val, config):
    def objective(trial):
        params = {
            'objective': 'binary',
            'metric': 'binary_logloss',
            'boosting_type': 'gbdt',
            'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.1, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 15, 63),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'min_child_samples': trial.suggest_int('min_child_samples', 20, 500),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'scale_pos_weight': trial.suggest_float('scale_pos_weight', 1.0, 10.0),
            'random_state': config['global']['random_seed'],
            'verbose': -1
        }
        
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        # Use simple early stopping
        model = lgb.train(
            params,
            train_data,
            num_boost_round=config['modeling']['lgbm']['n_estimators'],
            valid_sets=[val_data],
            callbacks=[lgb.early_stopping(stopping_rounds=config['modeling']['lgbm']['early_stopping_rounds'], verbose=False)]
        )
        
        preds = model.predict(X_val)
        return brier_score_loss(y_val, preds)
        
    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=config['global']['random_seed']))
    study.optimize(objective, n_trials=config['modeling']['optuna']['n_trials'])
    
    return study.best_params

def train_final_lgbm(X_train, y_train, X_val, y_val, best_params, config):
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    best_params['random_state'] = config['global']['random_seed']
    best_params['verbose'] = -1
    
    model = lgb.train(
        best_params,
        train_data,
        num_boost_round=config['modeling']['lgbm']['n_estimators'],
        valid_sets=[val_data],
        callbacks=[lgb.early_stopping(stopping_rounds=config['modeling']['lgbm']['early_stopping_rounds'], verbose=False)]
    )
    return model

def fit_calibrator(model, X_val, y_val):
    # LightGBM predict returns uncalibrated probs by default for binary objective
    uncalibrated_probs_val = model.predict(X_val)
    iso = IsotonicRegression(out_of_bounds='clip')
    iso.fit(uncalibrated_probs_val, y_val)
    return iso

from sklearn.metrics import (roc_auc_score, brier_score_loss, log_loss, 
                             accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, average_precision_score)

def evaluate_model(model, iso, X_val, y_val):
    uncalibrated_probs_val = model.predict(X_val)
    calibrated_pd_val = iso.predict(uncalibrated_probs_val)
    
    val_auc = roc_auc_score(y_val, calibrated_pd_val)
    val_pr_auc = average_precision_score(y_val, calibrated_pd_val)
    val_brier = brier_score_loss(y_val, calibrated_pd_val)
    val_logloss = log_loss(y_val, calibrated_pd_val)
    
    prevalence = y_val.mean()
    baseline_brier = prevalence * (1 - prevalence)
    
    # 0.5 Threshold metrics
    preds_05 = (calibrated_pd_val >= 0.5).astype(int)
    cm = confusion_matrix(y_val, preds_05)
    
    return {
        "val_auc": float(val_auc),
        "val_pr_auc": float(val_pr_auc),
        "val_brier": float(val_brier),
        "val_logloss": float(val_logloss),
        "baseline_brier": float(baseline_brier),
        "prevalence": float(prevalence),
        "accuracy": float(accuracy_score(y_val, preds_05)),
        "precision": float(precision_score(y_val, preds_05, zero_division=0)),
        "recall": float(recall_score(y_val, preds_05, zero_division=0)),
        "f1": float(f1_score(y_val, preds_05, zero_division=0)),
        "confusion_matrix": cm.tolist()
    }
