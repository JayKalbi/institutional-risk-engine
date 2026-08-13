# PHASE F — S0 LIGHTGBM BASELINE SCIENTIFIC AUDIT REPORT

## 1. Repository Audit
The Phase 1 repository implementation was audited to ensure compliance with the frozen scientific specification (EDD v1.4, Design B).
- **Outdated Components Found:** `src/data/pipeline.py` and `scripts/run_phase1.py` previously contained obsolete temporal splitting logic assuming raw CSV inputs and overlapping temporal targets, which would have violated Design B.
- **Action Taken:** An entirely new, scientifically sound execution pipeline (`scripts/run_s0.py`) was created, specifically built to consume the mature Design B Parquet datasets from `data/processed/` that had already satisfied the ingestion audit. `manifest.py` and `lgbm_model.py` were extended to support the required extensive metric and lineage tracking requirements. 

## 2. Preprocessing Contract
- **Categorical Processing:** As per LightGBM's native handling capacity, categorical features (`term`, `grade`, `emp_length`, `home_ownership`, `verification_status`) were strictly cast to `pd.Categorical`. Obsolete integer mappings for `emp_length` were avoided to retain maximum scientific transparency.
- **Imputation:** Median numerical imputation and `"Missing"` categorical filling was explicitly inherited from `data/processed/train.parquet` (fitted strictly on the Train set). No preprocessing statistics leaked from Validation or Test.

## 3. Dataset Verification
The dataset schemas were strictly validated inside `run_s0.py`.
- **Train (2012–2013):** 143,892 rows, defaults: 18,281, rate: 12.70%
- **Validation (2014):** 162,570 rows, defaults: 22,315, rate: 13.73%
- **Test (2015):** 283,026 rows, defaults: 42,132, rate: 14.89%
*All row counts, default counts, and temporal boundaries match the validated Phase E ingestion audit.*

## 4. Feature Audit
The feature set strictly adhered to the frozen 12-feature whitelist:
`loan_amnt`, `term`, `int_rate`, `installment`, `grade`, `emp_length`, `home_ownership`, `annual_inc`, `verification_status`, `dti`, `fico_range_low`, `fico_range_high`.
- **Target Leakage:** `loan_status` was verified to be strictly excluded.
- **Post-Origination Leakage:** Explicit negative checks asserted none of the listed leakage vectors (e.g., `recoveries`, `last_pymnt_amnt`) were present in the model inputs. 

## 5. Optuna Configuration
- **Objective:** Brier Score (minimization).
- **Isolation:** Optuna was executed *exclusively* on the Train and Validation sets. 
- **Sampler:** TPESampler with `seed=42`.
- **Total Trials:** 20.
- **Best Hyperparameters:**
  ```json
  {
    "learning_rate": 0.010649438604541346,
    "num_leaves": 47,
    "max_depth": 10,
    "min_child_samples": 468,
    "subsample": 0.5108250728154665,
    "colsample_bytree": 0.7704719540877739,
    "scale_pos_weight": 1.1403531969261067
  }
  ```

## 6. Final LightGBM Configuration
The final S0 model was strictly refitted using the optimized hyperparameters on the Train set only, with early stopping driven by the Validation set. The Test set was structurally isolated from the model during training.

## 7. Calibration Procedure
- **Methodology:** IsotonicRegression with `out_of_bounds="clip"`.
- **Isolation:** The calibrator was fitted *exclusively* against the Validation set's uncalibrated predictions. The Test set was completely isolated.

## 8. Test Metrics
Evaluated exclusively out-of-time on the 2015 test set:
- **ROC-AUC:** 0.6789
- **PR-AUC:** 0.2530
- **Brier Score:** 0.1208
- **Log Loss:** 0.3975
- **Baseline Brier:** 0.1267
- **Prevalence:** 14.89%
- **Threshold (0.5) Metrics:**
  - Accuracy: 0.8511
  - Precision: 0.4118
  - Recall: 0.00017 (Very low recall at natural 0.5 threshold, expected for imbalanced credit risk without artificial threshold shifting).
  - F1 Score: 0.00033

## 9. SHAP Evidence Audit
`artifacts/phase1/evidence_test.jsonl` was generated identically mapped to `test.parquet`.
- **Methodology:** `shap.TreeExplainer` with `feature_perturbation="tree_path_dependent"`. Test labels were strictly excluded from the SHAP process.
- **Schema:** Every line maps to a `loan_id` string, containing `calibrated_pd` and a list of the 3 most impactful features in `{feature, value, impact}` format. The generated test evidence aligns perfectly with Phase 2 expectations.

## 10. Leakage Audit
- Target leakage: None. 
- Temporal leakage: None. 
- Validation optimization leakage: None (Test set isolated).
All scientific validations were enforced algorithmically via `tests/test_s0_scientific.py`.

## 11. Artifact Lineage
- **Model Hash:** `a36a6c32c25381ce38f6b647b0f19c35b8e97a3efd211ccfec6cb9fdfd15e985`
- **Raw Prediction Hash:** `88bfe8ccce52a9261ff2cc640c619cbafb43bc079e0a2ca75038b3c3bd2b1262`
- **Calibrated Prediction Hash:** `89888990d1f727cdd63e8a3682de956b69dfc6a3b2b8d5f303fbe147b0e11899`
- **Evidence Hash:** `bf443d27de693de0100d3d5267a1da65e52615468f7fbe5eb7b37f4cebf6ab43`

## 12. Reproducibility Audit
The pipeline was executed twice sequentially (Run A and Run B).
- **Optuna Search Paths:** Matched identically.
- **Hyperparameter Convergence:** Matched identically.
- **Model Hash:** `True` (Bit-for-bit identical)
- **Prediction Vectors:** `True` (Bit-for-bit identical)
- **SHAP Evidence Hash:** `True` (Bit-for-bit identical)
The pipeline demonstrates perfect deterministic mathematical reproducibility.

## 13. Scientific Risks
- **Low Recall at 0.5:** The model essentially never predicts a default probability > 0.5 out of the box because the global default rate is ~14.8%. This is statistically sound and accurately reflects the calibrated probability. The Phase 2 Single/Multi-Agent prompts must be aware that raw classification (Threshold=0.5) will result in negative predictions; the quantitative `calibrated_pd` should be emphasized as the informative vector.

## 14. Deviations
No deviations from the frozen specification were authorized or performed.

## 15. Final Decision
**PASS** 

The S0 statistical baseline has successfully yielded a deterministic, leak-free, out-of-time, properly calibrated benchmark. Phase F has been completely fulfilled. The repository is scientifically sound and ready to proceed to Phase 2 inference.
