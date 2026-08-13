# 🏛️ HybridCredit-LLM: Research Initiative

This repository hosts the HybridCredit-LLM research experiment, designed as a controlled scientific investigation into reducing quantitative hallucination and improving the faithfulness of generated credit-risk reasoning by anchoring a multi-agent LLM framework to deterministic statistical priors.

## 📌 Research Roadmap

The execution of this experiment is strictly phased to prevent target leakage, ensure information boundary isolation, and maintain mathematical reproducibility.

### [COMPLETED] Phase D — Dataset forensic audit
- Audited the real LendingClub 2007–2018Q4 dataset.
- Identified right-censoring constraints in recent loan vintages.

### [COMPLETED] Phase D.5 — Maturity-safe Design B
- Frozen scientific design defined.
- Filter: 36-month loans only.
- Temporal split: Train (2012–2013), Validation (2014), Test (2015).
- Target: Fully Paid = 0, Charged Off = 1.

### [COMPLETED] Phase E — Data ingestion
- Implemented real-data ingestion pipeline.
- Validated mathematical and structural properties of the target cohorts.
- *(Note: Raw and processed datasets are intentionally excluded from this GitHub repository for storage and copyright compliance. See `docs/DATA_SETUP.md`)*

### [COMPLETED] Phase F — S0 LightGBM baseline
- Trained and frozen the deterministic LightGBM S0 model.
- Extracted authorized pre-inference evidence and SHAP values.
- Validated complete separation of test targets from the model context.

### [PROPOSED / IMPLEMENTING] Phase 2 — S1/S2/S3/S4 factorial experiment
- Constructing the multi-agent inference orchestrator.
- Implementing factorial boundaries (S1/S3: No evidence, S2/S4: S0 evidence).
- Designing blinded Judge evaluation logic and hard-enforced Pydantic schemas.

### [BLOCKED / PENDING GPU ACCESS] University H100 execution
- Real LLM inference execution is currently blocked.
- Awaiting repository deployment to the university laboratory PC and subsequent environment validation.
- *(See `docs/H100_EXECUTION.md`)*

### [PROPOSED] Statistical analysis
- Post-inference statistical evaluation of factual fidelity and hallucination rates across conditions.

## 📁 Project Structure

- `data/` - (Local only) Target directory for raw and processed datasets.
- `docs/` - System documentation, environment setup, and execution guides.
- `phase2/` - Primary research codebase containing inference, agents, schemas, prompts, and evaluation tests.

## ⚙️ Usage & Execution

Please consult `docs/H100_EXECUTION.md` for details regarding the required compute environment and deployment procedures. Do not attempt to run real H100 inference without successful completion of the pre-flight scientific audits.
