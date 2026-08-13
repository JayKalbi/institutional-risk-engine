import yaml
import sys
import os
import json
from uuid import uuid4

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from phase2.src.inference.engine import InferenceEngine
from phase2.src.agents.prompts import load_prompt_templates
from phase2.src.agents.orchestrator import run_s1_s2, run_s3_s4
from phase2.schemas.models import LoanInput, MacroContext, S0Evidence, FailureRecord
from phase2.src.logging.lineage import append_jsonl

def main():
    with open('phase2/configs/inference_config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    templates = load_prompt_templates('phase2/configs/prompt_templates.yaml')
    engine = InferenceEngine(config)
    
    # Mock Data load
    macro = MacroContext(
        origination_period="2018-03",
        vintage_date="2018-03-01",
        federal_funds_rate=1.68,
        unemployment_rate=4.0,
        gdp_growth=2.9,
        source="ALFRED",
        vintage_id="v1",
        macro_dataset_version="1.0",
        macro_vintage_date="2026-08-13",
        macro_source_series_ids=["FEDFUNDS", "UNRATE", "GDP"]
    )
    
    loan = LoanInput(loan_id="0", features={"dti": 34.5})
    evidence = S0Evidence(loan_id="0", calibrated_pd=0.809, top_shap_features=[])
    
    run_id = str(uuid4())
    
    os.makedirs('phase2/artifacts', exist_ok=True)
    memos_path = 'phase2/artifacts/final_memos.jsonl'
    
    # Run conditions
    for cond in ["S1", "S2", "S3", "S4"]:
        try:
            if cond in ["S1", "S2"]:
                memo = run_s1_s2(engine, templates, loan, macro, evidence, cond, run_id)
            else:
                memo = run_s3_s4(engine, templates, loan, macro, evidence, cond, run_id)
            
            append_jsonl(memos_path, memo.model_dump())
        except Exception as e:
            fail = FailureRecord(
                loan_id=loan.loan_id,
                condition=cond,
                run_id=run_id,
                status="FAILED",
                failure_type="UNKNOWN",
                error=str(e),
                attempt=1,
                timestamp="now",
                model_version=config['inference']['model_revision']
            )
            append_jsonl('phase2/artifacts/failures.jsonl', fail.model_dump())

if __name__ == "__main__":
    main()
