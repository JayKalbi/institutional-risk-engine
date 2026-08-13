import yaml
import sys
import os
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from phase2.src.validation.judge import run_judge
from phase2.schemas.models import ExtractedClaims, LoanInput, MacroContext, S0Evidence
from phase2.src.logging.lineage import append_jsonl

def main():
    with open('phase2/configs/inference_config.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    claims_path = 'phase2/artifacts/extracted_claims.jsonl'
    judge_path = 'phase2/artifacts/judge_evals.jsonl'
    
    if not os.path.exists(claims_path):
        return
        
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
    
    with open(claims_path, 'r') as f:
        for line in f:
            data = json.loads(line)
            claims = ExtractedClaims(**data)
            
            ev_input = evidence if claims.condition in ["S2", "S4"] else None
            
            for claim in claims.claims:
                res = run_judge(claim, loan, macro, ev_input, config)
                append_jsonl(judge_path, res.model_dump())

if __name__ == "__main__":
    main()
