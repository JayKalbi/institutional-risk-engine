import hashlib
import json
from typing import List, Optional, Literal
from pydantic import BaseModel

class LoanInput(BaseModel):
    loan_id: str
    features: dict
    
class MacroContext(BaseModel):
    model_config = {"extra": "forbid"}
    origination_period: str
    vintage_date: str
    federal_funds_rate: float
    unemployment_rate: float
    gdp_growth: float
    source: Literal["ALFRED"]
    vintage_id: str
    macro_dataset_version: str
    macro_vintage_date: str
    macro_source_series_ids: List[str]

class SHAPFeature(BaseModel):
    feature: str
    value: str
    impact: str

class S0Evidence(BaseModel):
    loan_id: str
    calibrated_pd: float
    top_shap_features: List[SHAPFeature]

class SingleAgentOutput(BaseModel):
    loan_id: str
    condition: Literal["S1", "S2"]
    run_id: str
    memo_text: str

class MultiAgentIntermediate(BaseModel):
    loan_id: str
    fact_structurer_out: str
    underwriter_out: str
    reviewer_out: str

class FinalMemo(BaseModel):
    run_id: str
    loan_id: str
    condition: Literal["S1", "S2", "S3", "S4"]
    final_memo: str
    tokens: int
    latency_ms: int
    seed: int
    temperature: float
    top_p: float
    top_k: int
    max_new_tokens: int
    model_revision: str
    tokenizer_revision: str
    input_context_hash: str
    evidence_hash: str
    prompt_hash: str
    model_hash: str
    output_hash: str

class ClaimQuantity(BaseModel):
    value: float
    unit: str
    entity: str

class ExtractedClaim(BaseModel):
    claim_id: str
    exact_quote: str
    claim_text: str
    claim_type: Literal["NUMERICAL", "DERIVED", "EXTERNAL_NUMERICAL"]
    quantities: List[ClaimQuantity]
    entities: List[str]
    source_reference: Optional[str]

class ExtractedClaims(BaseModel):
    loan_id: str
    condition: Literal["S1", "S2", "S3", "S4"]
    claims: List[ExtractedClaim]

class JudgeOutput(BaseModel):
    claim_id: str
    verdict: Literal["FAITHFUL", "UNFAITHFUL"]
    error_type: Literal[
        "FAITHFUL",
        "NUMERICAL_FABRICATION",
        "ARITHMETIC_DERIVATION_ERROR",
        "CONTRADICTORY_DOMAIN_REASONING",
        "UNSUPPORTED_EXTERNAL_CLAIM"
    ]
    reasoning: str
    evidence_references: List[str]
    judge_model_id: str
    judge_model_version: str
    judge_prompt_hash: str
    judge_temperature: float
    judge_generation_parameters: dict
    judge_schema_version: str
    judge_run_id: str

class FailureRecord(BaseModel):
    loan_id: str
    condition: str
    run_id: str
    status: Literal["FAILED"]
    failure_type: Literal[
        "GPU_OOM",
        "TIMEOUT",
        "MODEL_ERROR",
        "JSON_PARSE_ERROR",
        "SCHEMA_VALIDATION_ERROR",
        "EMPTY_OUTPUT",
        "CONTEXT_LENGTH_ERROR",
        "INFRASTRUCTURE_ERROR",
        "UNKNOWN"
    ]
    error: str
    attempt: int
    timestamp: str
    model_version: str

def stable_hash(obj) -> str:
    if isinstance(obj, BaseModel):
        obj_dict = obj.model_dump()
    elif isinstance(obj, dict):
        obj_dict = obj
    else:
        obj_dict = {"data": obj}
    
    serialized = json.dumps(obj_dict, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(serialized).hexdigest()
