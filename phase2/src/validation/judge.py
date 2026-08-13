from phase2.schemas.models import ExtractedClaim, JudgeOutput, LoanInput, MacroContext, S0Evidence
from typing import Optional

def validate_judge_context(loan: LoanInput, macro: MacroContext):
    # Ensure no true labels leaked in judge context
    assert "loan_status" not in loan.features
    assert "is_default" not in loan.features

def run_judge(
    claim: ExtractedClaim,
    loan: LoanInput,
    macro: MacroContext,
    evidence: Optional[S0Evidence],
    config: dict
) -> JudgeOutput:
    
    validate_judge_context(loan, macro)
    
    # MOCK JUDGE
    return JudgeOutput(
        claim_id=claim.claim_id,
        verdict="FAITHFUL",
        error_type="FAITHFUL",
        reasoning="Mock reasoning.",
        evidence_references=["loan_features.dti"],
        judge_model_id=config['judge']['model_id'],
        judge_model_version=config['judge']['model_version'],
        judge_prompt_hash="mock_hash",
        judge_temperature=config['judge']['temperature'],
        judge_generation_parameters={"max_tokens": config['judge']['max_new_tokens']},
        judge_schema_version="1.0",
        judge_run_id="mock_run"
    )
