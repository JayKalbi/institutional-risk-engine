import os
import json
import hashlib
from phase2.schemas.models import LoanInput, MacroContext, S0Evidence, FinalMemo, MultiAgentIntermediate, stable_hash
from phase2.src.inference.engine import InferenceEngine
from phase2.src.agents.prompts import render_prompt

def validate_context(loan: LoanInput, macro: MacroContext):
    # Ensure no true labels leaked in loan input
    assert "loan_status" not in loan.features
    assert "is_default" not in loan.features
    
    # Ensure no inflation in macro context (Test 14)
    assert not hasattr(macro, 'inflation_rate')

def run_s1_s2(
    engine: InferenceEngine, 
    templates: dict, 
    loan: LoanInput, 
    macro: MacroContext, 
    evidence: S0Evidence, 
    condition: str, 
    run_id: str
) -> FinalMemo:
    
    validate_context(loan, macro)
    
    if condition == "S1":
        prompt = render_prompt(templates['s1_single'], macro_context=macro.model_dump(), loan_features=loan.features)
        ev_hash = "NONE"
    else:
        prompt = render_prompt(templates['s2_single'], macro_context=macro.model_dump(), loan_features=loan.features, evidence=evidence.model_dump())
        ev_hash = stable_hash(evidence)
        
    res = engine.generate(prompt)
    
    input_ctx = {"macro": macro.model_dump(), "loan": loan.features}
    
    return FinalMemo(
        run_id=run_id,
        loan_id=loan.loan_id,
        condition=condition,
        final_memo=res['text'],
        tokens=res['tokens'],
        latency_ms=res['latency_ms'],
        seed=engine.config['inference']['seed'],
        temperature=engine.config['inference']['temperature'],
        top_p=engine.config['inference']['top_p'],
        top_k=engine.config['inference']['top_k'],
        max_new_tokens=engine.config['inference']['max_new_tokens'],
        model_revision=engine.config['inference']['model_revision'],
        tokenizer_revision=engine.config['inference']['tokenizer_revision'],
        input_context_hash=stable_hash(input_ctx),
        evidence_hash=ev_hash,
        prompt_hash=hashlib.sha256(prompt.encode('utf-8')).hexdigest(),
        model_hash=hashlib.sha256("mock_model".encode('utf-8')).hexdigest(),
        output_hash=hashlib.sha256(res['text'].encode('utf-8')).hexdigest()
    )

def run_s3_s4(
    engine: InferenceEngine, 
    templates: dict, 
    loan: LoanInput, 
    macro: MacroContext, 
    evidence: S0Evidence, 
    condition: str, 
    run_id: str
) -> FinalMemo:
    
    validate_context(loan, macro)
    
    if condition == "S3":
        prompt_fs = render_prompt(templates['s3_fact_structurer'], macro_context=macro.model_dump(), loan_features=loan.features)
        ev_hash = "NONE"
    else:
        prompt_fs = render_prompt(templates['s4_fact_structurer'], macro_context=macro.model_dump(), loan_features=loan.features, evidence=evidence.model_dump())
        ev_hash = stable_hash(evidence)
        
    res_fs = engine.generate(prompt_fs)
    
    prompt_uw = render_prompt(templates['s_underwriter'], fact_structurer_out=res_fs['text'])
    res_uw = engine.generate(prompt_uw)
    
    prompt_rev = render_prompt(templates['s_reviewer'], underwriter_out=res_uw['text'])
    res_rev = engine.generate(prompt_rev)
    
    prompt_syn = render_prompt(templates['s_synthesizer'], fact_structurer_out=res_fs['text'], underwriter_out=res_uw['text'], reviewer_out=res_rev['text'])
    res_syn = engine.generate(prompt_syn)
    
    input_ctx = {"macro": macro.model_dump(), "loan": loan.features}
    
    return FinalMemo(
        run_id=run_id,
        loan_id=loan.loan_id,
        condition=condition,
        final_memo=res_syn['text'],
        tokens=res_fs['tokens']+res_uw['tokens']+res_rev['tokens']+res_syn['tokens'],
        latency_ms=res_fs['latency_ms']+res_uw['latency_ms']+res_rev['latency_ms']+res_syn['latency_ms'],
        seed=engine.config['inference']['seed'],
        temperature=engine.config['inference']['temperature'],
        top_p=engine.config['inference']['top_p'],
        top_k=engine.config['inference']['top_k'],
        max_new_tokens=engine.config['inference']['max_new_tokens'],
        model_revision=engine.config['inference']['model_revision'],
        tokenizer_revision=engine.config['inference']['tokenizer_revision'],
        input_context_hash=stable_hash(input_ctx),
        evidence_hash=ev_hash,
        prompt_hash=hashlib.sha256((prompt_fs+prompt_uw+prompt_rev+prompt_syn).encode('utf-8')).hexdigest(),
        model_hash=hashlib.sha256("mock_model".encode('utf-8')).hexdigest(),
        output_hash=hashlib.sha256(res_syn['text'].encode('utf-8')).hexdigest()
    )
