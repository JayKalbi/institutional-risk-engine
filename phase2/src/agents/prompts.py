import yaml
from jinja2 import Template
import hashlib
from phase2.schemas.models import MacroContext, LoanInput, S0Evidence

def load_prompt_templates(yaml_path: str):
    with open(yaml_path, 'r') as f:
        return yaml.safe_load(f)

def render_prompt(template_str: str, **kwargs) -> str:
    template = Template(template_str)
    return template.render(**kwargs)

def get_base_prompt_hash(template_str: str, remove_evidence_placeholder: bool = False) -> str:
    # Used for canonical base-prompt hashing for S1/S2 equivalence
    # We find the exact evidence string and strip it
    import re
    normalized = re.sub(r"Predictive Evidence:\n.*?Top Factors: \{\{ evidence\.top_shap_features \}\}", "", template_str, flags=re.DOTALL)
    # Strip whitespace to ignore trailing blank lines differences
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return hashlib.sha256(normalized.encode('utf-8')).hexdigest()

def validate_equivalence(templates: dict):
    # Test 12
    s1 = get_base_prompt_hash(templates['s1_single'])
    s2 = get_base_prompt_hash(templates['s2_single'], True)
    assert s1 == s2, "S1 and S2 prompts are not equivalent outside of evidence"
    
    # Test 13
    s3 = get_base_prompt_hash(templates['s3_fact_structurer'])
    s4 = get_base_prompt_hash(templates['s4_fact_structurer'], True)
    assert s3 == s4, "S3 and S4 Fact Structurer prompts are not equivalent outside of evidence"
