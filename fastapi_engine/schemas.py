from pydantic import BaseModel, Field, field_validator
from typing import Optional, List, Dict, Any

class LoanApplicationInput(BaseModel):
    loan_amount: float = Field(..., gt=0, description="The requested loan amount in dollars")
    income: float = Field(..., gt=0, description="Annual income of the applicant in dollars")
    property_value: float = Field(..., gt=0, description="Value of the underlying property in dollars")
    debt_to_income_ratio: float = Field(..., ge=0, le=100, description="DTI ratio percentage")
    loan_to_value_ratio: float = Field(..., ge=0, description="LTV ratio percentage")
    loan_term: int = Field(360, gt=0, description="Loan term in months")
    age: str = Field("35-44", description="Age demographic bracket")
    sex: str = Field("Male", description="Applicant gender")
    race: str = Field("White", description="Applicant race")

    @field_validator('loan_to_value_ratio')
    @classmethod
    def validate_ltv(cls, v, info):
        if v > 200:
            raise ValueError("LTV ratio seems unreasonably high (>200%)")
        return v

class RiskAssessmentOutput(BaseModel):
    pd: float
    lgd: float
    ecl: float
    grade_text: str
    decision: str
    css_class: str
    top_factors: List[Dict[str, Any]]

class MacroStressInput(BaseModel):
    baseline_pd: float = Field(..., ge=0, le=1.0)
    scenario: str = Field("severely_adverse")
    custom_shocks: Optional[Dict[str, float]] = None

class MacroStressOutput(BaseModel):
    baseline_pd: float
    stressed_pd: float
    z_score: float
    scenario: str

class NarrativeInput(BaseModel):
    api_key: Optional[str] = None
    loan_amount: float
    income: float
    debt_to_income_ratio: float
    loan_to_value_ratio: float
    remarks: Optional[str] = ""

class NarrativeOutput(BaseModel):
    narrative: str
    source: str
    needs_manual_review: bool = False
