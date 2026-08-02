import sys
import os

base_dir = os.path.dirname(os.path.abspath(__file__))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import joblib
import json
import requests
import fitz # PyMuPDF

from schemas import (
    LoanApplicationInput, RiskAssessmentOutput, 
    MacroStressInput, MacroStressOutput,
    NarrativeInput, NarrativeOutput
)

try:
    import shap
    HAS_SHAP = True
except ImportError:
    shap = None
    HAS_SHAP = False

from src.macro_stress import MacroeconomicStressEngine
from src.rag_engine import RegulatoryRAGEngine
from src.multi_agent import MultiAgentCommitteeSwarm
from src.document_intelligence import DocumentIntelligenceEngine

app = FastAPI(title="HybridCredit-LLM AI Engine", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Models
models_dir = os.path.join(base_dir, 'output', 'models')
data_dir = os.path.join(base_dir, 'output', 'data', 'processed')

try:
    lgb_model = joblib.load(os.path.join(models_dir, 'lightgbm.joblib'))
    with open(os.path.join(data_dir, 'feature_names.json'), 'r') as f:
        feature_names = json.load(f)
    if HAS_SHAP and lgb_model is not None:
        shap_explainer = shap.TreeExplainer(lgb_model)
    else:
        shap_explainer = None
except Exception:
    lgb_model = None
    shap_explainer = None
    feature_names = []

macro_engine = MacroeconomicStressEngine()
rag_engine = RegulatoryRAGEngine()
committee_swarm = MultiAgentCommitteeSwarm()
doc_engine = DocumentIntelligenceEngine()

@app.post("/api/v1/predict", response_model=RiskAssessmentOutput)
async def predict(data: LoanApplicationInput):
    input_data = data.model_dump()
    df = pd.DataFrame([input_data])
    df['loan_to_income_ratio'] = df['loan_amount'] / (df['income'] + 1)
    
    rate = 0.065 / 12
    n_months = df['loan_term'].fillna(360)
    monthly_payment = df['loan_amount'] * (rate * (1 + rate)**n_months) / ((1 + rate)**n_months - 1)
    monthly_income = df['income'] / 12
    df['payment_burden'] = monthly_payment / (monthly_income + 1)
    df['high_dti_flag'] = (df['debt_to_income_ratio'] > 43).astype(int)
    
    if lgb_model is not None and len(feature_names) > 0:
        for f in feature_names:
            if f not in df.columns: df[f] = 0
        X = df[feature_names]
        pd_score = float(lgb_model.predict_proba(X)[0][1])
        if shap_explainer is not None:
            try:
                shap_vals = shap_explainer.shap_values(X)
                if isinstance(shap_vals, list): shap_vals = shap_vals[1]
                shap_vals = shap_vals[0]
                feature_impacts = [(feature_names[i], float(shap_vals[i])) for i in range(len(feature_names))]
                feature_impacts.sort(key=lambda x: abs(x[1]), reverse=True)
                top_factors = [{"feature": f.replace('_', ' ').title(), "impact": v} for f, v in feature_impacts[:6]]
            except Exception:
                top_factors = [{"feature": "Debt To Income Ratio", "impact": 0.14}]
        else:
            top_factors = [{"feature": "Debt To Income Ratio", "impact": 0.14}]
    else:
        dti = input_data['debt_to_income_ratio']
        ltv = input_data['loan_to_value_ratio']
        pd_score = min(0.95, max(0.02, (dti / 100.0) * 0.5 + (ltv / 100.0) * 0.4 - 0.25))
        top_factors = [{"feature": "Debt To Income Ratio", "impact": 0.14}]
    
    ltv = input_data['loan_to_value_ratio']
    lgd = min(1.0, max(0.1, (ltv / 100) - 0.2)) 
    ead = input_data['loan_amount']
    ecl = ead * pd_score * lgd
    
    if pd_score < 0.15:
        grade_text = "Grade 1 - Prime"
        decision = "APPROVE"
        css_class = "approve"
    elif pd_score < 0.35:
        grade_text = "Grade 2 - Standard"
        decision = "APPROVE WITH MITIGANTS"
        css_class = "review"
    elif pd_score < 0.60:
        grade_text = "Grade 3 - Substandard"
        decision = "REFER TO MANUAL UW"
        css_class = "review"
    else:
        grade_text = "Grade 4 - High Risk"
        decision = "DENY"
        css_class = "deny"
        
    return RiskAssessmentOutput(
        pd=pd_score, lgd=lgd, ecl=ecl, grade_text=grade_text,
        decision=decision, css_class=css_class, top_factors=top_factors
    )

@app.post("/api/v1/analyze-document")
async def analyze_document(
    api_key: str = Form(...),
    remarks: str = Form(""),
    file: UploadFile = File(...)
):
    """
    Multimodal Document Intelligence (PDF Upload -> Vision API)
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    
    # Read PDF content
    pdf_bytes = await file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    
    extracted_text = ""
    for page in doc:
        extracted_text += page.get_text()
    
    prompt = f"""You are a Qualitative Risk Auditor. Read the following business plan extract and the Loan Officer's remarks. 
Identify any hidden risks (supply chain, shrinking market, etc.). 
If the text references a chart, graph, or visual figure, and you cannot confidently read the data for it, you MUST include the exact phrase 'NEEDS_MANUAL_REVIEW'.

Loan Officer Remarks: {remarks}

Applicant Document Text: {extracted_text[:4000]} # Truncating for API limits
"""
    
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": "llama-3.3-70b-versatile", # Since vision model preview isn't always stable, we fallback to text extraction for MVP
        "messages": [
            {"role": "system", "content": "You are a risk auditor."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.2,
        "max_tokens": 500
    }
    
    response = requests.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=payload, timeout=20)
    if response.status_code == 200:
        out = response.json()
        generated_text = out["choices"][0]["message"]["content"]
        needs_review = "NEEDS_MANUAL_REVIEW" in generated_text
        return {"analysis": generated_text, "needs_manual_review": needs_review}
    else:
        raise HTTPException(status_code=response.status_code, detail=response.text)
