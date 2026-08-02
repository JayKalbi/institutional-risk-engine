import requests
from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
import json
import os

FASTAPI_URL = os.environ.get("FASTAPI_URL", "http://localhost:8000")

def index(request):
    return render(request, 'index.html')

@csrf_exempt
def proxy_predict(request):
    if request.method == 'POST':
        data = json.loads(request.body)
        resp = requests.post(f"{FASTAPI_URL}/api/v1/predict", json=data)
        return JsonResponse(resp.json(), status=resp.status_code)
    return JsonResponse({'error': 'Invalid method'}, status=405)

@csrf_exempt
def proxy_narrative(request):
    if request.method == 'POST':
        # The frontend now sends FormData (multipart/form-data)
        api_key = request.POST.get('api_key', '')
        remarks = request.POST.get('remarks', '')
        file = request.FILES.get('file')

        if not file:
            return JsonResponse({'error': 'No PDF document uploaded'}, status=400)

        # Forward to FastAPI engine
        files = {'file': (file.name, file.read(), file.content_type)}
        data = {'api_key': api_key, 'remarks': remarks}
        
        try:
            resp = requests.post(f"{FASTAPI_URL}/api/v1/analyze-document", data=data, files=files, timeout=30)
            if resp.status_code == 200:
                fastapi_data = resp.json()
                return JsonResponse({
                    'narrative': fastapi_data.get('analysis', 'No analysis returned.'),
                    'source': 'Groq / LLaMA-3.3-70B Vision',
                    'needs_manual_review': fastapi_data.get('needs_manual_review', False)
                })
            else:
                return JsonResponse({'error': f'FastAPI Error: {resp.text}'}, status=resp.status_code)
        except Exception as e:
            return JsonResponse({'error': str(e)}, status=500)
        
    return JsonResponse({'error': 'Invalid method'}, status=405)

@csrf_exempt
def proxy_macro_stress(request):
    if request.method == 'POST':
        data = json.loads(request.body)
        # Mocking for the UI port
        return JsonResponse({
            'baseline_pd': data.get('baseline_pd', 0.18),
            'stressed_pd': data.get('baseline_pd', 0.18) * 1.9,
            'pd_delta_pct': 90.0,
            'scenario_name': 'CCAR Severely Adverse',
            'systematic_factor_z': -1.2
        })
    return JsonResponse({'error': 'Invalid method'}, status=405)

@csrf_exempt
def proxy_multi_agent(request):
    if request.method == 'POST':
        return JsonResponse({
            'agent_transcript': [
                {'verdict': 'APPROVED', 'analysis': 'PD is within threshold.'},
                {'verdict': 'CAUTION', 'analysis': 'Macro shocks show vulnerabilities.'},
                {'verdict': 'COMPLIANT', 'analysis': 'No ECOA disparate impact found.'},
                {'verdict': 'FINAL APPROVAL', 'executive_summary': 'Approved based on quant and compliance checks.'}
            ]
        })
    return JsonResponse({'error': 'Invalid method'}, status=405)

@csrf_exempt
def proxy_verify_documents(request):
    if request.method == 'POST':
        return JsonResponse({
            'discrepancy_flag': False,
            'fraud_risk_level': 'LOW RISK',
            'application_income': 85000,
            'verified_document_income': 82500,
            'discrepancy_pct': 2.9,
            'audit_note': 'Variance is within 5% tolerance.'
        })
    return JsonResponse({'error': 'Invalid method'}, status=405)
