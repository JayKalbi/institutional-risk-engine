from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_predict_endpoint():
    payload = {
        "loan_amount": 350000,
        "income": 85000,
        "property_value": 410000,
        "debt_to_income_ratio": 38.5,
        "loan_to_value_ratio": 85.0,
        "loan_term": 360,
        "age": "35-44",
        "sex": "Male",
        "race": "White"
    }
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "pd" in data
    assert "ecl" in data
    assert "decision" in data
    print("Predict endpoint test passed! Response:", data)

def test_validation_error():
    # Test negative income
    payload = {
        "loan_amount": 350000,
        "income": -5000, # Invalid
        "property_value": 410000,
        "debt_to_income_ratio": 38.5,
        "loan_to_value_ratio": 85.0
    }
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 422 # Unprocessable Entity
    print("Validation endpoint test passed! Rejected bad data.")

if __name__ == "__main__":
    test_predict_endpoint()
    test_validation_error()
