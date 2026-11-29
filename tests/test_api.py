"""
API integration and endpoint validation tests using FastAPI TestClient.
Tests request validation, client rules (rejection with 422), and health probes.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_endpoint():
    """Verify GET /health returns status ok."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data.get("status") == "ok"


def test_client_rule_avg_ticket_rs_rejected():
    """Client Rule 1: avg_ticket_rs above 8500 must be rejected with 422."""
    payload = {
        "nearby_shops": 10,
        "days_to_salary": 5,
        "footfall_index": 60,
        "distance_to_market_km": 2.5,
        "avg_ticket_rs": 9000,  # Invalid: > 8500
        "other_atms_1km": 3,
        "atm_type": "mall",
        "area": "Market",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_client_rule_negative_distance_rejected():
    """Client Rule 2: distance_to_market_km below 0 must be rejected with 422."""
    payload = {
        "nearby_shops": 10,
        "days_to_salary": 5,
        "footfall_index": 60,
        "distance_to_market_km": -1.5,  # Invalid: < 0
        "avg_ticket_rs": 3500,
        "other_atms_1km": 3,
        "atm_type": "mall",
        "area": "Market",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_valid_prediction_request():
    """Verify that a valid request passes Pydantic schema and returns status 200."""
    payload = {
        "nearby_shops": 15,
        "days_to_salary": 4,
        "footfall_index": 72,
        "distance_to_market_km": 1.8,
        "avg_ticket_rs": 4200,
        "other_atms_1km": 4,
        "atm_type": "bank_branch",
        "area": "Residential",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "withdrawal_thousand_rs" in data
    assert isinstance(data["withdrawal_thousand_rs"], (int, float))
