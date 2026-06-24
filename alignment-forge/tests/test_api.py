import sys
import os
import pytest
from fastapi.testclient import TestClient

# Add parent dir to import path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.deployment.api import app
from backend.database.db import get_all_models

client = TestClient(app)

def test_api_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert "status" in response.json()
    assert response.json()["status"] == "healthy"

def test_chat_completions_json_extraction():
    # Fetch registered model ID from database (seeded)
    models = get_all_models()
    assert len(models) > 0
    model_id = models[0]["id"]
    
    payload = {
        "model": model_id,
        "messages": [
            {"role": "user", "content": "Extract data: John bought a laptop for $999"}
        ],
        "response_format": {"type": "json_object"}
    }
    
    response = client.post("/v1/chat/completions", json=payload)
    assert response.status_code == 200
    data = response.json()
    
    assert "choices" in data
    content = data["choices"][0]["message"]["content"]
    
    # Assert JSON parseable
    import json
    parsed = json.loads(content)
    assert parsed["customer"] == "John"
    assert parsed["product"] == "Laptop"
    assert parsed["price"] == 999

def test_chat_completions_tool_calling():
    models = get_all_models()
    model_id = models[0]["id"]
    
    payload = {
        "model": model_id,
        "messages": [
            {"role": "user", "content": "What is the weather forecast for Paris in celsius?"}
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_current_weather",
                    "description": "Get current weather details",
                    "parameters": {}
                }
            }
        ]
    }
    
    response = client.post("/v1/chat/completions", json=payload)
    assert response.status_code == 200
    data = response.json()
    
    content = data["choices"][0]["message"]["content"]
    
    import json
    parsed = json.loads(content)
    assert parsed["tool"] == "get_current_weather"
    assert parsed["arguments"]["location"] == "Paris"
    assert parsed["arguments"]["unit"] == "celsius"
