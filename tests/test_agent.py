import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
from langchain_core.documents import Document
from app.main import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

@patch("app.main.rag_chain")
def test_ask_endpoint_success(mock_chain):
    mock_instance = MagicMock()
    mock_instance.invoke.return_value = {
        "answer": "Quantization converts floating point numbers to smaller integers.",
        "context": [Document(page_content="INT8 quantization compresses 32-bit float parameters.")]
    }
    
    with patch("app.main.rag_chain", mock_instance):
        response = client.post("/ask", json={"question": "What is INT8 quantization?"})
        assert response.status_code == 200
        data = response.json()
        assert "Quantization converts" in data["answer"]
        assert len(data["sources"]) == 1