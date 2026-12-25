from fastapi.testclient import TestClient

from src.api import app


def test_health_and_answer_endpoints() -> None:
    client = TestClient(app)

    assert client.get("/health").json() == {"status": "ok"}
    response = client.post(
        "/answer", json={"question": "What is a significant increase in credit risk?"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is False
    assert body["citations"]
