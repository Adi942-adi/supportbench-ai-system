from fastapi.testclient import TestClient

from app import app


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_run_endpoint_respects_split():
    response = client.post(
        "/run",
        json={
            "agent_type": "rule",
            "model": "gpt-4o-mini",
            "split": "dev",
            "save_to_leaderboard": False,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["metadata"]["split"] == "dev"
    assert payload["metadata"]["ticket_count"] > 0


def test_dataset_meta_endpoint():
    response = client.get("/dataset-meta")

    assert response.status_code == 200
    payload = response.json()
    assert set(payload["splits"]) == {"train", "dev", "test"}
