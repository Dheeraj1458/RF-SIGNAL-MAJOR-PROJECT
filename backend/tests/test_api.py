def test_health(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_system_status(client):
    body = client.get("/api/system/status").json()
    assert body["database"]["connected"] is True
    assert {"datasets", "models", "settings"} <= set(body["database"]["tables"])
    assert body["model_count"] == 0


def test_cors_preflight(client):
    res = client.options(
        "/api/health",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"},
    )
    assert res.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_dataset_crud(client):
    assert client.get("/api/datasets").json() == []
    res = client.post("/api/datasets", json={"name": "RadioML 2016.10a", "file_format": "pkl"})
    assert res.status_code == 201
    ds = res.json()
    assert ds["status"] == "registered" and ds["num_samples"] is None
    assert client.post("/api/datasets", json={"name": "RadioML 2016.10a"}).status_code == 409
    assert client.delete(f"/api/datasets/{ds['id']}").status_code == 204
    assert client.get(f"/api/datasets/{ds['id']}").status_code == 404


def test_settings_roundtrip(client):
    original = client.get("/api/settings").json()
    assert original["sample_length"] == 128
    updated = client.put("/api/settings", json={"confidence_threshold": 0.85}).json()
    assert updated["confidence_threshold"] == 0.85
    assert client.put("/api/settings", json={"confidence_threshold": 2}).status_code == 422
    assert client.post("/api/settings/reset").json() == original
