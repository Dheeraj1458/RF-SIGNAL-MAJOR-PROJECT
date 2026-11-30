"""Security controls: headers, CORS, body limits, rate limiting, API key, input hardening."""

import io
import pickle

import numpy as np
import pytest
from pydantic import SecretStr, ValidationError

from app.core.config import Settings, get_settings
from app.core.security import limiter, safe_filename
from app.data.uploads import SignalFormatError, parse_signal_file


@pytest.fixture()
def settings_override():
    """Temporarily change the cached Settings object; always restored."""
    s = get_settings()
    saved = {k: getattr(s, k) for k in ("rate_limit_enabled", "rate_limit_inference_per_minute",
                                         "rate_limit_heavy_per_minute", "api_key")}
    limiter.reset()
    yield s
    for k, v in saved.items():
        object.__setattr__(s, k, v)
    limiter.reset()


def test_security_headers(client):
    r = client.get("/api/health")
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"
    assert r.headers["referrer-policy"] == "no-referrer"
    assert "default-src 'none'" in r.headers["content-security-policy"]


def test_cors_only_configured_origins(client):
    ok = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert "access-control-allow-credentials" not in ok.headers
    evil = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in evil.headers


def test_body_size_limit_declared(client):
    big = b"x" * (get_settings().max_json_body_bytes + 1)
    r = client.post("/api/reliability/models/1/assess", content=big, headers={"Content-Type": "application/json"})
    assert r.status_code == 413


def test_body_size_limit_upload(client):
    big = b"1,2\n" * (2 * 1024 * 1024)  # 8 MB > 6 MB multipart limit
    r = client.post("/api/signals/analyze", files={"file": ("big.csv", big, "text/csv")})
    assert r.status_code == 413


def test_rate_limit_returns_429(client, settings_override):
    object.__setattr__(settings_override, "rate_limit_enabled", True)
    object.__setattr__(settings_override, "rate_limit_inference_per_minute", 3)
    files = {"file": ("x.csv", b"1,2\n" * 32, "text/csv")}
    codes = [client.post("/api/signals/analyze", files=files).status_code for _ in range(5)]
    assert codes[:3] == [200, 200, 200] and codes[3:] == [429, 429]
    r = client.post("/api/signals/analyze", files=files)
    assert "retry-after" in r.headers


def test_api_key_enforced_on_writes_when_configured(client, settings_override):
    object.__setattr__(settings_override, "api_key", SecretStr("k" * 32))
    assert client.put("/api/settings", json={"batch_size": 128}).status_code == 401
    assert client.put("/api/settings", json={"batch_size": 128}, headers={"X-API-Key": "wrong"}).status_code == 401
    ok = client.put("/api/settings", json={"batch_size": 128}, headers={"X-API-Key": "k" * 32})
    assert ok.status_code == 200
    assert client.get("/api/settings").status_code == 200  # reads stay open
    client.post("/api/settings/reset", headers={"X-API-Key": "k" * 32})


def test_production_config_guards():
    with pytest.raises(ValidationError, match="API_KEY must be set"):
        Settings(app_env="production", api_key=None)
    with pytest.raises(ValidationError, match="must not contain"):
        Settings(app_env="production", cors_origins=["*"], api_key="a" * 32)
    with pytest.raises(ValidationError, match="at least 24"):
        Settings(app_env="production", api_key="short")
    assert Settings(app_env="production", api_key="a" * 32).is_production


@pytest.mark.parametrize("path", ["../../etc/passwd", "..\\..\\windows\\win.ini", "/etc/passwd", "C:/Windows/win.ini"])
def test_dataset_path_traversal_rejected(client, path):
    r = client.post("/api/datasets", json={"name": f"t-{abs(hash(path))}", "file_path": path})
    assert r.status_code == 400
    assert "storage" in r.json()["detail"] and ":\\" not in r.json()["detail"]  # no absolute server path leaked


def test_npy_content_is_checked_not_just_extension():
    with pytest.raises(SignalFormatError, match="magic header"):
        parse_signal_file("x.npy", b"1,2\n" * 32)


def test_csv_rejects_binary_content():
    buf = io.BytesIO()
    np.save(buf, np.ones((2, 64)))
    with pytest.raises(SignalFormatError, match="binary"):
        parse_signal_file("x.csv", buf.getvalue())
    with pytest.raises(SignalFormatError, match="binary"):
        parse_signal_file("x.csv", b"1,2\n\x00\x00")


def test_npy_with_pickled_objects_rejected():
    buf = io.BytesIO()
    np.save(buf, np.array([{"a": 1}] * 20, dtype=object), allow_pickle=True)
    with pytest.raises(SignalFormatError, match="pickled objects"):
        parse_signal_file("x.npy", buf.getvalue())


def test_malicious_dataset_pickle_never_executes(tmp_path):
    import os

    from app.data.radioml import DatasetFormatError, load_radioml2016

    marker = tmp_path / "pwned"

    class Evil:
        def __reduce__(self):
            return (os.system, (f'echo x > "{marker}"',))

    p = tmp_path / "evil.pkl"
    p.write_bytes(pickle.dumps({("BPSK", 0): Evil()}, protocol=2))
    with pytest.raises(DatasetFormatError):
        load_radioml2016(p)
    assert not marker.exists()


@pytest.mark.parametrize(
    "raw, expected",
    [("../../etc/passwd", "passwd"), ("C:\\x\\sig.npy", "sig.npy"), ("<script>.csv", "_script_.csv"), ("", "upload"),
     ("a\r\nb.csv", "a__b.csv")],
)
def test_safe_filename(raw, expected):
    assert safe_filename(raw) == expected


def test_unhandled_errors_do_not_leak_details():
    from fastapi.testclient import TestClient

    from app.main import app

    async def boom():
        raise RuntimeError("secret internal detail /var/db")

    app.add_api_route("/api/__test_boom", boom, include_in_schema=False)
    try:
        with TestClient(app, raise_server_exceptions=False) as c:
            r = c.get("/api/__test_boom")
        assert r.status_code == 500 and r.json() == {"detail": "Internal server error"}
        assert "secret" not in r.text
    finally:
        app.router.routes[:] = [rt for rt in app.router.routes if getattr(rt, "path", "") != "/api/__test_boom"]


def test_csv_export_neutralises_formula_injection():
    from types import SimpleNamespace

    from app.services.history import CSV_FIELDS, to_csv

    row = SimpleNamespace(**{f: None for f in CSV_FIELDS})
    row.filename, row.model_name, row.created_at = "=HYPERLINK(\"x\")", "m", None
    assert "'=HYPERLINK" in to_csv([row])


def test_settings_payload_bounds(client):
    assert client.put("/api/settings", json={"modulation_classes": ["x" * 33]}).status_code == 422
    assert client.put("/api/settings", json={"modulation_classes": [f"c{i}" for i in range(65)]}).status_code == 422
