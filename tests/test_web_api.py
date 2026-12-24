"""Kiểm thử REST API FastAPI bằng TestClient (không cần khởi chạy server ngoài)."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from src.web.app import app, engine


client = TestClient(app)


def test_index_and_state():
    r = client.get("/")
    assert r.status_code == 200
    assert "VIRTUAL FENCE" in r.text

    s = client.get("/api/state")
    assert s.status_code == 200
    data = s.json()
    assert "stats" in data and "dip" in data and "model" in data and "zones" in data
    # Đảm bảo API không bao giờ trả lộ token gốc
    assert "telegram_bot_token" not in data["notifications"]


def test_update_dip_model_rules_and_zones():
    # Lưu lại zones cũ để không ghi đè mất cấu hình mặc định
    old_zones = engine.zones_cfg.to_dict()
    try:
        r_dip = client.post(
            "/api/config/dip",
            json={"color_space": "hsv", "gamma_enabled": True, "gamma": 0.75, "denoise_method": "bilateral"},
        )
        assert r_dip.status_code == 200
        assert r_dip.json()["dip"]["color_space"] == "hsv"

        r_model = client.post("/api/config/model", json={"model_name": "yolov8s.pt", "imgsz": 480, "conf": 0.4})
        assert r_model.status_code == 200
        assert r_model.json()["model"]["imgsz"] == 480

        r_rules = client.post("/api/config/rules", json={"line_debounce_sec": 2.0, "alert_cooldown_sec": 15.0})
        assert r_rules.status_code == 200
        assert r_rules.json()["rules"]["alert_cooldown_sec"] == 15.0

        r_zones = client.post(
            "/api/zones",
            json={
                "line": {"enabled": True, "p1": [0.1, 0.5], "p2": [0.9, 0.5], "invert_direction": True, "label": "Vạch test"},
                "zones": [
                    {
                        "id": "z_test",
                        "name": "Vùng test",
                        "enabled": True,
                        "points": [[0.2, 0.2], [0.5, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]],
                    }
                ],
            },
        )
        assert r_zones.status_code == 200
        dp_stats = r_zones.json()["dp_stats"]
        assert dp_stats[0]["raw"] == 5
        assert dp_stats[0]["simplified"] == 4
    finally:
        engine.update_zones(old_zones)


def test_events_csv_and_telegram_test_mock():
    r_ev = client.get("/api/events")
    assert r_ev.status_code == 200
    assert "events" in r_ev.json()

    r_csv = client.get("/api/events/export")
    assert r_csv.status_code == 200
    assert "text/csv" in r_csv.headers["content-type"]
    assert r_csv.content.startswith(b"\xef\xbb\xbf")

    with patch.object(engine.notifier, "send_test_message", return_value={"ok": True, "message": "Mock OK"}):
        r_tg = client.post("/api/telegram/test")
        assert r_tg.status_code == 200
        assert r_tg.json()["ok"] is True


def test_web_ui_model_sync_and_validation():
    old_model = engine.model_cfg.to_dict()
    try:
        idx = client.get("/")
        assert idx.status_code == 200
        assert '<option value="960">960</option>' in idx.text
        assert 'min="0.10"' in idx.text
        assert 'value="0.25"' in idx.text

        st = client.get("/api/state").json()
        assert isinstance(st.get("samples"), list)
        assert all(not s["name"].startswith(".") for s in st["samples"])

        r_960 = client.post("/api/config/model", json={"imgsz": 960, "conf": 0.10})
        assert r_960.status_code == 200
        assert r_960.json()["model"]["imgsz"] == 960
        assert r_960.json()["model"]["conf"] == 0.10

        r_bad_zones = client.post("/api/zones", json={"zones": "invalid"})
        assert r_bad_zones.status_code == 400

        r_bad_src = client.post("/api/source/start", json={"source": "   "})
        assert r_bad_src.status_code == 400
    finally:
        engine.update_model(old_model)
