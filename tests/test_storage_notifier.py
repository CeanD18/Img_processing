"""Kiểm thử SQLite, lưu ảnh full/crop, xuất CSV UTF-8 BOM & Telegram Bot bất đồng bộ (mock)."""

import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from src.config import NotificationConfig
from src.counter_fence import IntrusionEvent
from src.notifier import AlertNotifier
from src.storage import EvidenceStorage


def test_storage_saves_images_sqlite_and_csv(tmp_path: Path):
    storage = EvidenceStorage(db_path=tmp_path / "test.db", evidence_dir=tmp_path / "ev")
    frame = np.full((240, 320, 3), 90, dtype=np.uint8)
    cv2.rectangle(frame, (80, 40), (150, 200), (200, 120, 60), -1)

    ev = IntrusionEvent(
        track_id=12,
        zone_id="z1",
        zone_name="Khu kỹ thuật",
        bbox=(80, 40, 150, 200),
        foot_point=(115.0, 200.0),
        confidence=0.87,
        timestamp=1700000000.5,
    )
    rec = storage.save_intrusion(ev, frame, frame, "demo.mp4")
    assert rec["id"] == 1
    assert Path(rec["full_image_abs"]).exists()
    assert Path(rec["crop_image_abs"]).exists()

    crop = cv2.imread(rec["crop_image_abs"])
    assert crop is not None and crop.shape[0] > 100 and crop.shape[1] > 50

    storage.mark_telegram_sent(rec["id"], True)
    rows = storage.list_intrusions()
    assert len(rows) == 1
    assert rows[0]["telegram_sent"] == 1

    csv_text = storage.export_intrusions_csv()
    assert csv_text.startswith("\ufeff")
    assert "Khu kỹ thuật" in csv_text
    assert "Đã gửi Telegram" in csv_text


def test_telegram_async_worker_and_test_message(tmp_path: Path):
    img_path = tmp_path / "sample.jpg"
    cv2.imwrite(str(img_path), np.zeros((64, 64, 3), dtype=np.uint8))

    cfg = NotificationConfig(
        local_audio_enabled=False,
        telegram_enabled=True,
        telegram_bot_token="FAKE_TOKEN_FOR_TEST",
        telegram_chat_id="123456",
    )
    notifier = AlertNotifier(cfg)
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.headers = {"content-type": "application/json"}
    mock_resp.json.return_value = {"ok": True}

    callback_results = []
    with patch("src.notifier.requests.post", return_value=mock_resp) as mock_post:
        res_test = notifier.send_test_message()
        assert res_test["ok"] is True

        queued = notifier.enqueue_intrusion(
            {
                "id": 99,
                "created_at": "2026-12-23 10:00:00",
                "zone_name": "Khu A",
                "track_id": 5,
                "confidence": 0.91,
                "source_name": "demo.mp4",
            },
            str(img_path),
            on_sent=lambda eid, ok: callback_results.append((eid, ok)),
        )
        assert queued is True
        time.sleep(0.4)
        assert mock_post.call_count == 2
        assert callback_results == [(99, True)]

    notifier.stop()
