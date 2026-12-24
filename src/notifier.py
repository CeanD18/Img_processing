"""Hệ thống cảnh báo bất đồng bộ: Âm thanh local (winsound) & Telegram Bot (queue + thread).

Thiết kế bất đồng bộ giúp vòng lặp xử lý video KHÔNG BAO GIỜ bị khựng/đứng hình
khi chờ kết nối mạng gửi ảnh lên Telegram hoặc khi phát tiếng bíp cảnh báo.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import requests

from .config import NotificationConfig

logger = logging.getLogger(__name__)

try:
    import winsound  # Có sẵn trên Windows
except ImportError:
    winsound = None  # type: ignore[assignment]


@dataclass
class _TelegramTask:
    event_id: int
    image_path: str
    caption: str
    on_sent: Optional[Callable[[int, bool], None]] = None


class AlertNotifier:
    """Bộ phát cảnh báo đa kênh không chặn luồng chính."""

    def __init__(self, cfg: NotificationConfig) -> None:
        self._cfg_lock = threading.Lock()
        self._cfg = NotificationConfig(
            local_audio_enabled=cfg.local_audio_enabled,
            browser_audio_enabled=cfg.browser_audio_enabled,
            telegram_enabled=cfg.telegram_enabled,
            telegram_bot_token=cfg.telegram_bot_token,
            telegram_chat_id=cfg.telegram_chat_id,
        )
        self._last_beep_ts = 0.0
        self._queue: queue.Queue[Optional[_TelegramTask]] = queue.Queue(maxsize=50)
        self._stop_event = threading.Event()
        self._worker = threading.Thread(
            target=self._telegram_worker, name="TelegramAlertWorker", daemon=True
        )
        self._worker.start()

    def get_config(self) -> NotificationConfig:
        with self._cfg_lock:
            return NotificationConfig(
                local_audio_enabled=self._cfg.local_audio_enabled,
                browser_audio_enabled=self._cfg.browser_audio_enabled,
                telegram_enabled=self._cfg.telegram_enabled,
                telegram_bot_token=self._cfg.telegram_bot_token,
                telegram_chat_id=self._cfg.telegram_chat_id,
            )

    def update_config(
        self,
        local_audio_enabled: Optional[bool] = None,
        browser_audio_enabled: Optional[bool] = None,
        telegram_enabled: Optional[bool] = None,
        telegram_bot_token: Optional[str] = None,
        telegram_chat_id: Optional[str] = None,
    ) -> NotificationConfig:
        with self._cfg_lock:
            if local_audio_enabled is not None:
                self._cfg.local_audio_enabled = bool(local_audio_enabled)
            if browser_audio_enabled is not None:
                self._cfg.browser_audio_enabled = bool(browser_audio_enabled)
            if telegram_enabled is not None:
                self._cfg.telegram_enabled = bool(telegram_enabled)
            if telegram_bot_token is not None and telegram_bot_token.strip():
                self._cfg.telegram_bot_token = telegram_bot_token.strip()
            if telegram_chat_id is not None:
                self._cfg.telegram_chat_id = telegram_chat_id.strip()
            return self._cfg

    def play_alert_sound(self) -> None:
        """Phát tiếng bíp cảnh báo trên luồng nền riêng (chống chồng tiếng < 0.8s)."""
        cfg = self.get_config()
        if not cfg.local_audio_enabled or winsound is None:
            return
        now = time.time()
        if now - self._last_beep_ts < 0.8:
            return
        self._last_beep_ts = now

        def _beep() -> None:
            try:
                winsound.Beep(1200, 160)
                winsound.Beep(1600, 200)
            except Exception as exc:
                logger.debug("Không phát được âm thanh local: %s", exc)

        threading.Thread(target=_beep, daemon=True).start()

    def enqueue_intrusion(
        self,
        event_record: dict[str, Any],
        image_path: str,
        on_sent: Optional[Callable[[int, bool], None]] = None,
    ) -> bool:
        """Đưa cảnh báo ảnh vào hàng đợi Telegram nền; trả về True nếu xếp hàng thành công."""
        cfg = self.get_config()
        if not cfg.telegram_enabled or not cfg.telegram_bot_token or not cfg.telegram_chat_id:
            return False

        caption = (
            "🚨 CẢNH BÁO XÂM NHẬP VÙNG CẤM\n"
            f"• Thời gian: {event_record.get('created_at', '')}\n"
            f"• Vùng cấm: {event_record.get('zone_name', '')}\n"
            f"• Track ID: #{event_record.get('track_id', '')}\n"
            f"• Độ tin cậy: {float(event_record.get('confidence', 0.0)):.2f}\n"
            f"• Nguồn: {event_record.get('source_name', '')}"
        )
        task = _TelegramTask(
            event_id=int(event_record["id"]),
            image_path=str(image_path),
            caption=caption,
            on_sent=on_sent,
        )
        try:
            self._queue.put_nowait(task)
            return True
        except queue.Full:
            logger.warning("Hàng đợi Telegram đã đầy, bỏ qua cảnh báo ID #%s", task.event_id)
            return False

    def _telegram_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                task = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if task is None:
                break

            cfg = self.get_config()
            ok = False
            if cfg.telegram_enabled and cfg.telegram_bot_token and cfg.telegram_chat_id:
                url = f"https://api.telegram.org/bot{cfg.telegram_bot_token}/sendPhoto"
                try:
                    img_file = Path(task.image_path)
                    with img_file.open("rb") as f:
                        resp = requests.post(
                            url,
                            data={"chat_id": cfg.telegram_chat_id, "caption": task.caption},
                            files={"photo": (img_file.name, f, "image/jpeg")},
                            timeout=10,
                        )
                    ok = resp.status_code == 200 and bool(resp.json().get("ok", False))
                    if not ok:
                        logger.warning("Telegram API trả về lỗi: %s %s", resp.status_code, resp.text[:200])
                except Exception as exc:
                    logger.warning("Lỗi gửi ảnh Telegram: %s", exc)

            if task.on_sent is not None:
                try:
                    task.on_sent(task.event_id, ok)
                except Exception as exc:
                    logger.debug("Lỗi callback on_sent: %s", exc)
            self._queue.task_done()

    def send_test_message(self) -> dict[str, Any]:
        """Gửi tin nhắn kiểm tra cấu hình Telegram Bot (cho nút 'Gửi tin nhắn test')."""
        cfg = self.get_config()
        if not cfg.telegram_bot_token:
            return {"ok": False, "message": "Chưa cấu hình TELEGRAM_BOT_TOKEN."}
        if not cfg.telegram_chat_id:
            return {"ok": False, "message": "Chưa cấu hình TELEGRAM_CHAT_ID."}

        url = f"https://api.telegram.org/bot{cfg.telegram_bot_token}/sendMessage"
        try:
            resp = requests.post(
                url,
                data={
                    "chat_id": cfg.telegram_chat_id,
                    "text": "✅ Kết nối Telegram Bot thành công từ Hệ thống Virtual Fence!",
                },
                timeout=10,
            )
            data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
            if resp.status_code == 200 and data.get("ok"):
                return {"ok": True, "message": "Đã gửi tin nhắn test thành công!"}
            desc = data.get("description", resp.text[:160])
            return {"ok": False, "message": f"Telegram trả lỗi ({resp.status_code}): {desc}"}
        except Exception as exc:
            return {"ok": False, "message": f"Không thể kết nối Telegram API: {exc}"}

    def stop(self) -> None:
        """Dừng gọn luồng nền Telegram."""
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)
