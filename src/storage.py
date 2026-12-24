"""Lưu trữ lịch sử vi phạm bằng SQLite, ảnh bằng chứng (full + crop) và xuất CSV."""

from __future__ import annotations

import csv
import io
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .counter_fence import CrossingEvent, IntrusionEvent


class EvidenceStorage:
    """Quản lý cơ sở dữ liệu SQLite (WAL) và thư mục ảnh bằng chứng vi phạm."""

    def __init__(self, db_path: Path, evidence_dir: Path) -> None:
        self.db_path = Path(db_path)
        self.evidence_dir = Path(evidence_dir)
        self.full_dir = self.evidence_dir / "full"
        self.crop_dir = self.evidence_dir / "crop"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.full_dir.mkdir(parents=True, exist_ok=True)
        self.crop_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS intrusion_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    source_name TEXT NOT NULL,
                    zone_id TEXT NOT NULL,
                    zone_name TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    confidence REAL NOT NULL,
                    full_image_path TEXT NOT NULL,
                    crop_image_path TEXT NOT NULL,
                    telegram_sent INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS counting_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    source_name TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    direction TEXT NOT NULL,
                    total_in INTEGER NOT NULL,
                    total_out INTEGER NOT NULL
                );
                """
            )
            conn.commit()

    def _crop_person(
        self,
        frame_bgr: np.ndarray,
        bbox: tuple[int, int, int, int],
        pad: int = 12,
    ) -> np.ndarray:
        """Cắt ảnh riêng đối tượng vi phạm với đệm an toàn nằm trong biên khung hình."""
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        cx1 = max(0, x1 - pad)
        cy1 = max(0, y1 - pad)
        cx2 = min(w, x2 + pad)
        cy2 = min(h, y2 + pad)
        if cx2 <= cx1 or cy2 <= cy1:
            return frame_bgr
        return frame_bgr[cy1:cy2, cx1:cx2]

    def save_intrusion(
        self,
        event: IntrusionEvent,
        annotated_frame: np.ndarray,
        raw_frame: np.ndarray,
        source_name: str,
    ) -> dict[str, Any]:
        """Lưu 2 ảnh JPEG (full-frame đã chú thích & crop người vi phạm) và ghi SQLite."""
        dt = datetime.fromtimestamp(event.timestamp)
        created_at = dt.strftime("%Y-%m-%d %H:%M:%S")
        stamp = dt.strftime("%Y%m%d_%H%M%S")
        ms = int((event.timestamp - int(event.timestamp)) * 1000)
        base_name = f"{stamp}_{ms:03d}_z{event.zone_id}_id{event.track_id}.jpg"

        full_abs = self.full_dir / base_name
        crop_abs = self.crop_dir / base_name

        cv2.imwrite(str(full_abs), annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        crop_img = self._crop_person(raw_frame, event.bbox)
        cv2.imwrite(str(crop_abs), crop_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

        full_rel = f"full/{base_name}"
        crop_rel = f"crop/{base_name}"

        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO intrusion_events (
                    created_at, timestamp, source_name, zone_id, zone_name,
                    track_id, confidence, full_image_path, crop_image_path, telegram_sent
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    created_at,
                    float(event.timestamp),
                    str(source_name),
                    event.zone_id,
                    event.zone_name,
                    int(event.track_id),
                    float(event.confidence),
                    full_rel,
                    crop_rel,
                ),
            )
            conn.commit()
            event_id = int(cur.lastrowid)

        return {
            "id": event_id,
            "created_at": created_at,
            "timestamp": float(event.timestamp),
            "source_name": str(source_name),
            "zone_id": event.zone_id,
            "zone_name": event.zone_name,
            "track_id": int(event.track_id),
            "confidence": round(float(event.confidence), 4),
            "full_image_path": full_rel,
            "crop_image_path": crop_rel,
            "full_image_abs": str(full_abs),
            "crop_image_abs": str(crop_abs),
            "telegram_sent": 0,
        }

    def mark_telegram_sent(self, event_id: int, sent: bool = True) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE intrusion_events SET telegram_sent = ? WHERE id = ?",
                (1 if sent else 0, int(event_id)),
            )
            conn.commit()

    def save_counting(
        self,
        event: CrossingEvent,
        total_in: int,
        total_out: int,
        source_name: str,
    ) -> None:
        created_at = datetime.fromtimestamp(event.timestamp).strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO counting_events (
                    created_at, timestamp, source_name, track_id, direction, total_in, total_out
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    float(event.timestamp),
                    str(source_name),
                    int(event.track_id),
                    event.direction,
                    int(total_in),
                    int(total_out),
                ),
            )
            conn.commit()

    def list_intrusions(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM intrusion_events ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        return [dict(r) for r in rows]

    def export_intrusions_csv(self) -> str:
        """Xuất toàn bộ lịch sử vi phạm dạng CSV có BOM UTF-8 để mở chuẩn tiếng Việt trên Excel."""
        rows = self.list_intrusions(limit=10000)
        buf = io.StringIO()
        buf.write("\ufeff")  # UTF-8 BOM
        writer = csv.writer(buf)
        writer.writerow(
            [
                "ID",
                "Thời gian",
                "Nguồn video",
                "Mã vùng",
                "Tên vùng cấm",
                "Track ID",
                "Độ tin cậy",
                "Ảnh full-frame",
                "Ảnh crop",
                "Đã gửi Telegram",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r["id"],
                    r["created_at"],
                    r["source_name"],
                    r["zone_id"],
                    r["zone_name"],
                    r["track_id"],
                    f"{float(r['confidence']):.2f}",
                    r["full_image_path"],
                    r["crop_image_path"],
                    "Có" if r["telegram_sent"] else "Không",
                ]
            )
        return buf.getvalue()

    def clear_events(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM intrusion_events;")
            conn.execute("DELETE FROM counting_events;")
            conn.commit()
