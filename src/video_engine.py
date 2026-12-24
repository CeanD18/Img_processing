"""Động cơ xử lý video hợp nhất dùng chung cho Web Dashboard và chế độ CLI/OpenCV.

Quản lý an toàn luồng (thread-safe):
- Đọc 3 loại nguồn: File MP4, Webcam (index), RTSP URL (có tự thử kết nối lại).
- Giới hạn cạnh dài hợp lý theo phần cứng (960px trên CPU, 1920px trên GPU) để giữ
  nguyên tỷ lệ khung hình cho cả video ngang 16:9 lẫn dọc 9:16 và chuẩn tọa độ [0..1].
- Chạy pipeline: DIPPipeline -> Motion Gate -> YOLOv8+ByteTrack -> Counter/Fence
  -> Visualizer -> SQLite/Evidence -> Âm thanh & Telegram bất đồng bộ.
- Xuất khung hình JPEG mới nhất cho luồng `MJPEG` của FastAPI.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch

from .config import (
    DEFAULT_ZONES_PATH,
    DIPConfig,
    ModelConfig,
    NotificationConfig,
    RuleConfig,
    ZonesConfig,
    get_db_path,
    get_default_source,
    get_evidence_dir,
    load_zones,
    save_zones,
)
from .counter_fence import CounterAndFenceEngine, FrameAnalysisResult
from .detector_tracker import TrackedPerson, YoloByteTracker
from .dip_pipeline import DIPPipeline, DIPResult
from .notifier import AlertNotifier
from .storage import EvidenceStorage
from .visualizer import render_frame

logger = logging.getLogger(__name__)


def _parse_source(raw_source: str) -> int | str:
    """Chuyển chuỗi '0', '1'... thành int (Webcam), giữ nguyên đường dẫn file/RTSP."""
    s = str(raw_source).strip()
    if s.isdigit():
        return int(s)
    return s


def _cap_frame_longest_edge(frame: np.ndarray, max_edge: int) -> np.ndarray:
    """Thu nhỏ khung hình theo cạnh dài nhất (`max(w, h)`) giữ nguyên tỷ lệ khung hình.

    Xử lý đồng đều cả video ngang (16:9: 1920x1080 -> 960x540) lẫn video dọc
    (9:16: 2160x3840 -> 540x960), tránh lãng phí CPU và bảo toàn tọa độ chuẩn hóa [0..1].
    """
    h, w = frame.shape[:2]
    longest = max(w, h)
    if max_edge <= 0 or longest <= max_edge:
        return frame
    scale = float(max_edge) / float(longest)
    # Làm tròn về số chẵn để mã hóa JPEG/video sắc nét và tương thích tốt
    new_w = max(2, int(round((w * scale) / 2.0)) * 2)
    new_h = max(2, int(round((h * scale) / 2.0)) * 2)
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _make_placeholder_jpeg(title: str, subtitle: str = "") -> bytes:
    """Tạo ảnh nền tạm khi chưa bấm Start hoặc đang tải trọng số YOLOv8."""
    canvas = np.zeros((480, 854, 3), dtype=np.uint8)
    canvas[:, :] = (24, 28, 36)
    cv2.rectangle(canvas, (18, 18), (836, 462), (55, 65, 85), 2)
    cv2.putText(
        canvas, title, (60, 225),
        cv2.FONT_HERSHEY_SIMPLEX, 0.95, (235, 240, 250), 2, cv2.LINE_AA,
    )
    if subtitle:
        cv2.putText(
            canvas, subtitle, (60, 270),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 175, 210), 1, cv2.LINE_AA,
        )
    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return buf.tobytes() if ok else b""


class _LatestFrameGrabber:
    """Luồng nền xả buffer cho nguồn trực tiếp (Webcam/RTSP) để luôn lấy khung mới nhất."""

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self._cap = cap
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._frame: Optional[np.ndarray] = None
        self._ok = False
        self._consecutive_failures = 0
        self._thread = threading.Thread(target=self._run, name="LiveFrameGrabber", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop_event.is_set():
            ok, frame = self._cap.read()
            if not ok or frame is None:
                with self._lock:
                    self._ok = False
                    self._consecutive_failures += 1
                self._stop_event.wait(0.05)
                continue
            with self._lock:
                self._ok = True
                self._consecutive_failures = 0
                self._frame = frame

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        with self._lock:
            if not self._ok or self._frame is None:
                return False, None
            frame = self._frame
            self._frame = None
            return True, frame

    @property
    def consecutive_failures(self) -> int:
        with self._lock:
            return self._consecutive_failures

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)


class VideoProcessingEngine:
    """Bộ điều phối trung tâm cho toàn hệ thống Virtual Fence."""

    def __init__(
        self,
        zones_path: Path = DEFAULT_ZONES_PATH,
        db_path: Optional[Path] = None,
        evidence_dir: Optional[Path] = None,
    ) -> None:
        self.zones_path = Path(zones_path)
        self._lock = threading.RLock()
        self._tracker_lock = threading.Lock()

        self.dip_cfg = DIPConfig()
        self.model_cfg = ModelConfig()
        self.rule_cfg = RuleConfig()
        self.zones_cfg: ZonesConfig = load_zones(self.zones_path)
        self.notif_cfg = NotificationConfig()

        self.dip_pipeline = DIPPipeline()
        self.counter_engine = CounterAndFenceEngine()
        self.storage = EvidenceStorage(
            db_path=db_path or get_db_path(),
            evidence_dir=evidence_dir or get_evidence_dir(),
        )
        self.notifier = AlertNotifier(self.notif_cfg)
        self.tracker: Optional[YoloByteTracker] = None

        self._source_raw: str = get_default_source()
        self._loop_file: bool = True
        self._running: bool = False
        self._run_id: int = 0
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._latest_jpeg: bytes = _make_placeholder_jpeg(
            "HE THONG SAN SANG (VIRTUAL FENCE)",
            "Chon nguon video va nhan 'Bat dau' de giam sat",
        )
        self._frame_seq: int = 0
        self._frame_cond = threading.Condition(self._lock)
        self._is_cpu: bool = not torch.cuda.is_available()
        # Giới hạn cạnh dài nhất theo phần cứng (960px trên CPU, 1920px trên GPU CUDA)
        self._max_cpu_edge: int = 960
        self._max_gpu_edge: int = 1920
        self._rtsp_timeout_sec: float = 5.0
        self._rtsp_retry_delay_sec: float = 1.5
        self._last_error: str = ""
        self._stats: dict[str, Any] = {
            "running": False,
            "source": self._source_raw,
            "fps": 0.0,
            "device": "Chưa nạp",
            "in_count": 0,
            "out_count": 0,
            "active_intrusions": 0,
            "motion_ratio": 0.0,
            "motion_state": "IDLE",
            "otsu_threshold": 0.0,
            "last_event_id": 0,
            "last_error": "",
        }
        self._last_tracks: list[TrackedPerson] = []
        self._pending_model_reload: Optional[str] = None

    def _ensure_tracker(self) -> YoloByteTracker:
        with self._lock:
            target_model = self._pending_model_reload or self.model_cfg.model_name
            tracker_yaml = self.model_cfg.tracker_yaml
            self._pending_model_reload = None

        reloaded = False
        with self._tracker_lock:
            if self.tracker is None:
                self.tracker = YoloByteTracker(model_name=target_model, tracker_yaml=tracker_yaml)
            elif self.tracker.model_name != target_model:
                try:
                    self.tracker.reload(target_model)
                    reloaded = True
                except Exception as exc:
                    msg = f"Không tải được mô hình {target_model}: {exc}"
                    logger.error(msg)
                    with self._lock:
                        self.model_cfg.model_name = self.tracker.model_name
                        self._last_error = msg
                        self._stats["last_error"] = msg
            tracker = self.tracker

        if reloaded:
            # Bộ theo vết mới cấp lại ID từ #1 -> xóa quỹ đạo cũ tránh nối nhầm người
            with self._lock:
                self.counter_engine.reset_tracks()
                self._last_error = ""
                self._stats["last_error"] = ""

        with self._lock:
            self._stats["device"] = tracker.device_label()
        return tracker

    def _open_capture(self, source: int | str, is_live: bool) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(source)
        if is_live and cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def process_single_frame(
        self,
        raw_frame: np.ndarray,
        source_name: str,
        fps: float = 0.0,
        save_evidence: bool = True,
        now_ts: Optional[float] = None,
    ) -> tuple[np.ndarray, DIPResult, FrameAnalysisResult]:
        """Xử lý đồng bộ 1 khung hình (dùng chung cho cả Web loop, CLI và kiểm thử)."""
        max_edge = self._max_cpu_edge if self._is_cpu else self._max_gpu_edge
        raw_frame = _cap_frame_longest_edge(raw_frame, max_edge)

        with self._lock:
            dip_cfg = replace(self.dip_cfg)
            model_cfg = replace(self.model_cfg)
            rule_cfg = replace(self.rule_cfg)
            zones_cfg = self.zones_cfg

        # 1) Tiền xử lý ảnh số + Motion Gate (Frame-Diff + Otsu + Hình thái học)
        dip_result = self.dip_pipeline.process(raw_frame, dip_cfg)

        # 2) YOLOv8 + ByteTrack (bỏ qua suy luận khi Motion Gate bật và cảnh tĩnh)
        tracker = self._ensure_tracker()
        if dip_result.has_motion:
            with self._tracker_lock:
                tracks = tracker.track(
                    dip_result.processed_frame,
                    conf=model_cfg.conf,
                    imgsz=model_cfg.imgsz,
                    max_det=300,
                )
            self._last_tracks = tracks
        else:
            tracks = []
            self._last_tracks = []

        # 3) Đếm vào/ra + kiểm tra nhiều vùng cấm đa giác (an toàn với reset_counts từ Web UI)
        with self._lock:
            analysis = self.counter_engine.update(
                tracks=tracks,
                zones_cfg=zones_cfg,
                frame_shape=raw_frame.shape,
                rule_cfg=rule_cfg,
                epsilon_ratio=dip_cfg.dp_epsilon_ratio,
                now_ts=now_ts,
            )
            last_event_id = int(self._stats.get("last_event_id", 0))

        # 4) Kết xuất ảnh hiển thị bằng Alpha-blending theo view_mode
        rendered = render_frame(
            raw_frame=raw_frame,
            dip_result=dip_result,
            analysis=analysis,
            zones_cfg=zones_cfg,
            dip_cfg=dip_cfg,
            fps=fps,
            device_label=tracker.device_label(),
            view_mode=dip_cfg.view_mode,
            alpha=dip_cfg.alpha_blend,
        )

        # 5) Lưu DB + ảnh bằng chứng full/crop + phát cảnh báo không chặn luồng
        if save_evidence:
            for cross in analysis.new_crossings:
                self.storage.save_counting(cross, analysis.total_in, analysis.total_out, source_name)
            for intr in analysis.new_intrusions:
                rec = self.storage.save_intrusion(intr, rendered, raw_frame, source_name)
                last_event_id = rec["id"]
                self.notifier.play_alert_sound()
                self.notifier.enqueue_intrusion(
                    rec,
                    rec["full_image_abs"],
                    on_sent=lambda eid, ok: self.storage.mark_telegram_sent(eid, ok),
                )

        with self._lock:
            self._stats.update(
                {
                    "fps": round(float(fps), 2),
                    "device": tracker.device_label(),
                    "in_count": self.counter_engine.total_in,
                    "out_count": self.counter_engine.total_out,
                    "active_intrusions": analysis.active_intrusion_count,
                    "motion_ratio": round(dip_result.motion_ratio, 5),
                    "motion_state": "MOTION" if dip_result.has_motion else "STANDBY",
                    "otsu_threshold": round(dip_result.otsu_threshold, 1),
                    "last_event_id": last_event_id,
                }
            )
        return rendered, dip_result, analysis

    def _reset_stream_state(self) -> None:
        """Đặt lại trạng thái tiền xử lý, ByteTrack và quỹ đạo khi mở nguồn mới hoặc lặp video."""
        self.dip_pipeline.reset()
        with self._tracker_lock:
            if self.tracker is not None:
                self.tracker.reset_tracker()
        with self._lock:
            self.counter_engine.reset_tracks()

    def _run_loop(self, run_id: int, stop_event: threading.Event, source_raw: str, loop_file: bool) -> None:
        source = _parse_source(source_raw)
        is_rtsp = isinstance(source, str) and source.lower().startswith("rtsp://")
        is_file = isinstance(source, str) and not is_rtsp
        is_live = not is_file

        self._set_latest_jpeg(
            _make_placeholder_jpeg(
                "DANG TAI MO HINH YOLOv8...",
                f"Nguon: {Path(source_raw).name if is_file else source_raw}",
            ),
            run_id=run_id,
        )
        try:
            self._ensure_tracker()
        except Exception as exc:
            msg = f"Lỗi nạp mô hình YOLOv8: {exc}"
            logger.exception(msg)
            self._set_error(msg, run_id=run_id)
            return

        if stop_event.is_set():
            return

        self._reset_stream_state()

        cap = self._open_capture(source, is_live)
        if not cap.isOpened():
            msg = f"Không mở được nguồn video: {source_raw}"
            logger.error(msg)
            cap.release()
            self._set_error(msg, run_id=run_id)
            return

        grabber: Optional[_LatestFrameGrabber] = _LatestFrameGrabber(cap) if is_live else None
        source_label = Path(source_raw).name if is_file else str(source_raw)
        fps_smooth = 0.0
        prev_t = time.perf_counter()
        last_live_ok = time.perf_counter()

        try:
            while not stop_event.is_set():
                if grabber is not None:
                    ok, frame = grabber.read()
                    if not ok or frame is None:
                        # Tự động kết nối lại RTSP nếu mất tín hiệu vượt quá ngưỡng timeout
                        if is_rtsp and (time.perf_counter() - last_live_ok) >= self._rtsp_timeout_sec:
                            logger.warning("Mất tín hiệu RTSP (%s), đang thử kết nối lại...", source_raw)
                            grabber.stop()
                            cap.release()
                            self._set_latest_jpeg(
                                _make_placeholder_jpeg("DANG KET NOI LAI RTSP...", source_label[:70]),
                                run_id=run_id,
                            )
                            if stop_event.wait(self._rtsp_retry_delay_sec):
                                break
                            cap = self._open_capture(source, is_live=True)
                            if not cap.isOpened():
                                cap.release()
                                last_live_ok = time.perf_counter() - (self._rtsp_timeout_sec - self._rtsp_retry_delay_sec)
                                continue
                            self._reset_stream_state()
                            grabber = _LatestFrameGrabber(cap)
                            last_live_ok = time.perf_counter()
                            prev_t = last_live_ok
                            continue
                        stop_event.wait(0.015)
                        continue
                    last_live_ok = time.perf_counter()
                else:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        if is_file and loop_file:
                            seek_ok = cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            if seek_ok:
                                ok_first, frame = cap.read()
                            else:
                                ok_first, frame = False, None
                            if not ok_first or frame is None:
                                cap.release()
                                cap = self._open_capture(source, is_live=False)
                                if not cap.isOpened():
                                    break
                                ok_first, frame = cap.read()
                                if not ok_first or frame is None:
                                    break
                            self._reset_stream_state()
                            prev_t = time.perf_counter()
                        else:
                            break

                if stop_event.is_set():
                    break

                now_t = time.perf_counter()
                dt = max(1e-4, now_t - prev_t)
                prev_t = now_t
                inst_fps = 1.0 / dt
                fps_smooth = inst_fps if fps_smooth == 0.0 else (0.85 * fps_smooth + 0.15 * inst_fps)

                rendered, _dip, _ana = self.process_single_frame(
                    raw_frame=frame,
                    source_name=source_label,
                    fps=fps_smooth,
                    save_evidence=True,
                )
                ok_enc, buf = cv2.imencode(".jpg", rendered, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                if ok_enc:
                    self._set_latest_jpeg(buf.tobytes(), run_id=run_id)
        except Exception as exc:
            msg = f"Lỗi vòng lặp xử lý video: {exc}"
            logger.exception(msg)
            self._set_error(msg, run_id=run_id)
        finally:
            if grabber is not None:
                grabber.stop()
            cap.release()
            with self._lock:
                # Chỉ cập nhật trạng thái dừng nếu chưa có phiên chạy mới hơn
                if self._run_id == run_id:
                    self._running = False
                    self._stats["running"] = False
                    self._stats["motion_state"] = "IDLE"
                    self._frame_cond.notify_all()

    def _set_latest_jpeg(self, data: bytes, run_id: Optional[int] = None) -> None:
        with self._lock:
            if run_id is not None and self._run_id != run_id:
                return
            self._latest_jpeg = data
            self._frame_seq += 1
            self._frame_cond.notify_all()

    def _set_error(self, message: str, run_id: Optional[int] = None) -> None:
        with self._lock:
            if run_id is not None and self._run_id != run_id:
                return
            self._last_error = message
            self._running = False
            self._stats["running"] = False
            self._stats["last_error"] = message
        self._set_latest_jpeg(_make_placeholder_jpeg("LOI NGUON / MO HINH", message[:90]), run_id=run_id)

    def start(self, source_raw: Optional[str] = None, loop_file: bool = True) -> None:
        """Khởi động luồng xử lý video (dừng luồng cũ trước nếu đang chạy)."""
        self.stop()
        with self._lock:
            if source_raw is not None and str(source_raw).strip():
                self._source_raw = str(source_raw).strip()
            self._loop_file = loop_file
            self._last_error = ""
            self._stats["last_error"] = ""
            self._stats["source"] = self._source_raw
            self._stats["running"] = True
            self._running = True
            self._run_id += 1
            run_id = self._run_id
            stop_event = threading.Event()
            self._stop_event = stop_event
            target_src = self._source_raw

        self._thread = threading.Thread(
            target=self._run_loop,
            args=(run_id, stop_event, target_src, loop_file),
            name=f"VideoEngineWorker-{run_id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Dừng gọn luồng xử lý video hiện tại."""
        with self._lock:
            stop_event = self._stop_event
            thread = self._thread
        stop_event.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        with self._lock:
            self._running = False
            self._stats["running"] = False
            self._stats["motion_state"] = "IDLE"
            self._frame_cond.notify_all()

    def shutdown(self) -> None:
        """Giải phóng hoàn toàn video thread và Telegram worker khi thoát ứng dụng."""
        self.stop()
        self.notifier.stop()

    def reset_counts(self) -> None:
        with self._lock:
            self.counter_engine.reset_counts()
            self._stats["in_count"] = 0
            self._stats["out_count"] = 0
            self._stats["active_intrusions"] = 0

    def get_latest_jpeg(self) -> bytes:
        with self._lock:
            return self._latest_jpeg

    def wait_for_frame(self, last_seq: int, timeout: float = 1.0) -> tuple[int, bytes]:
        """Chờ cho tới khi có khung hình JPEG mới (tránh gửi trùng khung làm lag trình duyệt)."""
        with self._frame_cond:
            if self._frame_seq == last_seq:
                self._frame_cond.wait(timeout=timeout)
            return self._frame_seq, self._latest_jpeg

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "stats": dict(self._stats),
                "dip": self.dip_cfg.to_dict(),
                "model": self.model_cfg.to_dict(),
                "rules": self.rule_cfg.to_dict(),
                "notifications": self.notifier.get_config().to_public_dict(),
                "zones": self.zones_cfg.to_dict(),
            }

    def update_dip(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            for key, value in patch.items():
                if hasattr(self.dip_cfg, key) and value is not None:
                    setattr(self.dip_cfg, key, value)
            self.dip_cfg.sanitize()
            return self.dip_cfg.to_dict()

    def update_model(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            old_name = self.model_cfg.model_name
            for key, value in patch.items():
                if key in {"model_name", "imgsz", "conf"} and value is not None:
                    setattr(self.model_cfg, key, value)
            self.model_cfg.sanitize()
            if self.model_cfg.model_name != old_name:
                self._pending_model_reload = self.model_cfg.model_name
            return self.model_cfg.to_dict()

    def update_rules(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            for key, value in patch.items():
                if hasattr(self.rule_cfg, key) and value is not None:
                    setattr(self.rule_cfg, key, value)
            self.rule_cfg.sanitize()
            return self.rule_cfg.to_dict()

    def update_zones(self, zones_data: dict[str, Any]) -> dict[str, Any]:
        new_cfg = ZonesConfig.from_dict(zones_data)
        with self._lock:
            self.zones_cfg = new_cfg
            save_zones(new_cfg, self.zones_path)
            return new_cfg.to_dict()

    def update_notifications(self, patch: dict[str, Any]) -> dict[str, Any]:
        cfg = self.notifier.update_config(
            local_audio_enabled=patch.get("local_audio_enabled"),
            browser_audio_enabled=patch.get("browser_audio_enabled"),
            telegram_enabled=patch.get("telegram_enabled"),
            telegram_bot_token=patch.get("telegram_bot_token"),
            telegram_chat_id=patch.get("telegram_chat_id"),
        )
        with self._lock:
            self.notif_cfg = cfg
        return cfg.to_public_dict()
