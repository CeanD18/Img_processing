"""Wrapper gọn sạch cho Ultralytics YOLOv8 + ByteTrack thuần PyTorch.

- Tự động phát hiện thiết bị: `cuda` trên máy bảo vệ có GPU rời, `cpu` trên máy test.
- Chỉ lọc lớp người (`classes=[0]` trong bộ dữ liệu COCO).
- Hỗ trợ đổi nóng giữa `yolov8n.pt` và `yolov8s.pt` trực tiếp trên Web Dashboard.
- Đồng bộ động ngưỡng ByteTrack (`track_high_thresh`, `track_low_thresh`, `new_track_thresh`)
  theo thanh trượt `conf` và cấp sàn detection thấp cho Giai đoạn 2 (Second Association)
  để không bỏ sót người ở xa hoặc bị che khuất một phần trong đám đông.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.trackers import register_tracker

from .config import DEFAULT_BYTETRACK_PATH, DEFAULT_CONF, MAX_CONF, MIN_CONF, PROJECT_ROOT
from .geometry import Point2D, get_bottom_center

logger = logging.getLogger(__name__)


def _resolve_model_weights(model_name: str) -> str:
    """Ưu tiên nạp file trọng số có sẵn tại thư mục gốc dự án `xla/` dù chạy từ thư mục nào."""
    p = Path(model_name)
    if p.is_file():
        return str(p)
    project_candidate = PROJECT_ROOT / model_name
    if project_candidate.is_file():
        return str(project_candidate)
    return model_name


def _configure_cpu_threads() -> None:
    """Tối ưu số luồng PyTorch khi chạy CPU: chừa 1 luồng trống cho Web/UI khỏi đơ."""
    if not torch.cuda.is_available():
        logical = os.cpu_count() or 2
        target = max(2, logical - 1) if logical >= 4 else logical
        try:
            torch.set_num_threads(target)
        except Exception:
            pass


def _compute_bytetrack_thresholds(conf: float) -> tuple[float, float, float]:
    """Tính bộ ngưỡng nhất quán cho YOLOv8 + ByteTrack từ ngưỡng người dùng `conf`.

    Trả về `(det_conf, track_high_thresh, track_low_thresh)`:
    - `track_high_thresh` = `new_track_thresh` = `conf` (người dùng chỉnh thanh trượt có hiệu lực ngay).
    - `det_conf` thấp hơn (`<= 0.10` và `<= conf/2`) để giữ các detection yếu chuyển vào
      Giai đoạn 2 của ByteTrack (khôi phục vết khi bị che khuất tạm thời).
    - `track_low_thresh` thấp hơn `det_conf` một chút vì ByteTrack kiểm tra bất đẳng thức chặt `score > track_low_thresh`.
    """
    high = round(max(MIN_CONF, min(MAX_CONF, float(conf))), 3)
    det_conf = round(max(0.05, min(0.10, high * 0.5)), 3)
    low = round(max(0.04, det_conf - 0.005), 3)
    return det_conf, high, low


@dataclass
class TrackedPerson:
    """Thông tin một người đang được ByteTrack theo vết trong khung hình."""

    track_id: int
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) theo pixel
    confidence: float
    foot_point: Point2D  # Điểm neo chân người (bottom-center)


class YoloByteTracker:
    """Bộ phát hiện người (YOLOv8) kết hợp theo vết đa đối tượng (ByteTrack)."""

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        tracker_yaml: str | Path = DEFAULT_BYTETRACK_PATH,
    ) -> None:
        _configure_cpu_threads()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = model_name
        self.tracker_yaml = Path(tracker_yaml)
        self._last_frame_shape: Optional[tuple[int, int]] = None
        self._desired_thresholds: tuple[float, float, float] = _compute_bytetrack_thresholds(DEFAULT_CONF)
        logger.info("Khởi tạo YOLOv8 (%s) trên thiết bị: %s", self.model_name, self.device)
        self.model = self._load_model(self.model_name)

    def _load_model(self, model_name: str) -> YOLO:
        """Tải mô hình YOLOv8 thuần PyTorch và gắn callback đồng bộ ngưỡng ByteTrack."""
        model = YOLO(_resolve_model_weights(model_name))
        # Đăng ký trước callback tracker của Ultralytics, rồi gắn callback đồng bộ ở vị trí sau
        # để luôn cập nhật đúng ngưỡng ByteTrack ngay từ khung hình đầu tiên.
        register_tracker(model, persist=True)
        model.add_callback("on_predict_start", self._on_predict_start_sync)
        return model

    def _on_predict_start_sync(self, predictor: object) -> None:
        """Cập nhật ngưỡng ByteTrack sau khi Ultralytics khởi tạo `predictor.trackers`."""
        self._apply_thresholds_to_predictor(predictor)

    def _apply_thresholds_to_predictor(self, predictor: object | None) -> None:
        if predictor is None or not hasattr(predictor, "trackers"):
            return
        _det_conf, high, low = self._desired_thresholds
        for tracker in getattr(predictor, "trackers", ()):
            args = getattr(tracker, "args", None)
            if args is None:
                continue
            args.track_high_thresh = high
            args.new_track_thresh = high
            args.track_low_thresh = low

    def device_label(self) -> str:
        """Nhãn hiển thị thiết bị phần cứng (CUDA/GPU hoặc CPU)."""
        if self.device == "cuda":
            try:
                name = torch.cuda.get_device_name(0)
                return f"CUDA ({name})"
            except Exception:
                return "CUDA"
        return "CPU"

    def reload(self, model_name: str) -> None:
        """Tải lại trọng số mới an toàn (nếu lỗi giữ nguyên mô hình hiện tại)."""
        if model_name == self.model_name:
            return
        logger.info("Đang chuyển mô hình từ %s -> %s", self.model_name, model_name)
        new_model = self._load_model(model_name)
        self.model = new_model
        self.model_name = model_name
        self._last_frame_shape = None

    def reset_tracker(self) -> None:
        """Đặt lại trạng thái bộ nhớ Kalman/ID của ByteTrack khi đổi nguồn hoặc kích thước ảnh."""
        self._last_frame_shape = None
        predictor = getattr(self.model, "predictor", None)
        if predictor is not None and hasattr(predictor, "trackers"):
            for tracker in predictor.trackers:
                if hasattr(tracker, "reset"):
                    tracker.reset()

    def track(
        self,
        frame_bgr: np.ndarray,
        conf: float = DEFAULT_CONF,
        imgsz: int = 640,
        iou: float = 0.70,
        max_det: int = 300,
    ) -> list[TrackedPerson]:
        """Chạy phát hiện + theo vết trên một khung hình BGR, trả về danh sách người."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        h, w = frame_bgr.shape[:2]
        if self._last_frame_shape is not None and self._last_frame_shape != (h, w):
            # Tự đặt lại Kalman khi độ phân giải khung thay đổi (ví dụ đổi nguồn/xoay khung)
            self.reset_tracker()
        self._last_frame_shape = (h, w)

        det_conf, high, low = _compute_bytetrack_thresholds(conf)
        self._desired_thresholds = (det_conf, high, low)
        self._apply_thresholds_to_predictor(getattr(self.model, "predictor", None))

        with torch.inference_mode():
            results = self.model.track(
                source=frame_bgr,
                persist=True,
                tracker=str(self.tracker_yaml),
                classes=[0],  # Lớp 0 = 'person' trong COCO
                conf=det_conf,  # Sàn thấp để ByteTrack Giai đoạn 2 nhận detection bị che khuất
                iou=float(iou),
                max_det=int(max_det),
                imgsz=int(imgsz),
                device=self.device,
                verbose=False,
            )
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0 or boxes.id is None:
            return []

        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        id_arr = boxes.id.cpu().numpy().astype(int)

        max_x = max(0, w - 1)
        max_y = max(0, h - 1)
        persons: list[TrackedPerson] = []
        for bbox_raw, score, tid in zip(xyxy_arr, conf_arr, id_arr):
            x1 = max(0, min(max_x, int(round(float(bbox_raw[0])))))
            y1 = max(0, min(max_y, int(round(float(bbox_raw[1])))))
            x2 = max(0, min(max_x, int(round(float(bbox_raw[2])))))
            y2 = max(0, min(max_y, int(round(float(bbox_raw[3])))))
            if x2 <= x1 or y2 <= y1:
                continue
            foot = get_bottom_center((x1, y1, x2, y2))
            persons.append(
                TrackedPerson(
                    track_id=int(tid),
                    bbox=(x1, y1, x2, y2),
                    confidence=float(score),
                    foot_point=foot,
                )
            )
        return persons
