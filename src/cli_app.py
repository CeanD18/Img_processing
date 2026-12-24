"""Chế độ chạy nhanh trực tiếp bằng cửa sổ OpenCV / dòng lệnh (CLI).

Ví dụ sử dụng:
    python -m src.cli_app --source data/samples/people_demo.mp4
    python -m src.cli_app --source 0 --model yolov8n.pt --imgsz 640
    python -m src.cli_app --source rtsp://user:pass@ip:554/stream1

Phím tắt khi mở cửa sổ OpenCV:
    g : bật/tắt biến đổi Gamma (gamma=0.7)
    c : bật/tắt tăng tương phản CLAHE
    f : xoay vòng bộ lọc khử nhiễu (none -> gaussian -> median -> bilateral)
    m : bật/tắt Motion Gate (Frame-Diff + Otsu + Hình thái học)
    v : chuyển chế độ xem (result -> preprocessed -> motion_mask -> original)
    r : đặt lại bộ đếm IN/OUT
    q / ESC : thoát
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2

from .config import ALLOWED_IMGSZ, ALLOWED_MODELS, DEFAULT_CONF, DEFAULT_ZONES_PATH
from .video_engine import VideoProcessingEngine, _parse_source

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

_FILTERS = ["none", "gaussian", "median", "bilateral"]
_VIEWS = ["result", "preprocessed", "motion_mask", "original"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hệ thống Đếm người ra/vào & Cảnh báo vùng cấm (CLI / OpenCV)"
    )
    parser.add_argument(
        "--source",
        default="data/samples/people_demo.mp4",
        help="Đường dẫn file MP4, index webcam (vd: 0), hoặc URL RTSP",
    )
    parser.add_argument("--model", default="yolov8n.pt", choices=list(ALLOWED_MODELS))
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        choices=list(ALLOWED_IMGSZ),
        help="Mặc định tự chọn: 480 (CPU) / 640 (CUDA)",
    )
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF)
    parser.add_argument("--zones", default=str(DEFAULT_ZONES_PATH))
    parser.add_argument("--no-display", action="store_true", help="Chạy không mở cửa sổ GUI")
    parser.add_argument("--max-frames", type=int, default=0, help="Giới hạn số khung (0 = không giới hạn)")
    parser.add_argument("--save-output", default="", help="Đường dẫn lưu video kết quả MP4 (tùy chọn)")
    parser.add_argument("--no-evidence", action="store_true", help="Không ghi DB/ảnh bằng chứng khi test nhanh")
    args = parser.parse_args()

    engine = VideoProcessingEngine(zones_path=Path(args.zones))
    model_patch = {"model_name": args.model, "conf": args.conf}
    if args.imgsz is not None:
        model_patch["imgsz"] = args.imgsz
    engine.update_model(model_patch)

    source = _parse_source(args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Không mở được nguồn video: {args.source}")

    source_label = Path(args.source).name if isinstance(source, str) and not source.startswith("rtsp://") else str(args.source)
    writer = None
    frame_idx = 0
    fps_smooth = 0.0
    prev_t = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            now_t = time.perf_counter()
            dt = max(1e-4, now_t - prev_t)
            prev_t = now_t
            inst_fps = 1.0 / dt
            fps_smooth = inst_fps if fps_smooth == 0.0 else (0.85 * fps_smooth + 0.15 * inst_fps)

            rendered, _dip, analysis = engine.process_single_frame(
                raw_frame=frame,
                source_name=source_label,
                fps=fps_smooth,
                save_evidence=not args.no_evidence,
            )
            frame_idx += 1

            if args.save_output and writer is None:
                h, w = rendered.shape[:2]
                out_path = Path(args.save_output)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out_path), fourcc, 25.0, (w, h))
            if writer is not None:
                writer.write(rendered)

            if not args.no_display:
                cv2.imshow("Virtual Fence - OpenCV/CLI", rendered)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("g"):
                    cur = engine.dip_cfg.gamma_enabled
                    engine.update_dip({"gamma_enabled": not cur, "gamma": 0.7 if not cur else 1.0})
                    logger.info("Gamma: %s", engine.dip_cfg.gamma_enabled)
                elif key == ord("c"):
                    cur = engine.dip_cfg.clahe_enabled
                    engine.update_dip({"clahe_enabled": not cur})
                    logger.info("CLAHE: %s", engine.dip_cfg.clahe_enabled)
                elif key == ord("f"):
                    idx = (_FILTERS.index(engine.dip_cfg.denoise_method) + 1) % len(_FILTERS)
                    engine.update_dip({"denoise_method": _FILTERS[idx]})
                    logger.info("Bộ lọc khử nhiễu: %s", _FILTERS[idx])
                elif key == ord("m"):
                    cur = engine.dip_cfg.motion_gate_enabled
                    engine.update_dip({"motion_gate_enabled": not cur})
                    logger.info("Motion Gate: %s", engine.dip_cfg.motion_gate_enabled)
                elif key == ord("v"):
                    idx = (_VIEWS.index(engine.dip_cfg.view_mode) + 1) % len(_VIEWS)
                    engine.update_dip({"view_mode": _VIEWS[idx]})
                    logger.info("Chế độ xem: %s", _VIEWS[idx])
                elif key == ord("r"):
                    engine.reset_counts()
                    logger.info("Đã đặt lại bộ đếm IN/OUT")

            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break

        state = engine.get_state()["stats"]
        logger.info(
            "Hoàn tất %d khung | Thiết bị: %s | FPS TB: %.2f | IN: %d | OUT: %d",
            frame_idx, state["device"], state["fps"], state["in_count"], state["out_count"],
        )
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        engine.shutdown()


if __name__ == "__main__":
    main()
