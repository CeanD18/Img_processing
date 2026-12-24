"""Script chuẩn bị video mẫu để kiểm thử hệ thống Virtual Fence.

Chức năng:
1. Tải video giám sát người đi bộ mã nguồn mở (`people-detection.mp4` từ
   kho `intel-iot-devkit/sample-videos`, dự phòng `vtest.avi` từ `opencv/samples`)
   về `data/samples/people_demo.mp4`.
2. Tạo video mô phỏng offline `data/samples/synthetic_demo.mp4` (xác định 100%).
3. Tùy chọn `--crowd`: tải bộ video đám đông người đi bộ tỉ lệ **16:9 ngang (HD >=720p)**
   mã nguồn mở (phố đi bộ, quảng trường, chợ trong nhà, ga tàu điện ngầm, phố giờ cao điểm)
   và cắt khung 16:9 `crowd_market_square_16x9.mp4` từ `crowd_market_square_hd.mp4`.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import SAMPLES_DIR

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SAMPLE_URLS = [
    (
        "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/people-detection.mp4",
        SAMPLES_DIR / "people_demo.mp4",
    ),
    (
        "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/vtest.avi",
        SAMPLES_DIR / "vtest_demo.avi",
    ),
]

# Bộ video đám đông người đi bộ 16:9 ngang (HD >= 720p, tốc độ thực, giấy phép mở)
LANDSCAPE_CROWD_URLS = [
    (
        "https://raw.githubusercontent.com/FoundationVision/ByteTrack/main/videos/palace.mp4",
        SAMPLES_DIR / "crowd_palace_bytetrack.mp4",
    ),
    (
        "https://media.roboflow.com/supervision/video-examples/people-walking.mp4",
        SAMPLES_DIR / "hd_people_walking.mp4",
    ),
    (
        "https://raw.githubusercontent.com/shivansh-jain-e2e/TownCentreXVID/main/TownCentre-20s.mp4",
        SAMPLES_DIR / "crowd_town_centre_hd.mp4",
    ),
    (
        "https://assets.mixkit.co/videos/1516/1516-720.mp4",
        SAMPLES_DIR / "crowd_plaza_walk_hd.mp4",
    ),
    (
        "https://assets.mixkit.co/videos/3428/3428-720.mp4",
        SAMPLES_DIR / "crowd_dusk_street_hd.mp4",
    ),
    (
        "https://assets.mixkit.co/videos/4147/4147-720.mp4",
        SAMPLES_DIR / "crowd_indoor_market_hd.mp4",
    ),
    (
        "https://assets.mixkit.co/videos/4454/4454-720.mp4",
        SAMPLES_DIR / "crowd_tokyo_subway_hd.mp4",
    ),
]


def _download_file(url: str, dst: Path, timeout: int = 25) -> bool:
    if dst.exists() and dst.stat().st_size > 100_000:
        logger.info("Đã có sẵn video: %s (%.2f MB)", dst.name, dst.stat().st_size / 1e6)
        return True
    try:
        logger.info("Đang tải video mẫu từ: %s", url)
        with requests.get(url, stream=True, timeout=timeout) as resp:
            if resp.status_code != 200:
                logger.warning("Tải thất bại (HTTP %s): %s", resp.status_code, url)
                return False
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(dst.suffix + ".part")
            with tmp.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=128 * 1024):
                    if chunk:
                        f.write(chunk)
            tmp.replace(dst)
        cap = cv2.VideoCapture(str(dst))
        ok = cap.isOpened()
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if ok and frames > 10:
            logger.info("Tải thành công: %s (%d khung, %.2f MB)", dst.name, frames, dst.stat().st_size / 1e6)
            return True
        logger.warning("File tải về không đọc được: %s", dst)
        dst.unlink(missing_ok=True)
        return False
    except Exception as exc:
        logger.warning("Không tải được %s: %s", url, exc)
        return False


def _draw_person_silhouette(canvas: np.ndarray, cx: int, foot_y: int, scale: float, shirt_bgr: tuple[int, int, int]) -> None:
    """Vẽ hình người đi bộ đơn giản để kiểm thử offline (Motion Gate, vạch đếm, vùng cấm)."""
    head_r = int(12 * scale)
    torso_h = int(42 * scale)
    torso_w = int(24 * scale)
    leg_h = int(34 * scale)

    # Chân
    cv2.line(canvas, (cx - int(6 * scale), foot_y - leg_h), (cx - int(9 * scale), foot_y), (40, 45, 55), max(2, int(7 * scale)))
    cv2.line(canvas, (cx + int(6 * scale), foot_y - leg_h), (cx + int(9 * scale), foot_y), (40, 45, 55), max(2, int(7 * scale)))
    # Thân
    cv2.rectangle(
        canvas,
        (cx - torso_w // 2, foot_y - leg_h - torso_h),
        (cx + torso_w // 2, foot_y - leg_h),
        shirt_bgr,
        -1,
    )
    # Đầu
    cv2.circle(
        canvas,
        (cx, foot_y - leg_h - torso_h - head_r - 2),
        head_r,
        (190, 205, 225),
        -1,
    )


def create_synthetic_demo(dst: Path, width: int = 640, height: int = 360, fps: int = 25, seconds: int = 12) -> Path:
    """Sinh video mô phỏng hành lang (offline 100%) có 3 đối tượng chuyển động rõ ràng."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(dst), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Không mở được VideoWriter cho: {dst}")

    total_frames = fps * seconds
    for i in range(total_frames):
        t = i / float(fps)
        # Nền hành lang có vân nhẹ để test CLAHE/Gamma/Filter
        bg = np.full((height, width, 3), (48, 54, 64), dtype=np.uint8)
        cv2.rectangle(bg, (0, height // 2 - 20), (width, height), (72, 78, 88), -1)
        for gx in range(0, width, 80):
            cv2.line(bg, (gx, height // 2 - 20), (gx, height), (60, 66, 76), 1)
        cv2.putText(
            bg, f"SYNTHETIC TEST VIDEO  t={t:05.2f}s", (14, 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 195, 215), 1, cv2.LINE_AA,
        )

        # Người 1: đi từ trên xuống dưới (cắt vạch IN)
        y1 = int(120 + (t / seconds) * 215)
        _draw_person_silhouette(bg, 190, y1, 0.95, (180, 90, 50))
        # Người 2: đi từ dưới lên trên (cắt vạch OUT)
        y2 = int(340 - (t / seconds) * 215)
        _draw_person_silhouette(bg, 320, y2, 0.95, (60, 160, 80))
        # Người 3: đi từ giữa sang phải bước vào vùng cấm
        x3 = int(350 + (t / seconds) * 210)
        _draw_person_silhouette(bg, x3, 250, 0.95, (60, 80, 200))

        writer.write(bg)

    writer.release()
    logger.info("Đã tạo video mô phỏng offline: %s (%d khung)", dst.name, total_frames)
    return dst


def create_market_square_16x9(
    src: Path,
    dst: Path,
    y_ratio: float = 0.42,
    out_size: tuple[int, int] = (1280, 720),
    overwrite: bool = False,
) -> Path | None:
    """Cắt vùng quảng trường đi bộ đông đúc nhất thành khung 16:9 ngang (1280x720) từ video dọc 9:16."""
    if not src.exists():
        logger.warning("Không tìm thấy video nguồn để cắt 16:9: %s", src)
        return None
    if dst.exists() and dst.stat().st_size > 100_000 and not overwrite:
        logger.info("Đã có sẵn video 16:9: %s (%.2f MB)", dst.name, dst.stat().st_size / 1e6)
        return dst

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        logger.warning("Không mở được video nguồn: %s", src)
        return None

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    crop_w = w
    crop_h = min(h, int(round(crop_w * out_size[1] / out_size[0])))
    y0 = max(0, min(h - crop_h, int(h * y_ratio)))
    step = 2 if fps >= 50.0 else 1
    out_fps = fps / step

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp), fourcc, float(out_fps), out_size)
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Không mở được VideoWriter cho: {dst}")

    idx = 0
    written = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                crop = frame[y0 : y0 + crop_h, 0:crop_w]
                resized = cv2.resize(crop, out_size, interpolation=cv2.INTER_AREA)
                writer.write(resized)
                written += 1
            idx += 1
    finally:
        cap.release()
        writer.release()

    if written < 10:
        tmp.unlink(missing_ok=True)
        logger.warning("Cắt video 16:9 thất bại (chỉ ghi được %d khung).", written)
        return None

    tmp.replace(dst)
    logger.info(
        "Đã tạo video 16:9: %s (%dx%d @ %.1ffps, %d khung, %.2f MB)",
        dst.name,
        out_size[0],
        out_size[1],
        out_fps,
        written,
        dst.stat().st_size / 1e6,
    )
    return dst


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Chuẩn bị video mẫu cho hệ thống Virtual Fence.")
    parser.add_argument(
        "--crowd",
        action="store_true",
        help="Tải thêm bộ video đám đông người đi bộ 16:9 HD mã nguồn mở.",
    )
    parser.add_argument(
        "--crop-16x9",
        action="store_true",
        help="Tạo lại crowd_market_square_16x9.mp4 (1280x720) từ crowd_market_square_hd.mp4.",
    )
    args = parser.parse_args(argv)

    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    got_real = False
    for url, dst in SAMPLE_URLS:
        if _download_file(url, dst):
            got_real = True
            break
    if not got_real:
        logger.warning(
            "Không tải được video người thật từ Internet. Bạn có thể tự chép video MP4 vào %s",
            SAMPLES_DIR / "people_demo.mp4",
        )

    if args.crowd:
        for url, dst in LANDSCAPE_CROWD_URLS:
            _download_file(url, dst, timeout=45)

    market_src = SAMPLES_DIR / "crowd_market_square_hd.mp4"
    market_dst = SAMPLES_DIR / "crowd_market_square_16x9.mp4"
    if args.crop_16x9 or (args.crowd and market_src.exists()) or (market_src.exists() and not market_dst.exists()):
        create_market_square_16x9(market_src, market_dst, overwrite=args.crop_16x9)

    create_synthetic_demo(SAMPLES_DIR / "synthetic_demo.mp4")


if __name__ == "__main__":
    main()
