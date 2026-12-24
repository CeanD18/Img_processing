"""Kiểm thử đơn vị cho DIPPipeline (không gian màu, Gamma LUT, CLAHE, lọc khử nhiễu, Motion Gate)."""

import cv2
import numpy as np

from src.config import DIPConfig
from src.dip_pipeline import DIPPipeline, apply_clahe, apply_gamma_lut


def test_gamma_lut_direction():
    dark = np.full((64, 64), 60, dtype=np.uint8)
    brightened = apply_gamma_lut(dark, 0.5)
    darkened = apply_gamma_lut(dark, 2.0)
    assert brightened.mean() > dark.mean()
    assert darkened.mean() < dark.mean()


def test_clahe_increases_local_contrast():
    # Ảnh tương phản thấp có dải mức xám hẹp [90..135] với chi tiết lặp lại trong từng ô CLAHE
    low_contrast = np.tile(np.linspace(90, 135, 128, dtype=np.uint8), (128, 1))
    out = apply_clahe(low_contrast, clip_limit=3.0, tile_grid_size=8)
    assert out.shape == low_contrast.shape
    assert out.std() > low_contrast.std()


def test_color_space_preserves_chroma_ycrcb_and_hsv():
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:, :] = (40, 110, 180)  # BGR cố định
    pipe = DIPPipeline()

    cfg_y = DIPConfig(color_space="ycrcb", gamma_enabled=True, gamma=0.6)
    out_y = pipe.enhance_color_space(img, cfg_y)
    in_ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    out_ycrcb = cv2.cvtColor(out_y, cv2.COLOR_BGR2YCrCb)
    assert out_ycrcb[:, :, 0].mean() > in_ycrcb[:, :, 0].mean()
    assert np.max(np.abs(out_ycrcb[:, :, 1].astype(int) - in_ycrcb[:, :, 1].astype(int))) <= 3

    cfg_hsv = DIPConfig(color_space="hsv", gamma_enabled=True, gamma=0.6)
    out_h = pipe.enhance_color_space(img, cfg_hsv)
    assert out_h.shape == img.shape
    assert out_h.mean() > img.mean()


def test_denoise_methods_reduce_noise():
    rng = np.random.default_rng(42)
    clean = np.full((120, 120, 3), 120, dtype=np.uint8)
    cv2.rectangle(clean, (30, 30), (90, 90), (200, 160, 100), -1)

    noisy = clean.astype(np.int16) + rng.normal(0, 18, clean.shape).astype(np.int16)
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)
    base_err = np.mean(np.abs(noisy.astype(float) - clean.astype(float)))

    pipe = DIPPipeline()
    for method in ("gaussian", "median", "bilateral"):
        cfg = DIPConfig(denoise_method=method, denoise_kernel=5)
        out = pipe.denoise(noisy, cfg)
        err = np.mean(np.abs(out.astype(float) - clean.astype(float)))
        assert out.shape == clean.shape
        assert err < base_err, f"{method} phải giảm sai số nhiễu"


def test_motion_gate_static_vs_moving():
    pipe = DIPPipeline()
    cfg = DIPConfig(motion_gate_enabled=True, motion_threshold=0.01, motion_min_diff=15)

    frame1 = np.full((120, 160, 3), 40, dtype=np.uint8)
    # Khung đầu khởi tạo tham chiếu -> cho phép chạy
    r1 = pipe.process(frame1, cfg)
    assert r1.has_motion is True

    # Khung tĩnh (chỉ có nhiễu cực nhỏ < min_diff) -> STANDBY
    frame_static = np.clip(frame1.astype(np.int16) + 2, 0, 255).astype(np.uint8)
    r2 = pipe.process(frame_static, cfg)
    assert r2.has_motion is False
    assert r2.motion_ratio == 0.0
    assert r2.otsu_threshold == 0.0

    # Khung có người di chuyển rõ rệt -> MOTION
    frame_move = frame1.copy()
    cv2.rectangle(frame_move, (50, 25), (105, 105), (220, 220, 220), -1)
    r3 = pipe.process(frame_move, cfg)
    assert r3.has_motion is True
    assert r3.motion_ratio > 0.05
    assert r3.otsu_threshold > 0.0
