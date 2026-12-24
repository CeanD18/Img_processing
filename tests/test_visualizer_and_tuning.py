"""Kiểm thử hồi quy cho Visualizer tỷ lệ động, cấu hình YOLOv8/ByteTrack, resize cạnh dài và DIP đa luồng."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml

from src.config import (
    ALLOWED_IMGSZ,
    DEFAULT_BYTETRACK_PATH,
    DEFAULT_CONF,
    MAX_CONF,
    MIN_CONF,
    CountingLine,
    DIPConfig,
    ModelConfig,
    RuleConfig,
    ZonePolygon,
    ZonesConfig,
)
from src.counter_fence import CounterAndFenceEngine
from src.detector_tracker import TrackedPerson, _compute_bytetrack_thresholds
from src.dip_pipeline import DIPPipeline
from src.video_engine import _cap_frame_longest_edge
from src.visualizer import (
    _render_text_sprite_cached,
    compute_render_metrics,
    render_frame,
)


def test_model_config_expanded_imgsz_and_conf_range():
    assert ALLOWED_IMGSZ == (320, 480, 640, 960)
    assert DEFAULT_CONF == 0.25
    assert MIN_CONF == 0.10
    assert MAX_CONF == 0.90

    for sz in ALLOWED_IMGSZ:
        cfg = ModelConfig(imgsz=sz, conf=0.10)
        cfg.sanitize()
        assert cfg.imgsz == sz
        assert cfg.conf == 0.10

    bad = ModelConfig(model_name="invalid.pt", imgsz=777, conf=0.01)
    bad.sanitize()
    assert bad.model_name == "yolov8n.pt"
    assert bad.imgsz in ALLOWED_IMGSZ
    assert bad.conf == MIN_CONF

    high = ModelConfig(conf=1.5)
    high.sanitize()
    assert high.conf == MAX_CONF


def test_bytetrack_thresholds_and_yaml_recall_settings():
    for conf in (0.10, 0.25, 0.40, 0.85):
        det_conf, high, low = _compute_bytetrack_thresholds(conf)
        assert high == round(conf, 3)
        assert 0.05 <= det_conf <= 0.10
        assert det_conf <= round(high * 0.5, 3) + 1e-6
        assert low < det_conf

    with DEFAULT_BYTETRACK_PATH.open("r", encoding="utf-8") as f:
        bt = yaml.safe_load(f)
    assert bt["tracker_type"] == "bytetrack"
    assert bt["fuse_score"] is False
    assert float(bt["track_low_thresh"]) <= 0.10
    assert float(bt["track_high_thresh"]) <= 0.30


def test_cap_frame_longest_edge_landscape_and_portrait():
    # Landscape 1920x1080 -> 960x540
    land = np.zeros((1080, 1920, 3), dtype=np.uint8)
    out_land = _cap_frame_longest_edge(land, 960)
    assert out_land.shape == (540, 960, 3)

    # Portrait 4K 2160x3840 -> 540x960 (cắt cạnh dài nhất là chiều cao!)
    port = np.zeros((3840, 2160, 3), dtype=np.uint8)
    out_port = _cap_frame_longest_edge(port, 960)
    assert out_port.shape == (960, 540, 3)

    # Nhỏ hơn ngưỡng -> giữ nguyên tham chiếu không resize thừa
    small = np.zeros((432, 768, 3), dtype=np.uint8)
    out_small = _cap_frame_longest_edge(small, 960)
    assert out_small is small


def test_counter_deadband_crossing_and_reset_tracks():
    engine = CounterAndFenceEngine()
    zones = ZonesConfig(
        line=CountingLine(enabled=True, p1=[0.0, 0.5], p2=[1.0, 0.5], invert_direction=False),
        zones=[],
    )
    rules = RuleConfig(line_debounce_sec=1.0, line_deadband_px=6.0)
    shape = (400, 400, 3)

    def _p(y: float) -> TrackedPerson:
        return TrackedPerson(1, (180, int(y - 60), 220, int(y)), 0.8, (200.0, y))

    # Bước từ trên (180) -> đứng trong vùng deadband (201) -> sang dưới (220) => vẫn phải đếm IN=1
    engine.update([_p(180.0)], zones, shape, rules, now_ts=1.0)
    r_mid = engine.update([_p(201.0)], zones, shape, rules, now_ts=1.1)
    assert r_mid.total_in == 0
    r_cross = engine.update([_p(220.0)], zones, shape, rules, now_ts=1.2)
    assert r_cross.total_in == 1 and r_cross.total_out == 0

    # reset_tracks() xóa quỹ đạo/cache nhưng GIỮ nguyên bộ đếm IN/OUT
    engine.reset_tracks()
    assert engine.total_in == 1 and engine.total_out == 0
    r_after = engine.update([_p(180.0)], zones, shape, rules, now_ts=1.3)
    assert r_after.total_in == 1 and r_after.total_out == 0
    assert len(r_after.trajectories[1]) == 1


def test_visualizer_dynamic_metrics_scaling_and_render():
    m_sd = compute_render_metrics(768, 432)
    m_hd = compute_render_metrics(1280, 720)
    m_fhd = compute_render_metrics(1920, 1080)
    m_port = compute_render_metrics(540, 960)
    m_tall = compute_render_metrics(960, 1707)

    assert not m_sd.is_narrow and not m_hd.is_narrow and not m_fhd.is_narrow
    assert m_port.is_narrow and m_tall.is_narrow
    assert m_sd.hud_font < m_hd.hud_font < m_fhd.hud_font
    assert m_sd.bar_h < m_hd.bar_h < m_fhd.bar_h
    assert m_port.hud_font >= 20 and m_tall.hud_font > m_port.hud_font

    zones = ZonesConfig(
        line=CountingLine(enabled=True, p1=[0.1, 0.55], p2=[0.9, 0.55]),
        zones=[
            ZonePolygon(
                id="z1",
                name="Vùng cấm 1",
                points=[[0.55, 0.25], [0.95, 0.25], [0.95, 0.85], [0.55, 0.85]],
            )
        ],
    )
    dip_cfg = DIPConfig(gamma_enabled=True, gamma=0.8, clahe_enabled=True, motion_gate_enabled=True)
    pipe = DIPPipeline()

    for w, h in ((960, 540), (540, 960)):
        frame = np.full((h, w, 3), (40, 50, 60), dtype=np.uint8)
        dip_res = pipe.process(frame, dip_cfg)
        counter = CounterAndFenceEngine()
        # 18 người (>12 -> chế độ dense crowd) có người xâm nhập vùng cấm
        tracks = [
            TrackedPerson(
                track_id=i + 1,
                bbox=(int((0.05 + (i % 6) * 0.15) * w), int((0.25 + (i // 6) * 0.2) * h),
                      int((0.12 + (i % 6) * 0.15) * w), int((0.40 + (i // 6) * 0.2) * h)),
                confidence=0.72,
                foot_point=(float((0.085 + (i % 6) * 0.15) * w), float((0.40 + (i // 6) * 0.2) * h)),
            )
            for i in range(18)
        ]
        analysis = counter.update(tracks, zones, frame.shape, RuleConfig(), now_ts=5.0)
        assert analysis.active_intrusion_count > 0

        for mode in ("result", "preprocessed", "original", "motion_mask"):
            out = render_frame(frame, dip_res, analysis, zones, dip_cfg, fps=14.6, device_label="CPU", view_mode=mode)
            assert out.shape == frame.shape
            assert out.dtype == np.uint8

    # Kiểm tra cache sprite có giới hạn an toàn (không phình vô hạn khi FPS đổi liên tục)
    c_info = _render_text_sprite_cached.cache_info()
    assert c_info.maxsize is not None and c_info.currsize <= c_info.maxsize


def test_dip_pipeline_multithread_clahe_safety():
    cfg = DIPConfig(color_space="ycrcb", gamma_enabled=True, gamma=0.7, clahe_enabled=True, motion_gate_enabled=True)
    frame = np.full((120, 160, 3), (60, 90, 120), dtype=np.uint8)

    def _worker(seed: int) -> float:
        pipe = DIPPipeline()
        rng = np.random.default_rng(seed)
        last_mean = 0.0
        for _ in range(10):
            img = np.clip(frame.astype(np.int16) + rng.integers(-8, 9, frame.shape), 0, 255).astype(np.uint8)
            res = pipe.process(img, cfg)
            assert res.processed_frame.shape == frame.shape
            last_mean = float(res.processed_frame.mean())
        return last_mean

    with ThreadPoolExecutor(max_workers=4) as ex:
        means = list(ex.map(_worker, range(4)))
    assert all(m > frame.mean() for m in means)
