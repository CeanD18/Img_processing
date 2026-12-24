"""Nghiệp vụ đếm người ra/vào & cảnh báo xâm nhập đa vùng cấm (Virtual Fence).

Cơ chế chống nhiễu thực tế:
1. Đếm người qua vạch bằng **điểm neo chân người (`bottom-center`)** + kiểm tra
   giao đoạn thẳng định hướng + **vùng chết (`deadband_px`)** + **debounce theo `track_id`**.
2. Kiểm tra nhiều vùng cấm đa giác đã rút gọn bằng **Douglas-Peucker**, dùng
   **Ray Casting (`cv2.pointPolygonTest`)** và cache hình học theo độ phân giải.
3. Chống spam cảnh báo bằng **cooldown theo cặp `(track_id, zone_id)`**, trong khi
   trạng thái cảnh báo đỏ trên màn hình vẫn duy trì liên tục suốt thời gian vi phạm.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .config import RuleConfig, ZonesConfig
from .detector_tracker import TrackedPerson
from .geometry import (
    Point2D,
    check_line_crossing,
    normalized_to_pixel,
    point_in_polygon,
    signed_distance_to_line,
    simplify_polygon_douglas_peucker,
)


@dataclass
class CrossingEvent:
    """Sự kiện một người vừa đi qua vạch đếm."""

    track_id: int
    direction: str  # 'IN' hoặc 'OUT'
    timestamp: float
    confidence: float


@dataclass
class IntrusionEvent:
    """Sự kiện xâm nhập mới đã qua lọc cooldown (dùng để ghi DB, lưu ảnh, gửi Telegram)."""

    track_id: int
    zone_id: str
    zone_name: str
    bbox: tuple[int, int, int, int]
    foot_point: Point2D
    confidence: float
    timestamp: float


@dataclass
class PreparedZone:
    """Vùng cấm đã quy đổi sang pixel và rút gọn bằng Douglas-Peucker."""

    zone_id: str
    name: str
    color_bgr: tuple[int, int, int]
    points_px: np.ndarray
    raw_vertices: int
    simplified_vertices: int
    is_alert: bool = False


@dataclass
class FrameAnalysisResult:
    """Tổng hợp kết quả nghiệp vụ của một khung hình."""

    tracks: list[TrackedPerson] = field(default_factory=list)
    total_in: int = 0
    total_out: int = 0
    new_crossings: list[CrossingEvent] = field(default_factory=list)
    new_intrusions: list[IntrusionEvent] = field(default_factory=list)
    intruding_track_ids: dict[int, list[str]] = field(default_factory=dict)  # track_id -> [zone_name]
    trajectories: dict[int, list[Point2D]] = field(default_factory=dict)
    prepared_zones: list[PreparedZone] = field(default_factory=list)
    line_px: Optional[tuple[Point2D, Point2D]] = None

    @property
    def active_intrusion_count(self) -> int:
        return len(self.intruding_track_ids)


class CounterAndFenceEngine:
    """Bộ máy trạng thái theo dõi quỹ đạo, đếm vào/ra và kiểm tra xâm nhập vùng cấm."""

    def __init__(self, trajectory_len: int = 30, stale_ttl_sec: float = 60.0) -> None:
        self.trajectory_len = trajectory_len
        self.stale_ttl_sec = stale_ttl_sec

        self.total_in = 0
        self.total_out = 0

        # Bộ nhớ theo track_id
        self._trajectories: dict[int, deque[Point2D]] = {}
        self._last_seen: dict[int, float] = {}
        self._last_valid_side: dict[int, int] = {}  # -1 hoặc +1 (bên vạch đếm hợp lệ gần nhất)
        self._last_valid_point: dict[int, Point2D] = {}  # Điểm neo ngoài deadband tương ứng
        self._last_cross_time: dict[int, float] = {}
        self._last_alert_time: dict[tuple[int, str], float] = {}
        self._last_cleanup_ts: float = 0.0
        self._last_line_sig: Optional[tuple[object, ...]] = None

        # Cache đa giác đã rút gọn Douglas-Peucker theo cấu hình + độ phân giải
        self._zones_cache_key: Optional[tuple[object, ...]] = None
        self._zones_cache_items: list[tuple[str, str, tuple[int, int, int], np.ndarray, int, int]] = []

    def reset_tracks(self) -> None:
        """Xóa quỹ đạo & trạng thái theo `track_id` (khi lặp video/đổi mô hình), giữ bộ đếm IN/OUT."""
        self._trajectories.clear()
        self._last_seen.clear()
        self._last_valid_side.clear()
        self._last_valid_point.clear()
        self._last_cross_time.clear()
        self._last_alert_time.clear()
        self._last_cleanup_ts = 0.0

    def reset_counts(self) -> None:
        """Đặt lại bộ đếm vào/ra và toàn bộ cache chống nhiễu."""
        self.total_in = 0
        self.total_out = 0
        self.reset_tracks()

    def _cleanup_stale(self, now_ts: float) -> None:
        if now_ts < self._last_cleanup_ts:
            self._last_cleanup_ts = now_ts
            return
        if now_ts - self._last_cleanup_ts < 10.0:
            return
        self._last_cleanup_ts = now_ts
        expired = [tid for tid, ts in self._last_seen.items() if now_ts - ts > self.stale_ttl_sec]
        for tid in expired:
            self._trajectories.pop(tid, None)
            self._last_seen.pop(tid, None)
            self._last_valid_side.pop(tid, None)
            self._last_valid_point.pop(tid, None)
            self._last_cross_time.pop(tid, None)
        expired_alerts = [
            key for key, ts in self._last_alert_time.items() if now_ts - ts > self.stale_ttl_sec * 2
        ]
        for key in expired_alerts:
            self._last_alert_time.pop(key, None)

    def _prepare_zones(
        self,
        zones_cfg: ZonesConfig,
        width: int,
        height: int,
        epsilon_ratio: float,
    ) -> list[PreparedZone]:
        eps_key = round(float(epsilon_ratio), 6)
        sig = (
            width,
            height,
            eps_key,
            tuple(
                (
                    z.id,
                    z.name,
                    bool(z.enabled),
                    tuple(z.color[:3]) if len(z.color) >= 3 else (0, 0, 255),
                    tuple((float(p[0]), float(p[1])) for p in z.points),
                )
                for z in zones_cfg.zones
            ),
        )
        if sig != self._zones_cache_key:
            items: list[tuple[str, str, tuple[int, int, int], np.ndarray, int, int]] = []
            for zone in zones_cfg.zones:
                if not zone.enabled or len(zone.points) < 3:
                    continue
                pts_px = normalized_to_pixel(zone.points, width, height)
                simp_px, raw_n, simp_n = simplify_polygon_douglas_peucker(pts_px, epsilon_ratio)
                c = zone.color
                color_bgr = (int(c[0]), int(c[1]), int(c[2])) if len(c) >= 3 else (0, 0, 255)
                items.append((zone.id, zone.name, color_bgr, simp_px, raw_n, simp_n))
            self._zones_cache_key = sig
            self._zones_cache_items = items

        return [
            PreparedZone(
                zone_id=zid,
                name=zname,
                color_bgr=color_bgr,
                points_px=simp_px,
                raw_vertices=raw_n,
                simplified_vertices=simp_n,
                is_alert=False,
            )
            for zid, zname, color_bgr, simp_px, raw_n, simp_n in self._zones_cache_items
        ]

    def update(
        self,
        tracks: list[TrackedPerson],
        zones_cfg: ZonesConfig,
        frame_shape: tuple[int, ...],
        rule_cfg: RuleConfig,
        epsilon_ratio: float = 0.008,
        now_ts: Optional[float] = None,
    ) -> FrameAnalysisResult:
        """Cập nhật trạng thái đếm và kiểm tra xâm nhập cho 1 khung hình."""
        ts = time.time() if now_ts is None else float(now_ts)
        height, width = int(frame_shape[0]), int(frame_shape[1])
        if width <= 0 or height <= 0:
            return FrameAnalysisResult(tracks=tracks, total_in=self.total_in, total_out=self.total_out)

        self._cleanup_stale(ts)

        line_px: Optional[tuple[Point2D, Point2D]] = None
        if zones_cfg.line.enabled:
            lpts = normalized_to_pixel([zones_cfg.line.p1, zones_cfg.line.p2], width, height)
            line_px = ((float(lpts[0][0]), float(lpts[0][1])), (float(lpts[1][0]), float(lpts[1][1])))
            line_sig: Optional[tuple[object, ...]] = (
                line_px[0],
                line_px[1],
                bool(zones_cfg.line.invert_direction),
            )
        else:
            line_sig = None

        # Nếu người dùng vừa vẽ lại hoặc đổi chiều vạch đếm, xóa cache phía cũ để tránh đếm giả
        if line_sig != self._last_line_sig:
            self._last_line_sig = line_sig
            self._last_valid_side.clear()
            self._last_valid_point.clear()

        prepared_zones = self._prepare_zones(zones_cfg, width, height, epsilon_ratio)
        result = FrameAnalysisResult(
            tracks=tracks,
            prepared_zones=prepared_zones,
            line_px=line_px,
        )

        for person in tracks:
            tid = person.track_id
            foot = person.foot_point
            self._last_seen[tid] = ts

            history = self._trajectories.get(tid)
            prev_foot = history[-1] if history else None
            if history is None:
                history = deque(maxlen=self.trajectory_len)
                self._trajectories[tid] = history
            history.append(foot)
            result.trajectories[tid] = list(history)

            # 1) Kiểm tra cắt vạch đếm người ra/vào (có deadband + debounce theo track_id)
            if line_px is not None:
                line_a, line_b = line_px
                curr_dist = signed_distance_to_line(foot, line_a, line_b)
                if prev_foot is not None:
                    direction = check_line_crossing(
                        prev_foot,
                        foot,
                        line_a,
                        line_b,
                        invert_direction=zones_cfg.line.invert_direction,
                        deadband_px=rule_cfg.line_deadband_px,
                    )
                    # Hỗ trợ trường hợp điểm chân đi qua vùng chết (deadband) trong 1 hoặc vài khung
                    if direction is None and abs(curr_dist) > rule_cfg.line_deadband_px:
                        curr_side = 1 if curr_dist > 0 else -1
                        old_side = self._last_valid_side.get(tid)
                        anchor_prev = self._last_valid_point.get(tid)
                        if old_side is not None and old_side != curr_side and anchor_prev is not None:
                            direction = check_line_crossing(
                                anchor_prev,
                                foot,
                                line_a,
                                line_b,
                                invert_direction=zones_cfg.line.invert_direction,
                                deadband_px=rule_cfg.line_deadband_px,
                            )

                    if direction is not None:
                        last_cross = self._last_cross_time.get(tid, -1e9)
                        if (ts - last_cross) >= rule_cfg.line_debounce_sec:
                            self._last_cross_time[tid] = ts
                            if direction == "IN":
                                self.total_in += 1
                            else:
                                self.total_out += 1
                            result.new_crossings.append(
                                CrossingEvent(
                                    track_id=tid,
                                    direction=direction,
                                    timestamp=ts,
                                    confidence=person.confidence,
                                )
                            )

                if abs(curr_dist) > rule_cfg.line_deadband_px:
                    self._last_valid_side[tid] = 1 if curr_dist > 0 else -1
                    self._last_valid_point[tid] = foot

            # 2) Kiểm tra xâm nhập đa vùng cấm (Ray Casting / pointPolygonTest)
            for pzone in prepared_zones:
                if point_in_polygon(foot, pzone.points_px):
                    pzone.is_alert = True
                    result.intruding_track_ids.setdefault(tid, []).append(pzone.name)
                    key = (tid, pzone.zone_id)
                    last_alert = self._last_alert_time.get(key, -1e9)
                    if (ts - last_alert) >= rule_cfg.alert_cooldown_sec:
                        self._last_alert_time[key] = ts
                        result.new_intrusions.append(
                            IntrusionEvent(
                                track_id=tid,
                                zone_id=pzone.zone_id,
                                zone_name=pzone.name,
                                bbox=person.bbox,
                                foot_point=foot,
                                confidence=person.confidence,
                                timestamp=ts,
                            )
                        )

        result.total_in = self.total_in
        result.total_out = self.total_out
        return result
