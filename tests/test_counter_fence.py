"""Kiểm thử nghiệp vụ đếm người (debounce) & cảnh báo đa vùng cấm (cooldown)."""

from src.config import CountingLine, RuleConfig, ZonePolygon, ZonesConfig
from src.counter_fence import CounterAndFenceEngine
from src.detector_tracker import TrackedPerson


def _make_person(tid: int, foot_x: float, foot_y: float) -> TrackedPerson:
    return TrackedPerson(
        track_id=tid,
        bbox=(int(foot_x - 20), int(foot_y - 80), int(foot_x + 20), int(foot_y)),
        confidence=0.9,
        foot_point=(foot_x, foot_y),
    )


def test_line_crossing_with_debounce():
    engine = CounterAndFenceEngine()
    zones = ZonesConfig(
        line=CountingLine(enabled=True, p1=[0.0, 0.5], p2=[1.0, 0.5], invert_direction=False),
        zones=[],
    )
    rules = RuleConfig(line_debounce_sec=2.0, line_deadband_px=2.0, alert_cooldown_sec=10.0)
    shape = (400, 400, 3)

    # Frame 1: trên vạch (y=180)
    engine.update([_make_person(1, 200, 180)], zones, shape, rules, now_ts=1.0)
    # Frame 2: cắt xuống dưới vạch (y=220) -> IN = 1
    r2 = engine.update([_make_person(1, 200, 220)], zones, shape, rules, now_ts=1.2)
    assert r2.total_in == 1 and r2.total_out == 0

    # Frame 3: dao động quay ngược qua vạch ngay trong thời gian debounce -> KHÔNG đếm trùng
    r3 = engine.update([_make_person(1, 200, 180)], zones, shape, rules, now_ts=1.5)
    assert r3.total_in == 1 and r3.total_out == 0

    # Frame 4: giữ ở dưới vạch rồi đi ngược lên trên sau khi hết debounce (t=4.0) -> đếm OUT = 1
    engine.update([_make_person(1, 200, 220)], zones, shape, rules, now_ts=1.8)
    r4 = engine.update([_make_person(1, 200, 180)], zones, shape, rules, now_ts=4.0)
    assert r4.total_in == 1 and r4.total_out == 1


def test_multi_polygon_and_cooldown_anti_spam():
    engine = CounterAndFenceEngine()
    zones = ZonesConfig(
        line=CountingLine(enabled=False),
        zones=[
            ZonePolygon(id="z1", name="Khu A", points=[[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]]),
            ZonePolygon(id="z2", name="Khu B", points=[[0.5, 0.5], [1.0, 0.5], [1.0, 1.0], [0.5, 1.0]]),
        ],
    )
    rules = RuleConfig(alert_cooldown_sec=10.0)
    shape = (200, 200, 3)

    # Người #7 bước vào Khu A tại t=1.0 -> phát cảnh báo
    r1 = engine.update([_make_person(7, 40, 40)], zones, shape, rules, now_ts=1.0)
    assert len(r1.new_intrusions) == 1
    assert r1.new_intrusions[0].zone_name == "Khu A"
    assert r1.active_intrusion_count == 1

    # Vẫn đứng trong Khu A tại t=5.0 (< cooldown 10s) -> không sinh sự kiện mới, nhưng vẫn đỏ cảnh báo
    r2 = engine.update([_make_person(7, 45, 45)], zones, shape, rules, now_ts=5.0)
    assert len(r2.new_intrusions) == 0
    assert r2.active_intrusion_count == 1

    # Sang Khu B tại t=6.0 -> cặp (7, z2) chưa cooldown -> phát cảnh báo mới ngay
    r3 = engine.update([_make_person(7, 150, 150)], zones, shape, rules, now_ts=6.0)
    assert len(r3.new_intrusions) == 1
    assert r3.new_intrusions[0].zone_name == "Khu B"

    # Quay lại Khu A sau khi hết cooldown (t=12.0) -> phát cảnh báo lại
    r4 = engine.update([_make_person(7, 40, 40)], zones, shape, rules, now_ts=12.0)
    assert len(r4.new_intrusions) == 1
    assert r4.new_intrusions[0].zone_name == "Khu A"
