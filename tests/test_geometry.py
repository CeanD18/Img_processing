"""Kiểm thử đơn vị cho module hình học (Douglas-Peucker, Ray Casting, cắt vạch đếm)."""

import numpy as np

from src.geometry import (
    check_line_crossing,
    get_bottom_center,
    normalized_to_pixel,
    pixel_to_normalized,
    point_in_polygon,
    segments_intersect,
    simplify_polygon_douglas_peucker,
)


def test_normalize_roundtrip():
    norm = [[0.0, 0.0], [0.5, 0.25], [1.0, 1.0]]
    px = normalized_to_pixel(norm, 640, 480)
    assert px.shape == (3, 2)
    back = pixel_to_normalized(px, 640, 480)
    assert abs(back[1][0] - 0.5) < 0.005
    assert abs(back[1][1] - 0.25) < 0.005


def test_douglas_peucker_removes_collinear_points():
    # Hình vuông có thêm nhiều điểm trung gian thẳng hàng
    raw = np.array(
        [[0, 0], [25, 0], [50, 0], [100, 0], [100, 40], [100, 100], [50, 100], [0, 100], [0, 50]],
        dtype=np.int32,
    )
    simp, raw_n, simp_n = simplify_polygon_douglas_peucker(raw, epsilon_ratio=0.01)
    assert raw_n == 9
    assert simp_n == 4
    assert len(simp) == 4


def test_bottom_center_anchor():
    assert get_bottom_center((100, 50, 200, 250)) == (150.0, 250.0)


def test_point_in_concave_polygon():
    # Đa giác chữ U lõm ở giữa trên
    poly = np.array([[0, 0], [30, 0], [30, 60], [70, 60], [70, 0], [100, 0], [100, 100], [0, 100]], dtype=np.int32)
    assert point_in_polygon((15, 30), poly) is True
    assert point_in_polygon((50, 80), poly) is True
    assert point_in_polygon((50, 30), poly) is False  # Nằm trong vùng lõm
    assert point_in_polygon((0, 50), poly) is True  # Trên biên
    assert point_in_polygon((150, 50), poly) is False


def test_segments_intersect_and_line_crossing():
    line_a = (100.0, 200.0)
    line_b = (500.0, 200.0)
    assert segments_intersect((200, 150), (200, 250), line_a, line_b) is True
    assert segments_intersect((50, 150), (50, 250), line_a, line_b) is False

    # Đi từ y=150 (âm) -> y=250 (dương) => IN
    assert check_line_crossing((250, 150), (250, 250), line_a, line_b) == "IN"
    # Đi ngược lại => OUT
    assert check_line_crossing((250, 250), (250, 150), line_a, line_b) == "OUT"
    # Đảo chiều quy ước
    assert check_line_crossing((250, 150), (250, 250), line_a, line_b, invert_direction=True) == "OUT"
    # Đi song song => None
    assert check_line_crossing((150, 180), (400, 180), line_a, line_b) is None
    # Rung sát vạch nằm trong deadband => None
    assert check_line_crossing((250, 198), (250, 202), line_a, line_b, deadband_px=4.0) is None
