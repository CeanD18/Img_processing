"""Module hình học 2D: Chuẩn hóa tọa độ, Douglas-Peucker, Ray Casting & giao cắt vạch đếm.

Ánh xạ giáo trình:
- `01_Giao trinh xu ly anh.pdf`:
  - Ch. 1, Mục 1.2.2.1 & 1.2.2.2: Biểu diễn ảnh Raster & đối tượng Vector.
  - Ch. 3, Định nghĩa 3.5: Điểm trong chu tuyến (Ray Casting — nửa đường thẳng
    từ P cắt chu tuyến C tại số lẻ lần => in(P, C)).
  - Ch. 5, Mục 5.1: Thuật toán rút gọn đường cong / đa giác Douglas-Peucker.
- `03_Digital Image Processing 4th Ed (Gonzalez & Woods)`:
  - Ch. 11, Mục 11.2: Boundary Preprocessing — Polygonal Approximation.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence

import cv2
import numpy as np


Point2D = tuple[float, float]


def normalized_to_pixel(
    points_norm: Sequence[Sequence[float]],
    width: int,
    height: int,
) -> np.ndarray:
    """Chuyển danh sách điểm chuẩn hóa [0.0..1.0] sang tọa độ pixel int32 (N, 2)."""
    pts: list[list[int]] = []
    for x, y in points_norm:
        px = int(round(max(0.0, min(1.0, float(x))) * max(1, width - 1)))
        py = int(round(max(0.0, min(1.0, float(y))) * max(1, height - 1)))
        pts.append([px, py])
    return np.array(pts, dtype=np.int32)


def pixel_to_normalized(
    points_px: Iterable[Sequence[float]],
    width: int,
    height: int,
) -> list[list[float]]:
    """Chuyển tọa độ pixel sang tọa độ chuẩn hóa [0.0..1.0] để độc lập độ phân giải."""
    w = float(max(1, width - 1))
    h = float(max(1, height - 1))
    return [
        [round(max(0.0, min(1.0, float(p[0]) / w)), 5), round(max(0.0, min(1.0, float(p[1]) / h)), 5)]
        for p in points_px
    ]


def simplify_polygon_douglas_peucker(
    points_px: np.ndarray,
    epsilon_ratio: float = 0.008,
) -> tuple[np.ndarray, int, int]:
    """Rút gọn số đỉnh đa giác bằng thuật toán Douglas-Peucker (`cv2.approxPolyDP`).

    Tham số `epsilon = epsilon_ratio * chu_vi`:
    - `epsilon_ratio = 0`: chỉ loại bỏ các điểm trung gian thẳng hàng.
    - `epsilon_ratio` càng lớn: đa giác càng gọn nhưng sai lệch so với biên gốc càng tăng.
    Trả về: `(poly_rut_gon, so_dinh_goc, so_dinh_sau_rut_gon)`.
    """
    pts = np.asarray(points_px, dtype=np.int32).reshape(-1, 2)
    raw_count = len(pts)
    if raw_count < 3 or epsilon_ratio <= 0.0:
        return pts, raw_count, raw_count

    contour = pts.reshape(-1, 1, 2).astype(np.float32)
    perimeter = cv2.arcLength(contour, True)
    epsilon = float(epsilon_ratio) * float(perimeter)
    approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2).astype(np.int32)

    # Bảo toàn tối thiểu 3 đỉnh để luôn tạo thành vùng kín hợp lệ
    if len(approx) < 3:
        return pts, raw_count, raw_count

    return approx, raw_count, len(approx)


def get_bottom_center(bbox_xyxy: Sequence[float]) -> Point2D:
    """Điểm neo chân người (bottom-center) của bounding box (x1, y1, x2, y2).

    Dùng điểm tiếp xúc sàn thay vì tâm box để loại bỏ sai lệch góc nhìn phối cảnh
    (ví dụ: phần đầu/vai vươn vào ảnh vùng cấm nhưng hai chân vẫn đứng ngoài).
    """
    x1, _y1, x2, y2 = bbox_xyxy
    return ((float(x1) + float(x2)) / 2.0, float(y2))


def point_in_polygon(point: Point2D, polygon_px: np.ndarray) -> bool:
    """Kiểm tra điểm có nằm trong hoặc trên biên đa giác kín (Định nghĩa 3.5)."""
    poly = np.asarray(polygon_px, dtype=np.float32).reshape(-1, 2)
    if len(poly) < 3:
        return False
    res = cv2.pointPolygonTest(poly, (float(point[0]), float(point[1])), False)
    return res >= 0.0


def signed_distance_to_line(point: Point2D, line_a: Point2D, line_b: Point2D) -> float:
    """Khoảng cách có dấu từ điểm P tới đường thẳng định hướng AB (dùng tích có hướng 2D).

    d = ((B - A) x (P - A)) / ||B - A||
    Dấu của d cho biết điểm P đang nằm bên nào của vạch đếm AB.
    """
    ax, ay = line_a
    bx, by = line_b
    px, py = point
    dx = bx - ax
    dy = by - ay
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return 0.0
    cross = dx * (py - ay) - dy * (px - ax)
    return cross / length


def _orientation(a: Point2D, b: Point2D, c: Point2D) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: Point2D, b: Point2D, p: Point2D, eps: float = 1e-9) -> bool:
    return (
        min(a[0], b[0]) - eps <= p[0] <= max(a[0], b[0]) + eps
        and min(a[1], b[1]) - eps <= p[1] <= max(a[1], b[1]) + eps
    )


def segments_intersect(p1: Point2D, p2: Point2D, q1: Point2D, q2: Point2D) -> bool:
    """Kiểm tra hai đoạn thẳng p1-p2 và q1-q2 có giao nhau hay không (xét cả collinear)."""
    eps = 1e-9
    o1 = _orientation(p1, p2, q1)
    o2 = _orientation(p1, p2, q2)
    o3 = _orientation(q1, q2, p1)
    o4 = _orientation(q1, q2, p2)

    if ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
        (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)
    ):
        return True

    if abs(o1) <= eps and _on_segment(p1, p2, q1, eps):
        return True
    if abs(o2) <= eps and _on_segment(p1, p2, q2, eps):
        return True
    if abs(o3) <= eps and _on_segment(q1, q2, p1, eps):
        return True
    if abs(o4) <= eps and _on_segment(q1, q2, p2, eps):
        return True
    return False


def check_line_crossing(
    prev_pt: Point2D,
    curr_pt: Point2D,
    line_a: Point2D,
    line_b: Point2D,
    invert_direction: bool = False,
    deadband_px: float = 2.0,
) -> Optional[str]:
    """Xác định hướng cắt vạch đếm của một người giữa 2 vị trí chân liên tiếp.

    Trả về:
    - `"IN"` nếu đi từ phía âm sang phía dương (đảo lại khi `invert_direction=True`).
    - `"OUT"` nếu đi từ phía dương sang phía âm (đảo lại khi `invert_direction=True`).
    - `None` nếu không cắt đoạn thẳng vạch đếm hoặc còn nằm trong vùng chết `deadband_px`.
    """
    d_prev = signed_distance_to_line(prev_pt, line_a, line_b)
    d_curr = signed_distance_to_line(curr_pt, line_a, line_b)

    # Bỏ qua nếu một trong hai điểm còn quá sát vạch (chống rung dao động)
    if abs(d_prev) <= deadband_px or abs(d_curr) <= deadband_px:
        return None

    # Chỉ chấp nhận khi hai điểm nằm ở hai phía ngược dấu VÀ đoạn nối thực sự cắt đoạn thẳng AB
    if d_prev * d_curr >= 0:
        return None
    if not segments_intersect(prev_pt, curr_pt, line_a, line_b):
        return None

    direction = "IN" if (d_prev < 0 and d_curr > 0) else "OUT"
    if invert_direction:
        direction = "OUT" if direction == "IN" else "IN"
    return direction
