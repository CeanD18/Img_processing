"""Module hiển thị trực quan: Hòa trộn Alpha-blending, HUD & chế độ xem chẩn đoán XLA.

Ánh xạ giáo trình:
- `02_Sandipan Dey`: Chương 1, mục α-blending (tr. 32, 45).
- `03_Gonzalez & Woods`: Chương 8, Eq. (8-68): f_w = (1 - α)f + αw.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import DIPConfig, ZonesConfig
from .counter_fence import FrameAnalysisResult
from .dip_pipeline import DIPResult

_FONT_CANDIDATES = (
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\arial.ttf",
)

# Khóa đồng bộ khi nạp/vẽ font Pillow để an toàn đa luồng
_FONT_LOCK = threading.Lock()


@dataclass(frozen=True)
class _TextSprite:
    """Sprite văn bản đã biên dịch sẵn cho blitting siêu nhanh (cv2.copyTo + biên AA thưa)."""

    bgr: np.ndarray  # (H, W, 3) uint8 liền kề
    copy_mask: np.ndarray  # (H, W) uint8 (0 hoặc 255) cho đường nhanh cv2.copyTo
    opaque_mask: np.ndarray  # (H, W) uint8 (alpha >= 245) cho chế độ AA đầy đủ
    edge_y: np.ndarray  # Chỉ số hàng các pixel bán trong suốt (0 < alpha < 245)
    edge_x: np.ndarray  # Chỉ số cột các pixel bán trong suốt
    edge_fg_u16: np.ndarray  # (N, 3) uint16 = bgr * alpha
    edge_inv_u16: np.ndarray  # (N, 1) uint16 = 255 - alpha
    advance: int  # Bước dịch ngang khi ghép chuỗi token cùng đường cơ sở (baseline)
    pad_left: int  # Độ lệch biên trái của hộp vẽ so với gốc x=0


@dataclass(frozen=True)
class RenderMetrics:
    """Bộ kích thước chữ, độ dày nét và khoảng đệm tỷ lệ động theo khung hình."""

    scale: float
    is_narrow: bool
    bar_h: int
    pad_x: int
    pad_y: int
    hud_font: int
    banner_font: int
    flag_font: int
    header_font: int
    zone_font: int
    tag_font: int
    dense_tag_font: int
    arrow_font: int
    stroke_thin: int
    stroke_bold: int
    box_thick: int
    zone_thick: int
    zone_alert_thick: int
    line_thick: int
    traj_thick: int
    foot_r_inner: int
    foot_r_outer: int
    arrow_len: int
    arrow_thick: int


def compute_render_metrics(width: int, height: int) -> RenderMetrics:
    """Tính kích thước hiển thị cân đối cho cả khung ngang (16:9) lẫn khung dọc (9:16).

    Khi khung hiển thị trong vùng xem 16:9 của trình duyệt, tỷ lệ thu phóng thực tế
    phụ thuộc vào `max(height, width / 1.78)`. Nhờ chuẩn hóa theo đại lượng này, chữ và
    nét vẽ luôn giữ độ lớn rõ ràng đồng đều trên 768x432, 1280x720, 1920x1080 và ảnh dọc.
    """
    w = max(1, int(width))
    h = max(1, int(height))
    ref_dim = max(float(h), float(w) / 1.78)
    scale = max(0.75, min(4.0, ref_dim / 480.0))
    is_narrow = (w / float(h)) < 0.85

    hud_font = max(12, int(round(14.0 * scale)))
    banner_font = max(12, int(round(14.0 * scale)))
    flag_font = max(11, int(round(12.5 * scale)))
    header_font = max(14, int(round(16.0 * scale)))

    # Giới hạn nhẹ cỡ chữ nhãn theo chiều rộng để không quá khổ trên khung dọc hẹp
    zone_font = max(13, min(int(round(15.0 * scale)), max(14, int(w * 0.048))))
    tag_font = max(11, min(int(round(13.0 * scale)), max(12, int(w * 0.040))))
    dense_tag_font = max(10, min(int(round(11.5 * scale)), max(11, int(w * 0.034))))
    arrow_font = max(12, min(int(round(14.0 * scale)), max(13, int(w * 0.044))))

    stroke_thin = max(1, min(3, int(round(1.0 * scale))))
    stroke_bold = max(1, min(4, int(round(1.5 * scale))))

    pad_x = max(8, int(round(10.0 * scale)))
    pad_y = max(4, int(round(5.0 * scale)))
    bar_h = max(28, int(round(hud_font * 1.65 + pad_y * 2)))

    box_thick = max(1, min(6, int(round(1.8 * scale))))
    zone_thick = max(2, min(6, int(round(2.0 * scale))))
    zone_alert_thick = max(3, min(8, int(round(3.0 * scale))))
    line_thick = max(2, min(8, int(round(2.6 * scale))))
    traj_thick = max(1, min(5, int(round(1.8 * scale))))

    foot_r_inner = max(3, min(14, int(round(4.5 * scale))))
    foot_r_outer = foot_r_inner + max(2, int(round(2.0 * scale)))
    arrow_len = max(28, min(140, int(round(36.0 * scale))))
    arrow_thick = max(2, min(7, int(round(2.0 * scale))))

    return RenderMetrics(
        scale=scale,
        is_narrow=is_narrow,
        bar_h=bar_h,
        pad_x=pad_x,
        pad_y=pad_y,
        hud_font=hud_font,
        banner_font=banner_font,
        flag_font=flag_font,
        header_font=header_font,
        zone_font=zone_font,
        tag_font=tag_font,
        dense_tag_font=dense_tag_font,
        arrow_font=arrow_font,
        stroke_thin=stroke_thin,
        stroke_bold=stroke_bold,
        box_thick=box_thick,
        zone_thick=zone_thick,
        zone_alert_thick=zone_alert_thick,
        line_thick=line_thick,
        traj_thick=traj_thick,
        foot_r_inner=foot_r_inner,
        foot_r_outer=foot_r_outer,
        arrow_len=arrow_len,
        arrow_thick=arrow_thick,
    )


@lru_cache(maxsize=48)
def _load_vi_font(size: int) -> ImageFont.FreeTypeFont | None:
    """Nạp font TrueType hệ thống hỗ trợ đầy đủ dấu tiếng Việt."""
    with _FONT_LOCK:
        for path in _FONT_CANDIDATES:
            if Path(path).exists():
                try:
                    return ImageFont.truetype(path, size)
                except Exception:
                    continue
    return None


@lru_cache(maxsize=32)
def _build_tint_lut(color_bgr: tuple[int, int, int], alpha_key: int) -> np.ndarray:
    """Tạo bảng tra cứu LUT 3 kênh cho phủ màu bán trong suốt ROI tại chỗ (nhanh hơn addWeighted 2x)."""
    alpha = alpha_key / 100.0
    inv = 1.0 - alpha
    lut = np.empty((1, 256, 3), dtype=np.uint8)
    vals = np.arange(256, dtype=np.float32)
    for c in range(3):
        lut[0, :, c] = np.clip(vals * inv + color_bgr[c] * alpha + 0.5, 0.0, 255.0).astype(np.uint8)
    lut.setflags(write=False)
    return lut


def _build_text_sprite(
    text: str,
    font_size: int,
    color_bgr: tuple[int, int, int],
    stroke_width: int,
    fixed_baseline: bool = False,
) -> _TextSprite | None:
    """Kết xuất chuỗi tiếng Việt bằng Pillow TrueType kèm mặt nạ tối ưu cho cv2.copyTo & AA thưa."""
    font = _load_vi_font(font_size)
    if font is None or not text:
        return None

    pad = stroke_width + 2
    with _FONT_LOCK:
        bbox = font.getbbox(text, stroke_width=stroke_width)
        adv = max(1, int(round(font.getlength(text))))
        if fixed_baseline:
            ascent, descent = font.getmetrics()
            # Khung cao đồng nhất theo đường cơ sở để ghép nhãn + chữ số thẳng hàng tuyệt đối
            top_extra = max(0, -bbox[1])
            bot_extra = max(0, bbox[3] - (ascent + descent))
            y_base = pad + top_extra
            h = max(1, ascent + descent + pad * 2 + top_extra + bot_extra)
            pad_left = max(pad, -bbox[0] + pad)
            w = max(adv + pad_left + pad, (bbox[2] - bbox[0]) + pad * 2)
            draw_x = pad_left
            draw_y = y_base
        else:
            pad_left = pad - bbox[0]
            w = max(1, (bbox[2] - bbox[0]) + pad * 2)
            h = max(1, (bbox[3] - bbox[1]) + pad * 2)
            draw_x = pad - bbox[0]
            draw_y = pad - bbox[1]

        img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        r, g, b = color_bgr[2], color_bgr[1], color_bgr[0]
        draw.text(
            (draw_x, draw_y),
            text,
            font=font,
            fill=(r, g, b, 255),
            stroke_width=stroke_width,
            stroke_fill=(0, 0, 0, 235),
        )
        rgba = np.asarray(img, dtype=np.uint8)

    bgr = np.ascontiguousarray(rgba[:, :, [2, 1, 0]])
    alpha = np.ascontiguousarray(rgba[:, :, 3])
    copy_mask = np.ascontiguousarray((alpha >= 96).astype(np.uint8) * 255)
    opaque_mask = np.ascontiguousarray((alpha >= 245).astype(np.uint8) * 255)
    ey, ex = np.nonzero((alpha > 12) & (alpha < 245))
    if ey.size:
        a_edge = alpha[ey, ex, None].astype(np.uint16)
        edge_fg = np.ascontiguousarray(bgr[ey, ex].astype(np.uint16) * a_edge)
        edge_inv = np.ascontiguousarray((255 - a_edge))
    else:
        edge_fg = np.empty((0, 3), dtype=np.uint16)
        edge_inv = np.empty((0, 1), dtype=np.uint16)

    return _TextSprite(
        bgr=bgr,
        copy_mask=copy_mask,
        opaque_mask=opaque_mask,
        edge_y=ey,
        edge_x=ex,
        edge_fg_u16=edge_fg,
        edge_inv_u16=edge_inv,
        advance=adv,
        pad_left=pad_left if fixed_baseline else 0,
    )


@lru_cache(maxsize=512)
def _render_text_sprite_cached(
    text: str,
    font_size: int,
    color_bgr: tuple[int, int, int],
    stroke_width: int,
    fixed_baseline: bool = False,
) -> _TextSprite | None:
    """Cache giới hạn cho nhãn tái sử dụng nhiều khung hình (ID track, tên vùng, token HUD, chữ số)."""
    return _build_text_sprite(text, font_size, color_bgr, stroke_width, fixed_baseline=fixed_baseline)


@lru_cache(maxsize=64)
def _render_dynamic_sprite_cached(
    text: str,
    font_size: int,
    color_bgr: tuple[int, int, int],
    stroke_width: int,
) -> _TextSprite | None:
    """Cache riêng cho chuỗi dài ít lặp lại (tiêu đề chế độ xem chẩn đoán) tránh đẩy nhãn ID."""
    return _build_text_sprite(text, font_size, color_bgr, stroke_width, fixed_baseline=False)


def _get_sprite(
    text: str,
    font_size: int,
    color_bgr: tuple[int, int, int],
    stroke_width: int,
    dynamic: bool = False,
    fixed_baseline: bool = False,
) -> _TextSprite | None:
    if dynamic and not fixed_baseline:
        return _render_dynamic_sprite_cached(text, font_size, color_bgr, stroke_width)
    return _render_text_sprite_cached(text, font_size, color_bgr, stroke_width, fixed_baseline)


def _fit_sprite_to_width(
    text: str,
    font_size: int,
    color_bgr: tuple[int, int, int],
    stroke_width: int,
    max_width: int,
    min_font: int = 10,
    dynamic: bool = False,
) -> tuple[_TextSprite | None, int]:
    """Tự giảm nhẹ cỡ chữ theo bước chẵn nếu sprite vượt quá bề rộng khả dụng."""
    size = max(min_font, int(font_size))
    sprite = _get_sprite(text, size, color_bgr, stroke_width, dynamic=dynamic)
    if sprite is None or max_width <= 0:
        return sprite, size

    sw = sprite.bgr.shape[1]
    if sw <= max_width or size <= min_font:
        return sprite, size

    est = max(min_font, int(size * (max_width / float(sw)) * 0.96))
    est = max(min_font, (est // 2) * 2)
    adj_stroke = max(1, min(stroke_width, 1 if est < 18 else stroke_width))
    sprite = _get_sprite(text, est, color_bgr, adj_stroke, dynamic=dynamic)
    while sprite is not None and sprite.bgr.shape[1] > max_width and est > min_font:
        est = max(min_font, est - 2)
        adj_stroke = max(1, min(stroke_width, 1 if est < 18 else stroke_width))
        sprite = _get_sprite(text, est, color_bgr, adj_stroke, dynamic=dynamic)
    return sprite, est


def _blit_sprite(
    canvas: np.ndarray,
    sprite: _TextSprite,
    pos: tuple[int, int],
    fast: bool = True,
) -> tuple[int, int]:
    """Dán sprite lên khung hình: `fast=True` dùng cv2.copyTo AVX2 (~8µs), `fast=False` thêm AA biên ngoài."""
    ch, cw = canvas.shape[:2]
    sh, sw = sprite.bgr.shape[:2]
    x1, y1 = int(pos[0]), int(pos[1])
    x2, y2 = x1 + sw, y1 + sh

    sx1 = max(0, -x1)
    sy1 = max(0, -y1)
    dx1 = max(0, x1)
    dy1 = max(0, y1)
    dx2 = min(cw, x2)
    dy2 = min(ch, y2)
    if dx2 <= dx1 or dy2 <= dy1:
        return sw, sh

    roi = canvas[dy1:dy2, dx1:dx2]
    full_inside = (sx1 == 0 and sy1 == 0 and (dx2 - dx1) == sw and (dy2 - dy1) == sh)

    if fast:
        if full_inside:
            cv2.copyTo(sprite.bgr, sprite.copy_mask, roi)
        else:
            sy2 = sy1 + (dy2 - dy1)
            sx2 = sx1 + (dx2 - dx1)
            cv2.copyTo(sprite.bgr[sy1:sy2, sx1:sx2], sprite.copy_mask[sy1:sy2, sx1:sx2], roi)
        return sw, sh

    # Chế độ AA biên ngoài đầy đủ (dùng cho nhãn nổi lớn như tên vùng cấm / mũi tên IN-OUT)
    if full_inside:
        cv2.copyTo(sprite.bgr, sprite.opaque_mask, roi)
        if sprite.edge_y.size:
            t = roi[sprite.edge_y, sprite.edge_x].astype(np.uint16) * sprite.edge_inv_u16 + sprite.edge_fg_u16 + 128
            roi[sprite.edge_y, sprite.edge_x] = ((t + (t >> 8)) >> 8).astype(np.uint8)
    else:
        sy2 = sy1 + (dy2 - dy1)
        sx2 = sx1 + (dx2 - dx1)
        cv2.copyTo(sprite.bgr[sy1:sy2, sx1:sx2], sprite.copy_mask[sy1:sy2, sx1:sx2], roi)
    return sw, sh


def _put_text_vi(
    canvas: np.ndarray,
    text: str,
    pos: tuple[int, int],
    font_size: int = 15,
    color_bgr: tuple[int, int, int] = (255, 255, 255),
    stroke_width: int = 2,
    max_width: int = 0,
    dynamic: bool = False,
    fast: bool = False,
) -> tuple[int, int]:
    """Ghi chữ tiếng Việt có dấu sắc nét lên khung hình OpenCV (có cache sprite)."""
    if max_width > 0:
        sprite, actual_size = _fit_sprite_to_width(
            text, font_size, color_bgr, stroke_width, max_width=max_width, dynamic=dynamic
        )
    else:
        actual_size = font_size
        sprite = _get_sprite(text, font_size, color_bgr, stroke_width, dynamic=dynamic)

    if sprite is None:
        cv2.putText(
            canvas,
            text,
            (int(pos[0]), int(pos[1]) + actual_size),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.4, actual_size / 30.0),
            color_bgr,
            max(1, stroke_width),
            cv2.LINE_AA,
        )
        return max(1, len(text) * actual_size // 2), actual_size + 4

    return _blit_sprite(canvas, sprite, pos, fast=fast)


def _measure_token_row(
    tokens: list[tuple[str, bool]],
    font_size: int,
    color_bgr: tuple[int, int, int],
    stroke_width: int,
) -> tuple[list[_TextSprite], int, int]:
    """Chuẩn bị danh sách sprite token cùng đường cơ sở (tách chữ số từng ký tự -> 100% trúng cache)."""
    sprites: list[_TextSprite] = []
    total_w = 0
    max_h = 0
    for text, per_char in tokens:
        if not text:
            continue
        pieces = list(text) if per_char else [text]
        for piece in pieces:
            sp = _get_sprite(piece, font_size, color_bgr, stroke_width, dynamic=False, fixed_baseline=True)
            if sp is not None:
                sprites.append(sp)
                total_w += sp.advance
                if sp.bgr.shape[0] > max_h:
                    max_h = sp.bgr.shape[0]
    return sprites, total_w, max_h


def _fit_token_row(
    tokens: list[tuple[str, bool]],
    font_size: int,
    color_bgr: tuple[int, int, int],
    stroke_width: int,
    max_width: int,
    min_font: int = 10,
) -> tuple[list[_TextSprite], int, int]:
    """Tự khớp bề rộng cho dãy token HUD mà KHÔNG gọi Pillow lại khi chỉ thay đổi số FPS/đếm."""
    size = max(min_font, int(font_size))
    sprites, total_w, max_h = _measure_token_row(tokens, size, color_bgr, stroke_width)
    if not sprites or max_width <= 0 or total_w <= max_width or size <= min_font:
        return sprites, total_w, max_h

    est = max(min_font, int(size * (max_width / float(total_w)) * 0.96))
    est = max(min_font, (est // 2) * 2)
    adj_stroke = max(1, min(stroke_width, 1 if est < 18 else stroke_width))
    sprites, total_w, max_h = _measure_token_row(tokens, est, color_bgr, adj_stroke)
    while sprites and total_w > max_width and est > min_font:
        est = max(min_font, est - 2)
        adj_stroke = max(1, min(stroke_width, 1 if est < 18 else stroke_width))
        sprites, total_w, max_h = _measure_token_row(tokens, est, color_bgr, adj_stroke)
    return sprites, total_w, max_h


def _blit_token_row(canvas: np.ndarray, sprites: list[_TextSprite], x: int, y: int) -> None:
    """Dán tuần tự dãy token đã căn đường cơ sở bằng cv2.copyTo siêu tốc."""
    cursor_x = int(x)
    for sp in sprites:
        _blit_sprite(canvas, sp, (cursor_x - sp.pad_left, y), fast=True)
        cursor_x += sp.advance


def _draw_direction_arrows(
    canvas: np.ndarray,
    line_a: tuple[float, float],
    line_b: tuple[float, float],
    invert_direction: bool,
    metrics: RenderMetrics,
    top_safe_y: int,
) -> None:
    """Vẽ mũi tên pháp tuyến chỉ rõ chiều IN / OUT tỷ lệ theo kích thước khung hình."""
    mx = (line_a[0] + line_b[0]) * 0.5
    my = (line_a[1] + line_b[1]) * 0.5
    dx = line_b[0] - line_a[0]
    dy = line_b[1] - line_a[1]
    length = math.hypot(dx, dy)
    if length < 10.0:
        return

    # Vector pháp tuyến tương ứng dấu dương của signed_distance_to_line: (-dy, dx)
    nx = -dy / length
    ny = dx / length
    if invert_direction:
        nx, ny = -nx, -ny

    h, w = canvas.shape[:2]
    alen = metrics.arrow_len
    in_tip = (int(round(mx + nx * alen)), int(round(my + ny * alen)))
    out_tip = (int(round(mx - nx * alen)), int(round(my - ny * alen)))
    mid_pt = (int(round(mx)), int(round(my)))

    cv2.arrowedLine(canvas, mid_pt, in_tip, (60, 230, 120), metrics.arrow_thick, cv2.LINE_AA, tipLength=0.35)
    cv2.arrowedLine(canvas, mid_pt, out_tip, (60, 180, 255), metrics.arrow_thick, cv2.LINE_AA, tipLength=0.35)

    label_gap = max(10, int(round(metrics.arrow_font * 0.85)))
    for label, tip, sign, color in (
        ("IN", in_tip, 1.0, (60, 235, 130)),
        ("OUT", out_tip, -1.0, (60, 185, 255)),
    ):
        sprite = _get_sprite(label, metrics.arrow_font, color, metrics.stroke_bold)
        if sprite is not None:
            sh, sw = sprite.bgr.shape[:2]
            cx = tip[0] + nx * sign * label_gap
            cy = tip[1] + ny * sign * label_gap
            px = max(metrics.pad_x, min(w - sw - metrics.pad_x, int(round(cx - sw * 0.5))))
            py = max(top_safe_y, min(h - sh - metrics.pad_y, int(round(cy - sh * 0.5))))
            _blit_sprite(canvas, sprite, (px, py), fast=False)
        else:
            _put_text_vi(
                canvas, label, (tip[0], tip[1]), font_size=metrics.arrow_font,
                color_bgr=color, stroke_width=metrics.stroke_bold,
            )


def _blend_rect_roi(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color_bgr: tuple[int, int, int],
    alpha: float,
) -> None:
    """Phủ màu bán trong suốt trên lát cắt ROI bằng bảng LUT tại chỗ (0 cấp phát mảng tạm)."""
    h, w = canvas.shape[:2]
    rx1, ry1 = max(0, x1), max(0, y1)
    rx2, ry2 = min(w, x2), min(h, y2)
    if rx2 <= rx1 or ry2 <= ry1:
        return
    roi = canvas[ry1:ry2, rx1:rx2]
    alpha_key = max(0, min(100, int(round(alpha * 100.0))))
    lut = _build_tint_lut(color_bgr, alpha_key)
    cv2.LUT(roi, lut, dst=roi)


def _draw_hud(
    canvas: np.ndarray,
    dip_result: DIPResult,
    analysis: FrameAnalysisResult,
    dip_cfg: DIPConfig,
    fps: float,
    device_label: str,
    metrics: RenderMetrics,
) -> int:
    """Vẽ thanh trạng thái HUD bán trong suốt tỷ lệ động, ghép token cache (0 lần gọi Pillow/khung)."""
    h, w = canvas.shape[:2]
    avail_w = max(60, w - metrics.pad_x * 2)

    if metrics.is_narrow:
        tokens1: list[tuple[str, bool]] = [
            ("Vào: ", False),
            (str(analysis.total_in), True),
            ("  |  Ra: ", False),
            (str(analysis.total_out), True),
            ("  |  Xâm nhập: ", False),
            (str(analysis.active_intrusion_count), True),
        ]
        tokens2: list[tuple[str, bool]] = [
            ("FPS: ", False),
            (f"{fps:.1f}", True),
            ("  |  ", False),
            (device_label, False),
        ]
        sp1, _, h1 = _fit_token_row(tokens1, metrics.hud_font, (240, 245, 252), metrics.stroke_thin, avail_w)
        sp2, _, h2 = _fit_token_row(
            tokens2,
            max(11, int(round(metrics.hud_font * 0.88))),
            (190, 222, 248),
            metrics.stroke_thin,
            avail_w,
        )
        h1 = h1 or (metrics.hud_font + 4)
        h2 = h2 or (metrics.hud_font + 4)
        gap = max(2, metrics.pad_y // 2)
        bar_h = h1 + h2 + metrics.pad_y * 2 + gap
        _blend_rect_roi(canvas, 0, 0, w, bar_h, (15, 20, 29), 0.78)
        if sp1:
            _blit_token_row(canvas, sp1, metrics.pad_x, metrics.pad_y)
        if sp2:
            _blit_token_row(canvas, sp2, metrics.pad_x, metrics.pad_y + h1 + gap)
    else:
        tokens: list[tuple[str, bool]] = [
            ("Vào: ", False),
            (str(analysis.total_in), True),
            ("  |  Ra: ", False),
            (str(analysis.total_out), True),
            ("  |  Xâm nhập: ", False),
            (str(analysis.active_intrusion_count), True),
            ("  |  FPS: ", False),
            (f"{fps:.1f}", True),
            ("  |  ", False),
            (device_label, False),
        ]
        sp_row, _, th = _fit_token_row(tokens, metrics.hud_font, (240, 245, 252), metrics.stroke_thin, avail_w)
        th = th or (metrics.hud_font + 4)
        bar_h = max(metrics.bar_h, th + metrics.pad_y * 2)
        _blend_rect_roi(canvas, 0, 0, w, bar_h, (15, 20, 29), 0.76)
        ty = max(1, (bar_h - th) // 2)
        if sp_row:
            _blit_token_row(canvas, sp_row, metrics.pad_x, ty)
        else:
            status_text = (
                f"Vao: {analysis.total_in} | Ra: {analysis.total_out} | "
                f"Xam nhap: {analysis.active_intrusion_count} | FPS: {fps:.1f} | {device_label}"
            )
            _put_text_vi(canvas, status_text, (metrics.pad_x, ty), metrics.hud_font, (240, 245, 252), metrics.stroke_thin, fast=True)

    hud_bottom = bar_h

    # Banner cảnh báo xâm nhập nổi bật
    if analysis.active_intrusion_count > 0:
        alert_msg = (
            f"CẢNH BÁO! {analysis.active_intrusion_count} NGƯỜI XÂM NHẬP"
            if metrics.is_narrow
            else f"CẢNH BÁO! PHÁT HIỆN {analysis.active_intrusion_count} NGƯỜI XÂM NHẬP VÙNG CẤM"
        )
        sp_alert, _ = _fit_sprite_to_width(
            alert_msg, metrics.banner_font, (255, 255, 255), metrics.stroke_thin, max_width=avail_w
        )
        ah = sp_alert.bgr.shape[0] if sp_alert is not None else metrics.banner_font + 4
        alert_bar_h = max(metrics.bar_h, ah + metrics.pad_y * 2)
        _blend_rect_roi(canvas, 0, bar_h, w, bar_h + alert_bar_h, (0, 0, 210), 0.82)
        ay = bar_h + max(1, (alert_bar_h - ah) // 2)
        if sp_alert is not None:
            _blit_sprite(canvas, sp_alert, (metrics.pad_x, ay), fast=True)
        else:
            _put_text_vi(canvas, alert_msg, (metrics.pad_x, ay), metrics.banner_font, (255, 255, 255), metrics.stroke_thin, fast=True)
        hud_bottom = bar_h + alert_bar_h

    # Nhãn kỹ thuật XLA đang bật ở góc trái dưới (ghép token số -> 0 Pillow call/frame)
    flag_tokens: list[tuple[str, bool]] = []
    if dip_cfg.gamma_enabled:
        flag_tokens.append((f"Gamma={dip_cfg.gamma:.2f}", False))
    if dip_cfg.clahe_enabled:
        if flag_tokens:
            flag_tokens.append((" | ", False))
        flag_tokens.append((f"CLAHE({dip_cfg.color_space.upper()})", False))
    if dip_cfg.denoise_method != "none":
        if flag_tokens:
            flag_tokens.append((" | ", False))
        flag_tokens.append((dip_cfg.denoise_method.upper(), False))
    if dip_cfg.motion_gate_enabled:
        if flag_tokens:
            flag_tokens.append((" | ", False))
        state = "MOTION" if dip_result.has_motion else "STANDBY"
        flag_tokens.append((f"MG:{state}(", False))
        flag_tokens.append((f"{dip_result.motion_ratio * 100:.1f}", True))
        flag_tokens.append(("%)", False))

    if flag_tokens:
        sp_flags, _, fh = _fit_token_row(flag_tokens, metrics.flag_font, (200, 232, 255), metrics.stroke_thin, avail_w)
        if sp_flags:
            _blit_token_row(canvas, sp_flags, metrics.pad_x, max(hud_bottom + 2, h - fh - metrics.pad_y))
    elif dip_cfg.motion_gate_enabled and not dip_result.has_motion:
        sp_st = _get_sprite("STANDBY", metrics.flag_font, (120, 220, 255), metrics.stroke_thin)
        if sp_st is not None:
            sh, sw = sp_st.bgr.shape[:2]
            _blit_sprite(canvas, sp_st, (max(metrics.pad_x, w - sw - metrics.pad_x), max(hud_bottom + 2, h - sh - metrics.pad_y)), fast=True)

    return hud_bottom


def _rects_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def _choose_tag_pos(
    x1: int,
    y1: int,
    tw: int,
    th: int,
    w: int,
    h: int,
    top_safe_y: int,
    placed: list[tuple[int, int, int, int]],
) -> tuple[int, int]:
    """Chọn vị trí nhãn gọn sạch gần hộp người, tránh chồng chéo trong cảnh đông người."""
    tx = max(2, min(w - tw - 2, x1))
    cand_above = (tx, max(top_safe_y, min(h - th - 2, y1 - th - 1)))
    cand_inside = (max(2, min(w - tw - 2, x1 + 2)), max(top_safe_y, min(h - th - 2, y1 + 2)))

    r_above = (cand_above[0], cand_above[1], cand_above[0] + tw, cand_above[1] + th)
    if not any(_rects_overlap(r_above, prev) for prev in placed):
        placed.append(r_above)
        return cand_above

    r_inside = (cand_inside[0], cand_inside[1], cand_inside[0] + tw, cand_inside[1] + th)
    if not any(_rects_overlap(r_inside, prev) for prev in placed):
        placed.append(r_inside)
        return cand_inside

    placed.append(r_above)
    return cand_above


def render_frame(
    raw_frame: np.ndarray,
    dip_result: DIPResult,
    analysis: FrameAnalysisResult,
    zones_cfg: ZonesConfig,
    dip_cfg: DIPConfig,
    fps: float = 0.0,
    device_label: str = "CPU",
    view_mode: str = "result",
    alpha: float = 0.30,
) -> np.ndarray:
    """Kết xuất khung hình hiển thị theo `view_mode` được chọn trên giao diện."""
    h, w = raw_frame.shape[:2]
    metrics = compute_render_metrics(w, h)
    avail_w = max(60, w - metrics.pad_x * 2)

    if view_mode == "original":
        out = raw_frame.copy()
        _put_text_vi(
            out,
            "ẢNH GỐC",
            (metrics.pad_x, metrics.pad_y + 2),
            font_size=metrics.header_font,
            color_bgr=(255, 255, 255),
            stroke_width=metrics.stroke_bold,
            max_width=avail_w,
        )
        return out

    if view_mode == "preprocessed":
        out = dip_result.processed_frame.copy()
        flags = [dip_cfg.color_space.upper()]
        if dip_cfg.gamma_enabled:
            flags.append(f"G={dip_cfg.gamma:.2f}")
        if dip_cfg.clahe_enabled:
            flags.append("CLAHE")
        if dip_cfg.denoise_method != "none":
            flags.append(dip_cfg.denoise_method.upper())
        _put_text_vi(
            out,
            f"TIỀN XỬ LÝ | {' '.join(flags)}",
            (metrics.pad_x, metrics.pad_y + 2),
            font_size=metrics.header_font,
            color_bgr=(100, 255, 200),
            stroke_width=metrics.stroke_bold,
            max_width=avail_w,
            dynamic=True,
        )
        return out

    if view_mode == "motion_mask":
        mask_u8 = (
            np.zeros((h, w), dtype=np.uint8)
            if dip_result.motion_mask.size == 0
            else dip_result.motion_mask
        )
        scaled = ((mask_u8.astype(np.uint16) * 154) >> 8).astype(np.uint8)
        out = cv2.merge((scaled, mask_u8, scaled))
        _put_text_vi(
            out,
            f"MẶT NẠ CHUYỂN ĐỘNG | Otsu={dip_result.otsu_threshold:.0f} | {dip_result.motion_ratio * 100:.2f}%",
            (metrics.pad_x, metrics.pad_y + 2),
            font_size=metrics.header_font,
            color_bgr=(0, 255, 180),
            stroke_width=metrics.stroke_bold,
            max_width=avail_w,
            dynamic=True,
        )
        return out

    # Chế độ mặc định: "result" (đầy đủ lớp Alpha-blending, bbox, ID, vạch đếm, HUD)
    out = dip_result.processed_frame.copy()
    oh, ow = out.shape[:2]
    if oh != h or ow != w:
        h, w = oh, ow
        metrics = compute_render_metrics(w, h)
        avail_w = max(60, w - metrics.pad_x * 2)

    alpha_clamped = float(max(0.05, min(0.85, alpha)))
    hud_rows = 2 if metrics.is_narrow else 1
    est_hud_bottom = metrics.bar_h * (hud_rows + (1 if analysis.active_intrusion_count > 0 else 0)) + 2

    # 1) Phủ màu bán trong suốt cho các vùng cấm bằng Alpha-blending trên ROI bao ngoài
    if analysis.prepared_zones:
        all_pts = np.vstack([pz.points_px for pz in analysis.prepared_zones])
        x0 = max(0, int(all_pts[:, 0].min()))
        y0 = max(0, int(all_pts[:, 1].min()))
        x1 = min(w, int(all_pts[:, 0].max()) + 1)
        y1 = min(h, int(all_pts[:, 1].max()) + 1)
        if x1 > x0 and y1 > y0:
            roi = out[y0:y1, x0:x1]
            overlay_roi = roi.copy()
            offset = np.array([x0, y0], dtype=np.int32)
            for pzone in analysis.prepared_zones:
                fill_color = (0, 0, 255) if pzone.is_alert else (255, 180, 0)
                cv2.fillPoly(overlay_roi, [pzone.points_px - offset], fill_color)
            cv2.addWeighted(overlay_roi, alpha_clamped, roi, 1.0 - alpha_clamped, 0.0, roi)

        for pzone in analysis.prepared_zones:
            border_color = (0, 0, 255) if pzone.is_alert else (255, 200, 40)
            thickness = metrics.zone_alert_thick if pzone.is_alert else metrics.zone_thick
            cv2.polylines(out, [pzone.points_px], True, border_color, thickness, cv2.LINE_AA)

            # Neo nhãn ở đỉnh trên cùng (y nhỏ nhất) và kẹp gọn trong khung dưới thanh HUD
            top_idx = int(np.argmin(pzone.points_px[:, 1]))
            anchor = pzone.points_px[top_idx]
            sp_zone, _ = _fit_sprite_to_width(
                pzone.name, metrics.zone_font, (255, 255, 255), metrics.stroke_bold, max_width=avail_w
            )
            if sp_zone is not None:
                zh, zw = sp_zone.bgr.shape[:2]
                zx = max(metrics.pad_x, min(w - zw - metrics.pad_x, int(anchor[0]) + 4))
                zy = max(est_hud_bottom, min(h - zh - metrics.pad_y, int(anchor[1]) - zh - 2))
                _blit_sprite(out, sp_zone, (zx, zy), fast=False)
            else:
                _put_text_vi(
                    out,
                    pzone.name,
                    (int(anchor[0]) + 4, max(est_hud_bottom, int(anchor[1]) - metrics.zone_font - 6)),
                    font_size=metrics.zone_font,
                    color_bgr=(255, 255, 255),
                    stroke_width=metrics.stroke_bold,
                )

    # 2) Vạch đếm người & mũi tên chiều IN/OUT
    if analysis.line_px is not None:
        la, lb = analysis.line_px
        cv2.line(
            out,
            (int(round(la[0])), int(round(la[1]))),
            (int(round(lb[0])), int(round(lb[1]))),
            (0, 230, 255),
            metrics.line_thick,
            cv2.LINE_AA,
        )
        _draw_direction_arrows(out, la, lb, zones_cfg.line.invert_direction, metrics, est_hud_bottom)

    # 3) Quỹ đạo di chuyển (vẽ gộp theo nhóm), bounding box, nhãn gọn & điểm neo chân người
    tracks = analysis.tracks
    is_dense = len(tracks) > 12
    tag_font_size = metrics.dense_tag_font if is_dense else metrics.tag_font
    tag_stroke = metrics.stroke_thin if is_dense else metrics.stroke_bold
    line_type = cv2.LINE_8 if is_dense else cv2.LINE_AA

    normal_trajs: list[np.ndarray] = []
    alert_trajs: list[np.ndarray] = []
    ordered_tracks = sorted(tracks, key=lambda p: 1 if p.track_id in analysis.intruding_track_ids else 0)
    for person in ordered_tracks:
        traj = analysis.trajectories.get(person.track_id)
        if traj and len(traj) >= 2:
            pts = np.rint(traj).astype(np.int32)
            if person.track_id in analysis.intruding_track_ids:
                alert_trajs.append(pts)
            else:
                normal_trajs.append(pts)

    if normal_trajs:
        cv2.polylines(out, normal_trajs, False, (40, 220, 90), metrics.traj_thick, line_type)
    if alert_trajs:
        cv2.polylines(out, alert_trajs, False, (0, 0, 255), metrics.traj_thick, line_type)

    placed_tag_rects: list[tuple[int, int, int, int]] = []
    outer_ring_thick = max(1, metrics.box_thick // 2)

    for person in ordered_tracks:
        tid = person.track_id
        x1, y1, x2, y2 = person.bbox
        is_intruding = tid in analysis.intruding_track_ids
        box_color = (0, 0, 255) if is_intruding else (40, 220, 90)

        cv2.rectangle(
            out,
            (x1, y1),
            (x2, y2),
            box_color,
            metrics.box_thick + (1 if is_intruding else 0),
        )

        # Nhãn gọn sạch: cảnh đông chỉ hiện "#ID" (tỷ lệ trúng cache ~100%, không chồng rối)
        if is_dense:
            tag = f"#{tid} XÂM NHẬP" if is_intruding else f"#{tid}"
        else:
            tag = f"#{tid} · {person.confidence:.1f}"
            if is_intruding:
                tag += " [XÂM NHẬP]"

        tag_color = (140, 150, 255) if is_intruding else (255, 255, 255)
        sp_tag = _get_sprite(tag, tag_font_size, tag_color, tag_stroke)
        if sp_tag is not None:
            th, tw = sp_tag.bgr.shape[:2]
            tx, ty = _choose_tag_pos(x1, y1, tw, th, w, h, est_hud_bottom, placed_tag_rects)
            _blit_sprite(out, sp_tag, (tx, ty), fast=True)
        else:
            _put_text_vi(
                out,
                tag,
                (x1, max(est_hud_bottom, y1 - tag_font_size - 4)),
                font_size=tag_font_size,
                color_bgr=tag_color,
                stroke_width=tag_stroke,
                fast=True,
            )

        # Chấm điểm neo chân người
        fx, fy = int(round(person.foot_point[0])), int(round(person.foot_point[1]))
        cv2.circle(out, (fx, fy), metrics.foot_r_inner, (0, 255, 255), -1, line_type)
        cv2.circle(out, (fx, fy), metrics.foot_r_outer, box_color, outer_ring_thick, line_type)

    # 4) Thanh HUD tổng hợp vẽ sau cùng để luôn sắc nét trên cùng
    _draw_hud(out, dip_result, analysis, dip_cfg, fps, device_label, metrics)
    return out
