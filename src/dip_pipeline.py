"""Pipeline tiền xử lý ảnh số chuẩn giáo trình Xử lý ảnh.

Ánh xạ trực tiếp với 3 tài liệu trong NotebookLM:
1. `01_Giao trinh xu ly anh.pdf`:
   - Ch. 1, Mục 1.1.2.3 (Khử nhiễu) & 1.1.2.4 (Chỉnh mức xám)
   - Ch. 2, Mục 2.1.1 (Histogram), 2.1.2 (Tăng/giảm sáng), 2.1.5 (Cân bằng Histogram),
     2.1.6 (Tách ngưỡng tự động), 2.2.1 (Phép cuộn & mẫu), 2.3.1 (Hình thái học)
2. `02_Sandipan Dey - Hands-On Image Processing with Python (2018)`:
   - Ch. 1 (Không gian màu RGB/HSV/YCbCr tr. 26-28; trừ 2 khung hình tr. 48)
   - Ch. 4 (Power-law/Gamma tr. 136; Adaptive HE tr. 147-151; Gaussian/Median/Bilateral tr. 160-166)
   - Ch. 6 (Opening & Closing tr. 223-225, 241), Ch. 8 (Otsu tr. 285)
3. `03_Digital Image Processing 4th Ed (Gonzalez & Woods)`:
   - Ch. 2 Eq. (2-24), Ch. 3 Eq. (3-5, 3-15, 3-28, 3-45), Ch. 5 Eq. (5-27),
     Ch. 6 (HSI), Ch. 8 Eq. (8-60), Ch. 9 Eq. (9-5, 9-10, 9-11),
     Ch. 10 Eq. (10-61..10-63, 10-115..10-117).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from .config import DIPConfig

# Mỗi luồng sở hữu bộ đệm CLAHE riêng vì cv2.CLAHE mang trạng thái nội bộ C++
_THREAD_LOCAL = threading.local()
_CLAHE_CACHE_MAX = 16


@dataclass
class DIPResult:
    """Kết quả xử lý một khung hình qua DIPPipeline."""

    processed_frame: np.ndarray  # Ảnh BGR sau khi tăng sáng / CLAHE / khử nhiễu
    motion_mask: np.ndarray  # Mặt nạ nhị phân chuyển động (Frame-Diff + Otsu + Hình thái học)
    has_motion: bool  # True nếu được phép chạy bước phát hiện (hoặc Motion Gate đang tắt)
    motion_ratio: float  # Tỷ lệ pixel chuyển động trên toàn khung [0.0 .. 1.0]
    otsu_threshold: float  # Giá trị ngưỡng Otsu tự động tính được ở khung hiện tại


@lru_cache(maxsize=64)
def _build_gamma_lut(gamma_key: float) -> np.ndarray:
    """Tạo và cache bảng tra cứu LUT 256 phần tử chỉ đọc theo giá trị gamma."""
    idx = np.arange(256, dtype=np.float32) / 255.0
    lut = np.clip((idx ** gamma_key) * 255.0, 0.0, 255.0).astype(np.uint8)
    lut.setflags(write=False)
    return lut


def apply_gamma_lut(channel: np.ndarray, gamma: float) -> np.ndarray:
    """Biến đổi hàm mũ (Gamma / Power-Law): s = 255 * (r / 255)^gamma.

    Dùng bảng tra cứu LUT 256 phần tử (có cache) để đạt tốc độ O(1) mỗi điểm ảnh
    thay vì gọi phép lũy thừa lặp lại trên hàng trăm nghìn pixel.
    - gamma < 1.0: kéo sáng vùng tối (phù hợp camera thiếu sáng / ngược sáng).
    - gamma > 1.0: làm tối vùng sáng, tăng độ tương phản khi bị chói sáng.
    """
    safe_gamma = round(max(0.05, float(gamma)), 3)
    if abs(safe_gamma - 1.0) < 1e-6:
        return channel.copy()
    return cv2.LUT(channel, _build_gamma_lut(safe_gamma))


def _get_clahe(clip_key: float, grid: int) -> cv2.CLAHE:
    """Lấy đối tượng cv2.CLAHE từ cache cục bộ theo từng luồng (thread-safe)."""
    cache: dict[tuple[float, int], cv2.CLAHE] | None = getattr(_THREAD_LOCAL, "clahe_cache", None)
    if cache is None:
        cache = {}
        _THREAD_LOCAL.clahe_cache = cache

    key = (clip_key, grid)
    clahe = cache.get(key)
    if clahe is None:
        if len(cache) >= _CLAHE_CACHE_MAX:
            cache.clear()
        clahe = cv2.createCLAHE(clipLimit=clip_key, tileGridSize=(grid, grid))
        cache[key] = clahe
    return clahe


@lru_cache(maxsize=16)
def _get_morph_kernel(mk: int) -> np.ndarray:
    """Tạo và cache phần tử cấu trúc hình elip chỉ đọc cho phép toán hình thái học."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk))
    kernel.setflags(write=False)
    return kernel


def apply_clahe(
    channel: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: int = 8,
) -> np.ndarray:
    """Cân bằng lược đồ cục bộ thích nghi có giới hạn độ dốc (CLAHE).

    Khắc phục 2 nhược điểm lớn của cân bằng histogram toàn cục (Gonzalez Eq. 3-15):
    - Tăng tương phản cục bộ cho cả vùng tối lẫn vùng sáng trong cùng 1 khung hình.
    - Giới hạn `clip_limit` tránh khuếch đại nhiễu ở vùng nền phẳng và nội suy song
      tuyến giữa các ô lưới để khử hiệu ứng khối (blocky effect).
    """
    grid = max(2, int(tile_grid_size))
    clip_key = round(max(0.1, float(clip_limit)), 2)
    return _get_clahe(clip_key, grid).apply(channel)


class DIPPipeline:
    """Bộ tiền xử lý ảnh số & cổng chuyển động (Motion Gate)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._prev_gray: np.ndarray | None = None

    def reset(self) -> None:
        """Đặt lại khung tham chiếu cho bước trừ ảnh liên khung."""
        with self._lock:
            self._prev_gray = None

    def enhance_color_space(self, frame_bgr: np.ndarray, cfg: DIPConfig) -> np.ndarray:
        """Tăng cường độ sáng/tương phản CHỈ trên kênh độ sáng (Y hoặc V).

        Tại sao không áp dụng trực tiếp lên R, G, B?
        Vì thay đổi độc lập 3 kênh RGB sẽ phá vỡ tỷ lệ màu gốc (lệch sắc độ).
        Tách sang YCrCb (kênh Y = Luminance) hoặc HSV (kênh V = Value) giúp giữ
        nguyên thông tin màu (Cr, Cb hoặc H, S) và chỉ cải thiện độ sáng.
        """
        if frame_bgr.size == 0:
            return frame_bgr

        need_gamma = cfg.gamma_enabled and abs(float(cfg.gamma) - 1.0) >= 1e-3
        need_clahe = cfg.clahe_enabled
        if not need_gamma and not need_clahe:
            return frame_bgr

        # Hỗ trợ an toàn nếu đầu vào là ảnh xám 2D
        if frame_bgr.ndim == 2:
            lum = frame_bgr
            if need_gamma:
                lum = apply_gamma_lut(lum, cfg.gamma)
            if need_clahe:
                lum = apply_clahe(lum, cfg.clahe_clip_limit, cfg.clahe_tile_size)
            return lum

        if cfg.color_space == "hsv":
            converted = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
            lum_idx = 2  # Kênh V
            inv_code = cv2.COLOR_HSV2BGR
        else:
            converted = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
            lum_idx = 0  # Kênh Y
            inv_code = cv2.COLOR_YCrCb2BGR

        # Trích riêng kênh độ sáng liền kề và ghi ngược trực tiếp (tránh cấp phát dư từ split/merge)
        lum = np.ascontiguousarray(converted[:, :, lum_idx])
        if need_gamma:
            lum = apply_gamma_lut(lum, cfg.gamma)
        if need_clahe:
            lum = apply_clahe(lum, cfg.clahe_clip_limit, cfg.clahe_tile_size)

        converted[:, :, lum_idx] = lum
        return cv2.cvtColor(converted, inv_code)

    def denoise(self, frame_bgr: np.ndarray, cfg: DIPConfig) -> np.ndarray:
        """Khử nhiễu trong miền không gian theo lựa chọn của người dùng."""
        if frame_bgr.size == 0:
            return frame_bgr

        method = cfg.denoise_method
        if method == "none":
            return frame_bgr

        k = int(cfg.denoise_kernel)
        if k < 3:
            k = 3
        if k % 2 == 0:
            k += 1

        if method == "gaussian":
            # Bộ lọc tuyến tính đẳng hướng (Gonzalez Eq. 3-45): tốt cho nhiễu Gauss
            return cv2.GaussianBlur(frame_bgr, (k, k), 0)
        if method == "median":
            # Bộ lọc thống kê thứ tự phi tuyến (Gonzalez Eq. 5-27): diệt nhiễu muối tiêu
            return cv2.medianBlur(frame_bgr, k)
        if method == "bilateral":
            # Bộ lọc song phương (Sandipan Dey Ch.4 tr.166): khử nhiễu nhưng giữ sắc nét cạnh
            # Giới hạn đường kính tối đa d<=9 để tránh bùng nổ độ phức tạp O(d^2) trên CPU
            d = min(k, 9)
            return cv2.bilateralFilter(frame_bgr, d=d, sigmaColor=50, sigmaSpace=50)
        return frame_bgr

    def compute_motion_gate(
        self,
        frame_bgr: np.ndarray,
        cfg: DIPConfig,
    ) -> tuple[np.ndarray, bool, float, float]:
        """Phát hiện chuyển động bằng Frame-Diff + Otsu + Hình thái học.

        Quy trình chuẩn giáo trình:
        1. Chuyển ảnh hiện tại sang mức xám.
        2. Trừ ảnh tuyệt đối với khung trước: d(x,y) = |I_t(x,y) - I_{t-1}(x,y)|.
        3. Làm mịn nhẹ 3x3 để giảm nhiễu vi mô.
        4. Kiểm tra ngưỡng sàn `motion_min_diff`: tránh Otsu ép tách nhiễu cảm biến
           nhỏ thành vùng chuyển động giả khi cảnh hoàn toàn đứng yên!
        5. Phân ngưỡng tự động Otsu cực đại hóa phương sai giữa 2 lớp σ_B^2(k).
        6. Hình thái học: Opening (co -> giãn) xóa đốm trắng lẻ, Closing (giãn -> co)
           lấp lỗ hổng bên trong bóng người đang chuyển động.
        """
        if frame_bgr.size == 0:
            return np.empty((0, 0), dtype=np.uint8), True, 0.0, 0.0

        curr_gray = (
            cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            if frame_bgr.ndim == 3
            else frame_bgr.copy()
        )

        with self._lock:
            prev_gray = self._prev_gray
            self._prev_gray = curr_gray

        if prev_gray is None or prev_gray.shape != curr_gray.shape:
            empty_mask = np.zeros_like(curr_gray)
            return empty_mask, True, 0.0, 0.0

        diff = cv2.absdiff(curr_gray, prev_gray)
        diff_smooth = cv2.GaussianBlur(diff, (3, 3), 0)

        _, max_val, _, _ = cv2.minMaxLoc(diff_smooth)
        if max_val < cfg.motion_min_diff:
            mask = np.zeros_like(curr_gray)
            otsu_thresh = 0.0
            motion_ratio = 0.0
        else:
            otsu_thresh, mask = cv2.threshold(
                diff_smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            mk = max(3, int(cfg.morph_kernel))
            if mk % 2 == 0:
                mk += 1
            kernel = _get_morph_kernel(mk)
            # Opening xóa nhiễu hạt nhỏ; Closing nối liền vùng đối tượng
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            motion_ratio = float(cv2.countNonZero(mask)) / float(mask.size)

        has_motion = (not cfg.motion_gate_enabled) or (motion_ratio >= cfg.motion_threshold)
        return mask, has_motion, motion_ratio, float(otsu_thresh)

    def process(self, frame_bgr: np.ndarray, cfg: DIPConfig) -> DIPResult:
        """Chạy toàn bộ pipeline tiền xử lý trên một khung hình BGR."""
        enhanced = self.enhance_color_space(frame_bgr, cfg)
        denoised = self.denoise(enhanced, cfg)

        # Chỉ tính Frame-Diff + Otsu + Hình thái học khi Motion Gate bật hoặc đang xem Motion Mask
        if cfg.motion_gate_enabled or cfg.view_mode == "motion_mask":
            mask, has_motion, motion_ratio, otsu_thresh = self.compute_motion_gate(denoised, cfg)
        else:
            self.reset()
            mask = np.empty((0, 0), dtype=np.uint8)
            has_motion = True
            motion_ratio = 0.0
            otsu_thresh = 0.0

        return DIPResult(
            processed_frame=denoised,
            motion_mask=mask,
            has_motion=has_motion,
            motion_ratio=motion_ratio,
            otsu_threshold=otsu_thresh,
        )
