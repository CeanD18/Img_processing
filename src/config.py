"""Cấu hình trung tâm cho toàn bộ hệ thống Virtual Fence.

Quản lý đồng bộ:
- Tham số tiền xử lý ảnh số (DIPPipeline) bám sát giáo trình.
- Tham số mô hình YOLOv8 + ByteTrack.
- Tham số nghiệp vụ đếm người (debounce) & cảnh báo vùng cấm (cooldown).
- Cấu hình vùng cấm / vạch đếm chuẩn hóa tọa độ [0.0 .. 1.0] (Mô hình Vector).
- Biến môi trường `.env` (Telegram Bot, nguồn mặc định, SQLite DB).
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Thư mục gốc dự án (`xla/`)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
SAMPLES_DIR = DATA_DIR / "samples"
EVIDENCE_DIR = DATA_DIR / "evidence"
REPORTS_DIR = DATA_DIR / "reports"
DEFAULT_ZONES_PATH = CONFIG_DIR / "zones.json"
DEFAULT_BYTETRACK_PATH = CONFIG_DIR / "bytetrack.yaml"
DEFAULT_DB_PATH = DATA_DIR / "security.db"

# Hằng số giới hạn cấu hình mô hình (đồng bộ giữa Backend & Web UI)
ALLOWED_MODELS: tuple[str, ...] = ("yolov8n.pt", "yolov8s.pt")
ALLOWED_IMGSZ: tuple[int, ...] = (320, 480, 640, 960)
MIN_CONF: float = 0.10
MAX_CONF: float = 0.90
DEFAULT_CONF: float = 0.25

# Nạp biến môi trường từ `.env` nếu tồn tại
load_dotenv(PROJECT_ROOT / ".env")


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _clamp01(value: Any, fallback: float = 0.0) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = fallback
    return max(0.0, min(1.0, v))


@dataclass
class DIPConfig:
    """Tham số pipeline xử lý ảnh số chuẩn giáo trình."""

    # Không gian màu tăng cường độ sáng: 'ycrcb' (kênh Y) hoặc 'hsv' (kênh V)
    # Tham chiếu: Sandipan Dey Ch.1 (tr.26-28), Gonzalez 4th Ch.6 & Ch.8 Eq.(8-60)
    color_space: str = "ycrcb"

    # Biến đổi Gamma (Power-Law): s = c * r^gamma
    # Tham chiếu: GT01 2.1.2, Sandipan Dey Ch.4 tr.136, Gonzalez Ch.3 Eq.(3-5)
    gamma_enabled: bool = False
    gamma: float = 1.0  # < 1 làm sáng vùng tối, > 1 làm tối / tăng tương phản vùng sáng

    # Cân bằng lược đồ cục bộ CLAHE (khắc phục hiệu ứng khối của local HE)
    # Tham chiếu: GT01 2.1.5, Sandipan Dey Ch.4 tr.147-151, Gonzalez Ch.3 Eq.(3-15, 3-28)
    clahe_enabled: bool = False
    clahe_clip_limit: float = 2.0
    clahe_tile_size: int = 8

    # Khử nhiễu không gian: 'none' | 'gaussian' | 'median' | 'bilateral'
    # Tham chiếu: GT01 1.1.2.3 & 2.2, Sandipan Dey Ch.4 tr.160-166, Gonzalez Ch.3 & Ch.5
    denoise_method: str = "none"
    denoise_kernel: int = 5  # Số lẻ >= 3

    # Motion Gate: Frame-Diff + Otsu + Hình thái học (Opening -> Closing)
    # Tham chiếu: GT01 2.1.6 & 2.3.1, Sandipan Dey Ch.1,6,8, Gonzalez Ch.9 & Ch.10
    motion_gate_enabled: bool = False
    motion_threshold: float = 0.008  # Tỷ lệ pixel chuyển động tối thiểu (0.8%)
    motion_min_diff: int = 15  # Ngưỡng sàn chống Otsu khuếch đại nhiễu ở cảnh đứng yên
    morph_kernel: int = 5  # Kích thước phần tử cấu trúc hình thái học (số lẻ >= 3)

    # Tham số hiển thị & hình học
    alpha_blend: float = 0.30  # Hòa trộn vùng cấm: f_out = (1-a)*f + a*w
    dp_epsilon_ratio: float = 0.008  # Tỷ lệ epsilon cho Douglas-Peucker theo chu vi
    view_mode: str = "result"  # 'result' | 'preprocessed' | 'original' | 'motion_mask'

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def sanitize(self) -> None:
        self.color_space = str(self.color_space).strip().lower()
        if self.color_space not in {"ycrcb", "hsv"}:
            self.color_space = "ycrcb"
        self.gamma = float(max(0.3, min(2.5, float(self.gamma))))
        self.clahe_clip_limit = float(max(0.5, min(8.0, float(self.clahe_clip_limit))))
        self.clahe_tile_size = int(max(2, min(16, int(self.clahe_tile_size))))
        self.denoise_method = str(self.denoise_method).strip().lower()
        if self.denoise_method not in {"none", "gaussian", "median", "bilateral"}:
            self.denoise_method = "none"
        k = int(max(3, min(15, int(self.denoise_kernel))))
        self.denoise_kernel = k if k % 2 == 1 else k + 1
        mk = int(max(3, min(15, int(self.morph_kernel))))
        self.morph_kernel = mk if mk % 2 == 1 else mk + 1
        self.motion_threshold = float(max(0.0005, min(0.5, float(self.motion_threshold))))
        self.motion_min_diff = int(max(1, min(100, int(self.motion_min_diff))))
        self.alpha_blend = float(max(0.05, min(0.85, float(self.alpha_blend))))
        self.dp_epsilon_ratio = float(max(0.0, min(0.08, float(self.dp_epsilon_ratio))))
        self.view_mode = str(self.view_mode).strip().lower()
        if self.view_mode not in {"result", "preprocessed", "original", "motion_mask"}:
            self.view_mode = "result"


def default_imgsz_for_device() -> int:
    """Tự chọn kích thước ảnh đầu vào cân bằng độ phủ & tốc độ (640 trên CUDA, 480 trên CPU)."""
    try:
        import torch

        return 640 if torch.cuda.is_available() else 480
    except Exception:
        return 480


@dataclass
class ModelConfig:
    """Tham số mô hình phát hiện người YOLOv8 + theo vết ByteTrack."""

    model_name: str = "yolov8n.pt"  # 'yolov8n.pt' hoặc 'yolov8s.pt'
    imgsz: int = field(default_factory=default_imgsz_for_device)  # 320 / 480 / 640 / 960
    conf: float = DEFAULT_CONF  # Ngưỡng tin cậy phát hiện người (mặc định 0.25)
    tracker_yaml: str = str(DEFAULT_BYTETRACK_PATH)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def sanitize(self) -> None:
        if self.model_name not in ALLOWED_MODELS:
            self.model_name = "yolov8n.pt"
        try:
            self.imgsz = int(self.imgsz)
        except (TypeError, ValueError):
            self.imgsz = default_imgsz_for_device()
        if self.imgsz not in ALLOWED_IMGSZ:
            self.imgsz = default_imgsz_for_device()
        try:
            conf_val = float(self.conf)
        except (TypeError, ValueError):
            conf_val = DEFAULT_CONF
        self.conf = round(max(MIN_CONF, min(MAX_CONF, conf_val)), 3)


@dataclass
class RuleConfig:
    """Quy tắc nghiệp vụ đếm người và chống spam cảnh báo."""

    line_debounce_sec: float = 1.5  # Chống đếm trùng khi đứng lắc lư trên vạch
    line_deadband_px: float = 4.0  # Vùng chết quanh vạch (pixel)
    alert_cooldown_sec: float = 10.0  # Chống spam theo cặp (track_id, zone_id)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def sanitize(self) -> None:
        self.line_debounce_sec = float(max(0.2, min(15.0, float(self.line_debounce_sec))))
        self.line_deadband_px = float(max(0.0, min(30.0, float(self.line_deadband_px))))
        self.alert_cooldown_sec = float(max(1.0, min(120.0, float(self.alert_cooldown_sec))))


@dataclass
class NotificationConfig:
    """Cấu hình cảnh báo âm thanh local & Telegram Bot."""

    local_audio_enabled: bool = field(
        default_factory=lambda: _parse_bool(os.getenv("LOCAL_AUDIO_ENABLED"), True)
    )
    browser_audio_enabled: bool = True
    telegram_enabled: bool = field(
        default_factory=lambda: _parse_bool(os.getenv("TELEGRAM_ENABLED"), False)
    )
    telegram_bot_token: str = field(
        default_factory=lambda: os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    )
    telegram_chat_id: str = field(
        default_factory=lambda: os.getenv("TELEGRAM_CHAT_ID", "").strip()
    )

    def to_public_dict(self) -> dict[str, Any]:
        """Trả về thông tin an toàn cho Web UI (không bao giờ lộ token gốc)."""
        return {
            "local_audio_enabled": self.local_audio_enabled,
            "browser_audio_enabled": self.browser_audio_enabled,
            "telegram_enabled": self.telegram_enabled,
            "telegram_chat_id": self.telegram_chat_id,
            "telegram_token_configured": bool(self.telegram_bot_token),
        }


@dataclass
class CountingLine:
    """Vạch đếm người ra/vào lưu theo tọa độ chuẩn hóa [0..1] (Mô hình Vector)."""

    enabled: bool = True
    p1: list[float] = field(default_factory=lambda: [0.1, 0.55])
    p2: list[float] = field(default_factory=lambda: [0.9, 0.55])
    invert_direction: bool = False
    label: str = "Vạch đếm chính"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CountingLine":
        raw_p1 = data.get("p1", [0.1, 0.55])
        raw_p2 = data.get("p2", [0.9, 0.55])
        p1 = [_clamp01(raw_p1[0], 0.1), _clamp01(raw_p1[1], 0.55)] if isinstance(raw_p1, (list, tuple)) and len(raw_p1) >= 2 else [0.1, 0.55]
        p2 = [_clamp01(raw_p2[0], 0.9), _clamp01(raw_p2[1], 0.55)] if isinstance(raw_p2, (list, tuple)) and len(raw_p2) >= 2 else [0.9, 0.55]
        return cls(
            enabled=bool(data.get("enabled", True)),
            p1=p1,
            p2=p2,
            invert_direction=bool(data.get("invert_direction", False)),
            label=str(data.get("label", "Vạch đếm chính")),
        )


@dataclass
class ZonePolygon:
    """Một vùng cấm đa giác (Virtual Fence) chuẩn hóa tọa độ [0..1]."""

    id: str
    name: str
    points: list[list[float]]
    enabled: bool = True
    color: list[int] = field(default_factory=lambda: [0, 0, 255])  # BGR

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ZonePolygon":
        pts: list[list[float]] = []
        for p in data.get("points", []):
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                pts.append([_clamp01(p[0]), _clamp01(p[1])])
        raw_color = data.get("color", [0, 0, 255])
        if isinstance(raw_color, (list, tuple)) and len(raw_color) >= 3:
            color = [max(0, min(255, int(c))) for c in raw_color[:3]]
        else:
            color = [0, 0, 255]
        return cls(
            id=str(data.get("id", "zone_1")),
            name=str(data.get("name", "Vùng cấm")),
            points=pts,
            enabled=bool(data.get("enabled", True)),
            color=color,
        )


@dataclass
class ZonesConfig:
    """Tập cấu hình vạch đếm + danh sách nhiều vùng cấm đa giác."""

    line: CountingLine = field(default_factory=CountingLine)
    zones: list[ZonePolygon] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "line": self.line.to_dict(),
            "zones": [z.to_dict() for z in self.zones],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ZonesConfig":
        raw_line = data.get("line", {})
        line = CountingLine.from_dict(raw_line if isinstance(raw_line, dict) else {})
        zones: list[ZonePolygon] = []
        for z in data.get("zones", []):
            if isinstance(z, dict):
                zp = ZonePolygon.from_dict(z)
                if len(zp.points) >= 3:
                    zones.append(zp)
        return cls(line=line, zones=zones)


def _default_zones_config() -> ZonesConfig:
    return ZonesConfig(
        line=CountingLine(),
        zones=[
            ZonePolygon(
                id="zone_1",
                name="Vùng cấm 1",
                points=[[0.62, 0.25], [0.94, 0.25], [0.94, 0.82], [0.62, 0.82]],
            )
        ],
    )


def load_zones(path: Path = DEFAULT_ZONES_PATH) -> ZonesConfig:
    """Đọc file `zones.json`; nếu chưa tồn tại hoặc hỏng định dạng thì trả về cấu hình mặc định."""
    if not path.exists():
        return _default_zones_config()
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return _default_zones_config()
        return ZonesConfig.from_dict(data)
    except (json.JSONDecodeError, OSError, ValueError) as exc:
        logger.warning("Không đọc được %s (%s), dùng cấu hình vùng mặc định.", path, exc)
        return _default_zones_config()


def save_zones(zones_cfg: ZonesConfig, path: Path = DEFAULT_ZONES_PATH) -> None:
    """Ghi nguyên tử (atomic write) cấu hình vùng xuống `zones.json`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(zones_cfg.to_dict(), ensure_ascii=False, indent=2)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
            tmp_file.write(payload)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


def get_default_source() -> str:
    return os.getenv("DEFAULT_SOURCE", str(SAMPLES_DIR / "people_demo.mp4"))


def get_db_path() -> Path:
    raw = os.getenv("DB_PATH", str(DEFAULT_DB_PATH))
    p = Path(raw)
    return p if p.is_absolute() else PROJECT_ROOT / p


def get_evidence_dir() -> Path:
    raw = os.getenv("EVIDENCE_DIR", str(EVIDENCE_DIR))
    p = Path(raw)
    return p if p.is_absolute() else PROJECT_ROOT / p
