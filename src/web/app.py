"""FastAPI Server cung cấp Web Dashboard giám sát, MJPEG stream & REST API."""

from __future__ import annotations

import asyncio
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..config import SAMPLES_DIR, get_evidence_dir
from ..geometry import simplify_polygon_douglas_peucker
from ..video_engine import VideoProcessingEngine

STATIC_DIR = Path(__file__).resolve().parent / "static"
_ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov"}
_UPLOAD_CHUNK_BYTES = 1024 * 1024

# Khởi tạo engine dùng chung cho toàn ứng dụng Web
engine = VideoProcessingEngine()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    get_evidence_dir().mkdir(parents=True, exist_ok=True)
    yield
    engine.shutdown()


app = FastAPI(
    title="Hệ thống Đếm người ra/vào & Virtual Fence",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
evidence_dir = get_evidence_dir()
evidence_dir.mkdir(parents=True, exist_ok=True)
app.mount("/evidence", StaticFiles(directory=str(evidence_dir)), name="evidence")


class SourceStartPayload(BaseModel):
    source: str = Field(..., min_length=1)
    loop_file: bool = True


class DIPPayload(BaseModel):
    color_space: Optional[str] = None
    gamma_enabled: Optional[bool] = None
    gamma: Optional[float] = None
    clahe_enabled: Optional[bool] = None
    clahe_clip_limit: Optional[float] = None
    clahe_tile_size: Optional[int] = None
    denoise_method: Optional[str] = None
    denoise_kernel: Optional[int] = None
    motion_gate_enabled: Optional[bool] = None
    motion_threshold: Optional[float] = None
    motion_min_diff: Optional[int] = None
    morph_kernel: Optional[int] = None
    alpha_blend: Optional[float] = None
    dp_epsilon_ratio: Optional[float] = None
    view_mode: Optional[str] = None


class ModelPayload(BaseModel):
    model_name: Optional[str] = None
    imgsz: Optional[int] = None
    conf: Optional[float] = None


class RulesPayload(BaseModel):
    line_debounce_sec: Optional[float] = None
    line_deadband_px: Optional[float] = None
    alert_cooldown_sec: Optional[float] = None


class NotificationsPayload(BaseModel):
    local_audio_enabled: Optional[bool] = None
    browser_audio_enabled: Optional[bool] = None
    telegram_enabled: Optional[bool] = None
    telegram_bot_token: Optional[str] = None
    telegram_chat_id: Optional[str] = None


def _list_sample_videos() -> list[dict[str, str]]:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(
        (
            p
            for p in SAMPLES_DIR.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in _ALLOWED_VIDEO_EXTS
        ),
        key=lambda p: p.name.lower(),
    )
    return [{"name": p.name, "path": str(p)} for p in files]


def _sanitize_upload_filename(raw_name: str) -> str:
    base = Path(raw_name).name
    stem = re.sub(r"[^\w.-]", "_", Path(base).stem, flags=re.UNICODE).strip("._")
    suffix = Path(base).suffix.lower()
    return f"{stem or 'video'}{suffix}"


async def _mjpeg_generator(request: Request) -> AsyncGenerator[bytes, None]:
    """Chỉ đẩy khung hình JPEG khi có khung MỚI (theo seq) kèm Content-Length để trình duyệt giải mã mượt."""
    last_seq = -1
    try:
        while True:
            if await request.is_disconnected():
                break
            seq, frame_bytes = await asyncio.to_thread(engine.wait_for_frame, last_seq, 0.5)
            if await request.is_disconnected():
                break
            if frame_bytes and seq != last_seq:
                last_seq = seq
                header = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(frame_bytes)}\r\n\r\n".encode("ascii")
                )
                yield header + frame_bytes + b"\r\n"
    except (asyncio.CancelledError, GeneratorExit):
        return


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(
        str(STATIC_DIR / "index.html"),
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/video_feed")
def video_feed(request: Request) -> StreamingResponse:
    return StreamingResponse(
        _mjpeg_generator(request),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/state")
def get_state() -> dict[str, Any]:
    state = engine.get_state()
    state["samples"] = _list_sample_videos()
    return state


@app.post("/api/source/start")
def start_source(payload: SourceStartPayload) -> dict[str, Any]:
    src = payload.source.strip()
    if not src:
        raise HTTPException(status_code=400, detail="Nguồn video không hợp lệ.")
    engine.start(source_raw=src, loop_file=payload.loop_file)
    return {"ok": True, "source": src}


@app.post("/api/source/stop")
def stop_source() -> dict[str, Any]:
    engine.stop()
    return {"ok": True}


@app.post("/api/source/upload")
async def upload_video(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Thiếu tên tệp tải lên.")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in _ALLOWED_VIDEO_EXTS:
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ tệp video .mp4, .avi, .mkv, .mov.")

    safe_name = _sanitize_upload_filename(file.filename)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    dst = SAMPLES_DIR / safe_name
    tmp_dst = SAMPLES_DIR / f".{safe_name}.uploading"

    try:
        with tmp_dst.open("wb") as out_f:
            while True:
                chunk = await file.read(_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                await asyncio.to_thread(out_f.write, chunk)
        os.replace(tmp_dst, dst)
    except Exception as exc:
        if tmp_dst.exists():
            tmp_dst.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Lỗi lưu tệp video: {exc}") from exc
    finally:
        await file.close()

    return {"ok": True, "name": safe_name, "path": str(dst), "samples": _list_sample_videos()}


@app.post("/api/counts/reset")
def reset_counts() -> dict[str, Any]:
    engine.reset_counts()
    return {"ok": True}


@app.post("/api/config/dip")
def update_dip(payload: DIPPayload) -> dict[str, Any]:
    return {"ok": True, "dip": engine.update_dip(payload.model_dump(exclude_none=True))}


@app.post("/api/config/model")
def update_model(payload: ModelPayload) -> dict[str, Any]:
    return {"ok": True, "model": engine.update_model(payload.model_dump(exclude_none=True))}


@app.post("/api/config/rules")
def update_rules(payload: RulesPayload) -> dict[str, Any]:
    return {"ok": True, "rules": engine.update_rules(payload.model_dump(exclude_none=True))}


@app.get("/api/zones")
def get_zones() -> dict[str, Any]:
    return engine.get_state()["zones"]


@app.post("/api/zones")
def save_zones_api(payload: dict[str, Any]) -> dict[str, Any]:
    if "line" in payload and not isinstance(payload["line"], dict):
        raise HTTPException(status_code=400, detail="Trường 'line' phải là đối tượng JSON.")
    if "zones" in payload and not isinstance(payload["zones"], list):
        raise HTTPException(status_code=400, detail="Trường 'zones' phải là danh sách.")
    try:
        saved = engine.update_zones(payload)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
        raise HTTPException(status_code=400, detail=f"Dữ liệu vùng cấm không hợp lệ: {exc}") from exc

    eps = engine.dip_cfg.dp_epsilon_ratio
    dp_stats = []
    for z in saved.get("zones", []):
        pts = z.get("points") or []
        if len(pts) < 3:
            continue
        pts_px = np.array([[p[0] * 1000.0, p[1] * 1000.0] for p in pts], dtype=np.int32)
        _simp, raw_n, simp_n = simplify_polygon_douglas_peucker(pts_px, eps)
        dp_stats.append({"id": z["id"], "name": z["name"], "raw": raw_n, "simplified": simp_n})
    return {"ok": True, "zones": saved, "dp_stats": dp_stats}


@app.get("/api/events")
def list_events(limit: int = 50) -> dict[str, Any]:
    safe_limit = max(1, min(500, int(limit)))
    return {"events": engine.storage.list_intrusions(limit=safe_limit)}


@app.get("/api/events/export")
def export_events_csv() -> Response:
    csv_text = engine.storage.export_intrusions_csv()
    return Response(
        content=csv_text.encode("utf-8"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="lich_su_vi_pham.csv"'},
    )


@app.post("/api/config/notifications")
def update_notifications(payload: NotificationsPayload) -> dict[str, Any]:
    pub = engine.update_notifications(payload.model_dump(exclude_none=True))
    return {"ok": True, "notifications": pub}


@app.post("/api/telegram/test")
def test_telegram() -> dict[str, Any]:
    return engine.notifier.send_test_message()
