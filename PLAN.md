# Kế hoạch triển khai — Hệ thống Đếm người ra/vào & Cảnh báo xâm nhập vùng cấm (Virtual Fence)

> Thư mục dự án: `D:\Workspaces\Study\EPU\Digital_Img_Processing\xla`
> Tài liệu gốc: NotebookLM `d659e228-a244-4bee-bbea-dae9ae3f3704` (*Giáo trình Xử lý ảnh*)
> Môi trường test local: Windows, Python 3.13.2, CPU Core i5-4300M (khi bảo vệ dùng GPU `cuda`).

## Trạng thái các bước

- [x] **Bước 1:** Khởi tạo cấu trúc thư mục, `PLAN.md`, `requirements.txt`, `.env.example`, `.gitignore` và cài `opencv-python<5.0.0`, `torch` (CPU), `ultralytics`, `lap`.
- [x] **Bước 2:** Tạo `config/bytetrack.yaml`, `config/zones.json`, `src/__init__.py`, `src/config.py`.
- [x] **Bước 3:** Cài đặt `src/dip_pipeline.py` (YCrCb/HSV, Gamma LUT, CLAHE, Gaussian/Median/Bilateral, Motion Gate Frame-Diff + Otsu + Morphology) và `src/geometry.py` (Douglas-Peucker, Ray Casting/pointPolygonTest, bottom-center, CCW line crossing).
- [x] **Bước 4:** Cài đặt `src/detector_tracker.py` (YOLOv8 + ByteTrack thuần PyTorch), `src/counter_fence.py` (debounce + multi-polygon + cooldown), `src/visualizer.py` (Alpha-blending + HUD), `src/storage.py` (SQLite + ảnh full/crop + CSV UTF-8 BOM), `src/notifier.py` (winsound + Telegram async queue/thread).
- [x] **Bước 5:** Cài đặt `src/video_engine.py`, `src/cli_app.py`, `src/web/app.py`, `src/web/static/{index.html,style.css,app.js}`.
- [x] **Bước 6:** Cài đặt `scripts/create_sample_video.py` và `scripts/benchmark_hog_vs_yolo.py`.
- [x] **Bước 7:** Viết bộ test `tests/` (`dip_pipeline`, `geometry`, `counter_fence`, `storage_notifier`, `web_api`) và tài liệu `docs/anh_xa_giao_trinh.md`, `docs/cam_nang_van_dap.md`, `README.md`.
- [x] **Bước 8:** Chạy kiểm thử end-to-end (`pytest` 17/17 PASS, tạo 2 video mẫu, benchmark HOG+SVM vs YOLOv8 60 khung, CLI headless YOLOv8n+ByteTrack 40 khung, Web server `uvicorn` HTTP 200).

## Ánh xạ kiến trúc cốt lõi

| Module | Vai trò | Ánh xạ giáo trình |
|---|---|---|
| `src/dip_pipeline.py` | Tiền xử lý & Motion Gate | `01` Ch.1-2; `02` Ch.1,4,6,8; `03` Ch.2,3,5,6,8,9,10 |
| `src/geometry.py` | Douglas-Peucker, Ray Casting, giao đoạn thẳng | `01` Ch.1,3 (ĐN 3.5),5 (5.1); `03` Ch.11 (11.2) |
| `src/detector_tracker.py` | YOLOv8 + ByteTrack thuần PyTorch | `02` Ch.10-11; `03` Ch.12 (12.5-12.6) |
| `src/counter_fence.py` | Đếm IN/OUT debounce + vùng cấm cooldown | Logic nghiệp vụ theo `track_id` |
| `src/visualizer.py` | Hòa trộn Alpha-blending + HUD | `02` Ch.1 (tr.32,45); `03` Ch.8 Eq.(8-68) |
| `src/storage.py` | SQLite + full/crop JPEG + CSV UTF-8 BOM | Lưu trữ bằng chứng |
| `src/notifier.py` | Âm thanh local + Telegram async queue | Cảnh báo thời gian thực không chặn luồng video |
| `scripts/benchmark_hog_vs_yolo.py` | Đối chứng HOG+SVM vs YOLOv8 | `02` Ch.7,9 (tr.260,356-359) vs Ch.10-11 |
