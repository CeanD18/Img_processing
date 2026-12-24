# Hệ thống Đếm người ra/vào & Cảnh báo xâm nhập vùng cấm (Virtual Fence)

Đồ án môn **Xử lý ảnh** sử dụng **YOLOv8 + ByteTrack + OpenCV** kết hợp **Web Dashboard (`FastAPI` + `HTML5 Canvas`)** và chế độ chạy nhanh **OpenCV/CLI**.

Toàn bộ kỹ thuật tiền xử lý bám sát 3 giáo trình chuẩn trong NotebookLM:
- `01_Giao trinh xu ly anh.pdf`
- `02_Sandipan Dey - Hands-On Image Processing with Python` (2018)
- `03_Digital Image Processing 4th Edition` (Gonzalez & Woods)

Xem chi tiết ánh xạ tại [docs/anh_xa_giao_trinh.md](docs/anh_xa_giao_trinh.md) và bộ câu hỏi ôn vấn đáp tại [docs/cam_nang_van_dap.md](docs/cam_nang_van_dap.md).

---

## 1. Cài đặt môi trường

### Trên máy test hiện tại (CPU — Windows, Python 3.13)
```powershell
pip install "opencv-python>=4.9.0,<5.0.0"
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### Trên máy bảo vệ có GPU NVIDIA (CUDA)
Chỉ cần cài PyTorch bản CUDA (mã nguồn tự động nhận `cuda`, **không cần sửa code**):
```powershell
pip install "opencv-python>=4.9.0,<5.0.0"
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

> Lưu ý: Phải ghim `opencv-python<5.0.0` vì OpenCV 5.x đã gỡ `cv2.HOGDescriptor` dùng trong script thực nghiệm `HOG + SVM`.

---

## 2. Cấu hình Telegram Bot (tùy chọn)
Sao chép `.env.example` thành `.env`:
```powershell
Copy-Item .env.example .env
```
Điền `TELEGRAM_BOT_TOKEN` (lấy từ `@BotFather`), `TELEGRAM_CHAT_ID` và đặt `TELEGRAM_ENABLED=true`. Bạn cũng có thể bật/tắt hoặc nhập trực tiếp trên **Web Dashboard** và bấm **"Gửi tin nhắn test"** để kiểm tra.

---

## 3. Chuẩn bị video mẫu
```powershell
python scripts/create_sample_video.py
```
Tải video người đi bộ mẫu (`data/samples/people_demo.mp4` hoặc `vtest_demo.avi`) đồng thời tạo sẵn video mô phỏng offline `data/samples/synthetic_demo.mp4`.

---

## 4. Chạy ứng dụng

### Cách 1: Web Dashboard (`FastAPI` + `HTML5 Canvas`)
```powershell
uvicorn src.web.app:app --host 127.0.0.1 --port 8000
```
Mở trình duyệt tại: `http://127.0.0.1:8000`
- Vẽ trực tiếp **Vạch đếm (Line)** và nhiều **Vùng cấm đa giác (Polygon)** trên khung video MJPEG.
- Bật/tắt live pipeline xử lý ảnh: không gian màu `YCrCb`/`HSV`, `Gamma`, `CLAHE`, `Gaussian`/`Median`/`Bilateral`, `Motion Gate`, chế độ xem `Motion Mask`, thanh trượt `Alpha-blending` & `Douglas-Peucker`.
- Đổi nóng `yolov8n.pt` / `yolov8s.pt`, `imgsz`, `conf`.
- Xem lịch sử vi phạm SQLite, phóng to ảnh **full-frame** & **crop**, xuất **CSV** chuẩn tiếng Việt.

### Cách 2: Chế độ nhanh OpenCV / CLI
```powershell
python -m src.cli_app --source data/samples/people_demo.mp4
# Webcam:
python -m src.cli_app --source 0
# RTSP:
python -m src.cli_app --source rtsp://user:pass@ip:554/stream1
```
**Phím tắt trên cửa sổ OpenCV:** `g` (Gamma), `c` (CLAHE), `f` (xoay vòng bộ lọc), `m` (Motion Gate), `v` (chuyển chế độ xem), `r` (reset đếm), `q`/ESC (thoát).

---

## 5. Chạy thực nghiệm đối chứng `HOG + SVM` vs `YOLOv8`
```powershell
python scripts/benchmark_hog_vs_yolo.py --max-frames 60
```
Kết quả xuất vào `data/reports/`:
- `hog_vs_yolo_metrics.csv`
- `hog_vs_yolo_summary.md`
- `hog_vs_yolo_comparison.jpg`

---

## 6. Chạy kiểm thử tự động
```powershell
pytest tests/ -v
```
