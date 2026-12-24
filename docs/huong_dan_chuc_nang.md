# Giải thích Chức năng Giao diện & Phím tắt — Virtual Fence

> Tài liệu giải thích chi tiết từng nút bấm, thông số, tab điều khiển trên **Web Dashboard** và các phím tắt ở chế độ **OpenCV/CLI** (tách riêng khỏi giao diện để màn hình vận hành gọn gàng, sạch mắt).

---

## 1. Thanh chỉ số trên cùng (Topbar)

| Thành phần | Ý nghĩa |
| :--- | :--- |
| **Chấm tròn cạnh `VIRTUAL FENCE`** | Đèn trạng thái: màu **xám** là đang dừng/sẵn sàng, màu **xanh lá nhấp nháy** là luồng video đang chạy. |
| **Vào** | Tổng số lượt người đi qua vạch đếm theo chiều `IN`. |
| **Ra** | Tổng số lượt người đi qua vạch đếm theo chiều `OUT`. |
| **Xâm nhập** | Số người **đang** đứng trong vùng cấm ở khung hình hiện tại (viền chuyển đỏ khi `> 0`). |
| **FPS** | Tốc độ xử lý trung bình (khung hình/giây) của toàn pipeline. |
| **Thiết bị** | Phần cứng chạy YOLOv8 (`CPU` trên máy test hoặc `CUDA (<tên GPU>)` trên máy bảo vệ). |

---

## 2. Thanh công cụ vẽ trực tiếp trên khung Video (Canvas)

| Nút / Ô nhập | Chức năng |
| :--- | :--- |
| **Xem** | Tắt chế độ vẽ, trở về xem trực tiếp. |
| **Vạch đếm** | Chế độ vẽ đường ranh giới đếm người: bấm **2 điểm** trên video để tạo vạch mới. Tọa độ tự chuẩn hóa `[0.0 .. 1.0]` nên đổi độ phân giải video không bị lệch vạch. |
| **Vùng cấm** | Chế độ vẽ đa giác vùng cấm (Virtual Fence): bấm chọn từ **3 đỉnh trở lên**, có đường nét đứt xem trước bám theo chuột. Kết thúc bằng **double-click** hoặc bấm nút **Hoàn tất**. Có thể tạo nhiều vùng cấm cùng lúc. |
| **Đảo chiều** | Đổi ngược chiều mũi tên quy ước `IN` ↔ `OUT` vuông góc với vạch đếm. |
| **Tên vùng** | Đặt tên cho vùng cấm sắp vẽ (ví dụ: `Kho hàng`, `Cửa sau`). Để trống sẽ tự đặt `Vùng cấm 1, 2...`. |
| **Hoàn tất** | Chốt đa giác đang vẽ, tự áp dụng rút gọn `Douglas-Peucker` và lưu vào `config/zones.json`. |
| **Hủy** (hoặc phím `Esc`) | Hủy thao tác vẽ hiện tại (hoặc đóng cửa sổ xem ảnh phóng to). |
| **Danh sách vùng & `×`** | Mỗi thẻ là một vùng cấm đang bật; bấm `×` để xóa riêng vùng đó, hoặc bấm **Xóa tất cả** để xóa toàn bộ. |

---

## 3. Các Tab điều khiển bên phải

### Tab 1: **Nguồn**
- **Loại nguồn:** Chọn giữa `File` (MP4/AVI/MKV/MOV), `Webcam` (camera gắn máy), hoặc `RTSP` (camera IP).
- **Video / Tải lên:** Chọn nhanh video mẫu trong `data/samples/` hoặc tải video mới từ máy tính lên.
- **Index (Webcam):** Thường là `0` cho webcam mặc định, `1` cho camera rời.
- **URL (RTSP):** Đường dẫn luồng camera IP dạng `rtsp://user:pass@ip:554/stream1`.
- **Bắt đầu / Dừng / Reset:** Khởi động xử lý, dừng xử lý, hoặc đặt lại bộ đếm `Vào`/`Ra` và bộ nhớ chống đếm trùng về `0`.

> Lưu ý: Với **Webcam / RTSP**, hệ thống dùng luồng nền xả buffer (`_LatestFrameGrabber`) để luôn lấy khung hình mới nhất, tránh bị trễ hình.

### Tab 2: **Mô hình**
- **Phiên bản:**
  - `yolov8n`: Nhẹ, nhanh nhất (khuyên dùng cho máy CPU hoặc demo mượt).
  - `yolov8s`: Chính xác hơn một chút, nặng hơn (khuyên dùng khi chạy máy bảo vệ có GPU CUDA).
- **imgsz:** Kích thước ảnh đưa vào YOLOv8 (`320` mặc định tối ưu trên CPU; `480` cân bằng; `640` mặc định nét nhất trên GPU CUDA).
- **conf:** Ngưỡng tin cậy phát hiện người (`0.15 .. 0.85`). Tăng lên nếu báo nhầm vật thể khác thành người; giảm xuống nếu bỏ sót người ở xa.
- **Debounce (s):** Thời gian tối thiểu (giây) giữa 2 lần đếm liên tiếp cho cùng một `track_id` — chống đếm trùng khi người đứng lắc lư sát vạch.
- **Cooldown (s):** Thời gian chờ (giây) trước khi tạo sự kiện lưu DB / chụp ảnh / phát chuông / gửi Telegram mới cho cùng cặp `(track_id, zone_id)` — chống spam cảnh báo. (Vùng cấm trên màn hình vẫn báo đỏ liên tục suốt thời gian có người bên trong.)

### Tab 3: **Xử lý ảnh** (Bật/tắt trực tiếp khi đang chạy)
- **Chế độ xem:**
  - `Kết quả`: Ảnh đã tiền xử lý + vùng cấm `Alpha-blending` + khung nhận dạng + `ID` + quỹ đạo + chấm neo chân người.
  - `Tiền xử lý`: Chỉ xem ảnh sau tăng sáng/CLAHE/khử nhiễu để so sánh trực quan chất lượng đầu vào.
  - `Motion Mask`: Xem mặt nạ nhị phân chuyển động từ `Frame-Diff + Otsu + Opening/Closing`.
  - `Ảnh gốc`: Khung hình gốc chưa qua xử lý ảnh.
- **Không gian màu:** Chọn `YCrCb` (chỉ chỉnh kênh độ chói `Y`) hoặc `HSV` (chỉ chỉnh kênh độ sáng `V`) để tăng sáng/tương phản mà không làm lệch màu gốc.
- **Khử nhiễu:**
  - `Tắt`: Giữ nguyên tốc độ tối đa.
  - `Gaussian`: Làm mượt nhiễu Gauss trước khi tách chuyển động.
  - `Median`: Khử tốt nhiễu muối tiêu (nhiễu hạt trắng/đen).
  - `Bilateral`: Khử nhiễu nhưng giữ sắc nét cạnh đối tượng (tốn CPU hơn).
- **Gamma & Hệ số:** Biến đổi hàm mũ $s = 255(r/255)^\gamma$ qua bảng tra cứu `LUT` có cache. Kéo `< 1.0` để làm sáng cảnh tối; `> 1.0` để giảm chói.
- **CLAHE & Clip Limit:** Cân bằng lược đồ cục bộ thích nghi (chia lưới `8×8`, giới hạn độ dốc `clip_limit` tránh khuếch đại nhiễu).
- **Motion Gate & Ngưỡng Motion:** Khi bật, hệ thống dùng `Frame-Diff + Otsu` (kèm ngưỡng sàn `15` chống nhiễu cảnh tĩnh) + hình thái học `Opening -> Closing`. Nếu tỷ lệ pixel chuyển động thấp hơn ngưỡng, hệ thống chuyển trạng thái `STANDBY` và tạm bỏ qua bước chạy `YOLOv8` để tiết kiệm tài nguyên.
- **Alpha:** Độ đậm/nhạt của lớp phủ bán trong suốt lên vùng cấm (`f_out = (1 - α)f + αw`).
- **Douglas-Peucker:** Tỷ lệ $\varepsilon / \text{chu vi}$ dùng để rút gọn số đỉnh thừa của đa giác vùng cấm (`0` là chỉ bỏ điểm thẳng hàng; càng lớn càng rút gọn mạnh).
- **Thanh trạng thái cuối tab:** Hiển thị `<MOTION/STANDBY/IDLE> · <tỷ lệ chuyển động %> · Otsu <ngưỡng tự động>`.

### Tab 4: **Cảnh báo**
- **Âm thanh máy:** Phát tiếng bíp qua loa máy tính (`winsound` trên luồng nền Windows).
- **Âm thanh Web:** Phát tiếng bíp nhẹ trực tiếp trên trình duyệt (Web Audio API) mỗi khi có vi phạm mới.
- **Telegram:** Bật/tắt gửi ảnh cảnh báo kèm thông tin vi phạm qua Telegram Bot (chạy luồng nền `queue + thread`, không làm khựng video).
- **Bot Token / Chat ID:** Nhập trực tiếp tại đây (nếu đã khai báo trong `.env` thì để trống ô Token để giữ nguyên token cũ; API không bao giờ trả ngược token gốc về trình duyệt).
- **Lưu / Gửi test:** Lưu cấu hình đang chỉnh và gửi tin nhắn kiểm tra kết nối tới Bot Telegram.

---

## 4. Bảng Lịch sử vi phạm & Bằng chứng
- Tự động cập nhật **ngay khi có vi phạm mới** (không tải lại liên tục gây giật).
- Lưu vào cơ sở dữ liệu SQLite (`data/security.db`).
- Bấm vào ảnh **Toàn cảnh** (full-frame đã chú thích) hoặc **Crop** (ảnh cắt riêng người vi phạm) để mở phóng to; bấm `Đóng`, nền tối hoặc `Esc` để tắt.
- Nút **Xuất CSV** tải file `lich_su_vi_pham.csv` (mã hóa `UTF-8 BOM` mở chuẩn tiếng Việt trên Excel).

---

## 5. Phím tắt ở chế độ OpenCV / CLI

Chạy: `python -m src.cli_app --source data/samples/people_demo.mp4`

| Phím | Chức năng |
| :---: | :--- |
| `g` | Bật / tắt biến đổi Gamma (`gamma = 0.7`) |
| `c` | Bật / tắt CLAHE |
| `f` | Xoay vòng bộ lọc khử nhiễu (`none → gaussian → median → bilateral`) |
| `m` | Bật / tắt Motion Gate |
| `v` | Chuyển chế độ xem (`result → preprocessed → motion_mask → original`) |
| `r` | Reset bộ đếm `IN` / `OUT` |
| `q` hoặc `Esc` | Thoát chương trình |
