# Bộ Cẩm nang Câu hỏi & Trả lời Ôn Vấn đáp Đồ án Xử lý ảnh

> Đề tài: **Hệ thống Đếm người ra/vào & Cảnh báo xâm nhập vùng cấm (Virtual Fence)**
> Gồm **26 câu hỏi trọng tâm** chia thành 5 nhóm để học nhanh và trả lời tự tin trước hội đồng.

---

## Nhóm 1: Tiền xử lý & Xử lý ảnh cổ điển

**Câu 1. Tại sao em chuyển sang `YCrCb`/`HSV` để chạy Gamma và CLAHE thay vì áp trực tiếp lên 3 kênh `R, G, B`?**
- Vì trong không gian `RGB`, thông tin màu và độ sáng trộn lẫn ở cả 3 kênh. Nếu tăng sáng/kéo histogram độc lập từng kênh R, G, B sẽ làm lệch tỷ lệ màu gốc (ám màu, biến dạng ảnh). Tách sang `YCrCb` (kênh `Y` là độ chói) hoặc `HSV` (kênh `V` là độ sáng) cho phép **chỉ xử lý kênh sáng** và giữ nguyên sắc độ (`Cr, Cb` hoặc `H, S`).

**Câu 2. Biến đổi Gamma (Power-Law) hoạt động thế nào và sao em dùng bảng tra cứu `LUT`?**
- Theo Gonzalez Eq. (3-5): $s = 255 \cdot (r / 255)^\gamma$. Khi $\gamma < 1$, đường cong uốn lên giúp kéo sáng chi tiết vùng tối (camera thiếu sáng/ngược sáng); khi $\gamma > 1$, đường cong uốn xuống giúp giảm chói vùng sáng.
- Do ảnh 8-bit chỉ có đúng 256 giá trị mức xám `[0..255]`, em tính trước 256 giá trị đầu ra vào mảng `LUT` và ánh xạ bằng `cv2.LUT` để tránh gọi phép lũy thừa lặp lại hàng trăm nghìn lần trên mỗi khung hình.

**Câu 3. `CLAHE` khác gì `Histogram Equalization` toàn cục học trong giáo trình?**
- Cân bằng toàn cục (GT01 2.1.5, Gonzalez Eq. 3-15) dùng một hàm ánh xạ duy nhất cho cả ảnh nên khi ảnh có vùng rất sáng và vùng rất tối cùng lúc, vùng này bị cháy còn vùng kia vẫn tối.
- `CLAHE` chia ảnh thành các ô lưới nhỏ (`8×8`), cân bằng cục bộ từng ô, giới hạn độ dốc đỉnh histogram (`clip_limit`) để không khuếch đại nhiễu, và nội suy song tuyến giữa các ô để triệt tiêu hiệu ứng đường viền khối (*blocky effect*).

**Câu 4. Khi nào nên chọn lọc `Gaussian`, khi nào chọn `Median`, khi nào chọn `Bilateral`?**
- `Gaussian` (lọc tuyến tính): làm mượt tốt nhiễu cộng Gauss, tính nhanh, nhưng hơi làm mờ biên cạnh.
- `Median` (lọc thống kê thứ tự phi tuyến): diệt nhiễu xung (muối tiêu) tốt nhất vì lấy giá trị trung vị loại bỏ hẳn điểm cực trị 0 hoặc 255.
- `Bilateral`: dùng cả trọng số không gian lẫn trọng số chênh lệch cường độ sáng nên vừa làm mịn nhiễu vùng phẳng vừa **bảo toàn cạnh sắc nét** (đổi lại tính toán nặng hơn hai bộ lọc kia).

**Câu 5. Bản chất của phân ngưỡng tự động `Otsu` là gì?**
- `Otsu` (Gonzalez Eq. 10-62) tự động duyệt qua tất cả ngưỡng $k \in [0..255]$ trên lược đồ xám và chọn ngưỡng $k^*$ làm **cực đại hóa phương sai giữa hai lớp** nền/đối tượng $\sigma_B^2(k)$, tương đương cực tiểu hóa phương sai nội lớp. Nhờ đó không phải gán cứng ngưỡng thủ công khi ánh sáng thay đổi.

**Câu 6. Tại sao trong `Motion Gate` em phải thêm `motion_min_diff = 15` trước khi gọi `Otsu`?**
- Vì `Otsu` *luôn* tìm cách tách histogram thành 2 lớp dù ảnh gần như đồng nhất. Khi camera quay cảnh hoàn toàn đứng yên chỉ có nhiễu cảm biến `±2` mức xám, `Otsu` sẽ chọn ngưỡng `= 1` và biến toàn bộ nhiễu thành vùng chuyển động giả. Thêm ngưỡng sàn `motion_min_diff` giúp dập ngay cảnh tĩnh trước khi chạy `Otsu`.

**Câu 7. Tại sao em dùng `Opening` rồi mới đến `Closing` trong `Motion Gate`?**
- `Opening` (Co $\to$ Giãn, $X \circ B = (X \ominus B) \oplus B$): loại bỏ các hạt nhiễu trắng nhỏ lẻ xuất hiện trên nền sau khi phân ngưỡng.
- `Closing` (Giãn $\to$ Co, $X \bullet B = (X \oplus B) \ominus B$): nối liền các mảnh rời và lấp lỗ trống đen bên trong bóng người đang chuyển động.

**Câu 8. `Alpha-blending` được cài đặt theo công thức nào?**
- Theo Gonzalez Eq. (8-68) và Sandipan Dey Ch. 1: $f_{out} = (1 - \alpha) f + \alpha w$ (`cv2.addWeighted`), trong đó $f$ là khung hình gốc, $w$ là lớp phủ màu vùng cấm và $\alpha \in (0, 1)$ chỉnh độ trong suốt (mặc định `0.30`).

---

## Nhóm 2: Toán hình học, Rút gọn đa giác & Ray Casting

**Câu 9. Thuật toán `Douglas-Peucker` (GT01 Mục 5.1) hoạt động ra sao?**
- Nối điểm đầu và điểm cuối của đường cong thành đoạn thẳng, tìm điểm ở giữa có khoảng cách vuông góc lớn nhất ($d_{max}$). Nếu $d_{max} < \varepsilon$ thì loại bỏ toàn bộ điểm trung gian; nếu $d_{max} \ge \varepsilon$ thì giữ lại điểm đó và đệ quy chia đôi cho hai nửa còn lại. Trong code em dùng `cv2.approxPolyDP` với $\varepsilon = \text{epsilon\_ratio} \times \text{chu\_vi}$.

**Câu 10. Điều gì xảy ra nếu `epsilon_ratio = 0` hoặc quá lớn?**
- Khi `epsilon_ratio = 0`: chỉ loại bỏ các điểm trung gian thẳng hàng tuyệt đối, giữ nguyên mọi góc nhỏ.
- Khi `epsilon_ratio` quá lớn: đa giác bị rút gọn quá mức, làm biến dạng vùng cấm gốc và có thể gây cảnh báo sai/bỏ sót.

**Câu 11. Tại sao em lấy điểm neo chân người (`bottom-center`) thay vì tâm bounding box?**
- Vì camera giám sát thường đặt chéo từ trên xuống (phối cảnh 3D chiếu lên ảnh 2D). Nếu lấy tâm box hoặc phần đầu, có thể đầu người đã lọt vào hình đa giác trên ảnh nhưng hai chân vẫn đang đứng ngoài ranh giới thực. Điểm `bottom-center` $\left(\frac{x_1+x_2}{2}, y_2\right)$ xấp xỉ vị trí bàn chân tiếp xúc mặt sàn nên chính xác nhất.

**Câu 12. Nguyên lý kiểm tra điểm nằm trong vùng cấm đa giác là gì?**
- Áp dụng **Định nghĩa 3.5** (*GT01 Chương 3* — Ray Casting): từ điểm kiểm tra $P$, kẻ một tia vô hạn; nếu tia cắt chu tuyến đa giác $C$ tại **số lẻ lần** thì $P$ nằm trong vùng cấm (`in(P, C)`), số chẵn lần thì ở ngoài. Code sử dụng `cv2.pointPolygonTest(poly, foot_pt, False) >= 0` hỗ trợ cả đa giác lồi lẫn đa giác lõm.

**Câu 13. Làm sao xác định chính xác chiều đi `IN` / `OUT` qua vạch đếm?**
- Em kết hợp 2 điều kiện: (1) kiểm tra **giao cắt thực sự** giữa đoạn di chuyển $(P_{t-1}, P_t)$ và đoạn vạch đếm $(A, B)$ bằng hàm định hướng (CCW), tránh đếm nhầm khi người đi ngang qua phần kéo dài vô hạn ngoài vạch; (2) xét dấu tích có hướng $d = \frac{(B - A) \times (P - A)}{\|B - A\|}$ đổi dấu từ âm sang dương là `IN`, dương sang âm là `OUT` (có nút đảo chiều trực tiếp trên Web).

**Câu 14. Tại sao tọa độ vạch đếm và vùng cấm phải lưu chuẩn hóa `[0.0 .. 1.0]`?**
- Biểu diễn Vector chuẩn hóa giúp vùng cấm độc lập với độ phân giải video. Khi người dùng vẽ trên khung hình Web nhỏ hay chuyển sang camera Full HD `1920×1080`, chỉ cần nhân ngược lại với `(width - 1, height - 1)` là vùng cấm luôn khớp đúng vị trí.

---

## Nhóm 3: Nhận dạng (`HOG+SVM` vs `YOLOv8`) & Theo vết (`ByteTrack`)

**Câu 15. `HOG + SVM` (Chương 9 GT02) phát hiện người như thế nào?**
- Tính vector độ lớn & hướng gradient trên ảnh chia thành các ô nhỏ (`cell`), lập lược đồ hướng gradient (`HOG`) và chuẩn hóa theo khối (`block`), rồi dùng bộ phân loại tuyến tính `SVM` trượt cửa sổ `64×128` qua nhiều mức thu phóng (scale pyramid) kèm `Non-Max Suppression (NMS)` để loại hộp trùng.

**Câu 16. Vì sao `YOLOv8` vượt trội hơn `HOG + SVM` trong thực nghiệm đối chứng?**
- `HOG + SVM` dùng đặc trưng thủ công cố định nên dễ bỏ sót khi người bị che khuất một phần, góc quay chéo hoặc tư thế cúi/ngồi, đồng thời phải quét cửa sổ trượt nhiều tỷ lệ rất chậm. `YOLOv8` là mạng CNN *anchor-free* tự học đặc trưng phân cấp từ dữ liệu lớn, phát hiện toàn ảnh trong một lần lan truyền xuôi nên chính xác và ổn định hơn hẳn (đặc biệt rất nhanh khi chạy trên GPU CUDA).

**Câu 17. Tại sao em dùng `classes=[0]` khi gọi `YOLOv8`?**
- Vì mô hình `yolov8n/s.pt` huấn luyện trên tập dữ liệu COCO gồm 80 lớp vật thể. Lớp `0` chính là `person` (người), lọc riêng lớp này giúp loại bỏ nhiễu từ xe cộ, túi xách, ghế…

**Câu 18. Điểm khác biệt cốt lõi của `ByteTrack` so với `SORT` là gì?**
- `SORT` vứt bỏ ngay các bounding box có độ tin cậy thấp (`conf < 0.5`), dẫn đến đứt gãy ID khi người bị che khuất một phần hoặc mờ chuyển động.
- `ByteTrack` thực hiện **liên kết 2 giai đoạn**: Giai đoạn 1 ghép các box điểm cao (`>= track_high_thresh`) với track hiện tại; Giai đoạn 2 **giữ lại các box điểm thấp** (`track_low_thresh .. track_high_thresh`) để ghép nốt với các track còn chưa có cặp. Nhờ đó giảm mạnh hiện tượng mất dấu và đổi ID.

**Câu 19. Ý nghĩa của tham số `track_buffer = 30` trong `config/bytetrack.yaml`?**
- Là số khung hình giữ lại trạng thái dự đoán Kalman khi đối tượng tạm biến mất (bị che khuất). Ở tốc độ 25–30 FPS, `track_buffer = 30` tương đương khoảng 1 giây chờ người xuất hiện lại mà không cấp ID mới.

**Câu 20. Tại sao em dùng bản PyTorch thuần mà không chuyển sang ONNX/OpenVINO?**
- Theo định hướng của đồ án, ưu tiên giữ mã nguồn sạch, dễ đọc, chạy trực tiếp bằng PyTorch (`cuda` trên máy bảo vệ có GPU, `cpu` trên máy test) để dễ hiểu bản chất thuật toán, dễ bảo trì và đổi nóng `yolov8n`/`yolov8s` ngay trên giao diện.

---

## Nhóm 4: Kiến trúc hệ thống & Xử lý thực tế

**Câu 21. Hệ thống chống đếm trùng (double counting) khi người đứng lắc lư trên vạch như thế nào?**
- Kết hợp 2 lớp bảo vệ: (1) **Vùng chết (`line_deadband_px`)** bỏ qua các dao động nhỏ sát vạch; (2) **Debounce theo `track_id` (`line_debounce_sec = 1.5s`)** đảm bảo một người sau khi đã đếm sẽ không bị cộng lại ngay lập tức nếu bước lùi hoặc rung bounding box.

**Câu 22. Hệ thống chống spam cảnh báo vùng cấm bằng cách nào?**
- Dùng **cooldown theo cặp `(track_id, zone_id)`** (mặc định `10s`): một người đứng lì trong vùng cấm chỉ kích hoạt lưu SQLite, lưu ảnh, phát loa và gửi Telegram **1 lần mỗi 10 giây**; trong khi khung cảnh báo đỏ trên màn hình vẫn hiển thị liên tục suốt thời gian vi phạm. Nếu người đó bước sang một vùng cấm khác (`zone_id` mới), hệ thống cảnh báo ngay lập tức.

**Câu 23. Tại sao gửi ảnh Telegram phải tách sang luồng nền `queue.Queue` + `daemon thread`?**
- Vì gọi HTTP API `sendPhoto` qua Internet có thể mất 0.5–5 giây (hoặc bị lỗi mạng). Nếu gọi đồng bộ ngay trong vòng lặp xử lý khung hình, toàn bộ luồng video MJPEG sẽ đứng hình. Dùng `queue.Queue` + luồng nền giúp vòng lặp chính chỉ tốn micro-giây đẩy tác vụ vào hàng đợi rồi xử lý khung hình tiếp theo ngay.

**Câu 24. Tại sao khi xuất file CSV lại thêm ký tự `\ufeff` (UTF-8 BOM)?**
- Để Microsoft Excel trên Windows tự động nhận diện đúng bảng mã UTF-8, hiển thị chuẩn tiếng Việt có dấu (như *"Thời gian"*, *"Tên vùng cấm"*, *"Đã gửi Telegram"*) mà không bị lỗi font.

---

## Nhóm 5: Câu hỏi bẫy & Hạn chế của hệ thống

**Câu 25. Nếu giảng viên hỏi: "Hệ thống của em có điểm yếu gì trong thực tế?"**
- Trả lời thẳng thắn, khoa học 4 điểm:
  1. **Camera bị rung lắc/gió thổi:** `Frame-Diff` trong `Motion Gate` dễ báo chuyển động nền giả (hướng khắc phục: tắt Motion Gate hoặc dùng nền thích nghi `MOG2`/`KNN`).
  2. **Ban đêm quá tối hoặc sương mù:** `Gamma`/`CLAHE` cải thiện đáng kể nhưng nếu nhiễu cảm biến quá cao vẫn giảm độ tin cậy của `YOLOv8` (hướng khắc phục: camera hồng ngoại hoặc fine-tune trên dữ liệu đêm).
  3. **Đám đông chen chúc che khuất lâu (> `track_buffer`):** `ByteTrack` chỉ dùng thông tin vị trí (IoU + Kalman), không có đặc trưng ngoại hình ReID nên có thể đổi ID khi hai người cắt nhau lâu (hướng khắc phục: dùng `BoT-SORT`/`StrongSORT` có ReID).
  4. **Ngược hướng lắp đặt camera:** Nếu người dùng đặt vạch song song luồng nhìn xéo, sai số phối cảnh tăng lên.

**Câu 26. Khi bảo vệ chuyển sang máy có GPU NVIDIA rời, em có phải sửa code không?**
- **Không cần sửa dòng code nào.** Chỉ cần cài PyTorch bản hỗ trợ CUDA (`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`). Lớp `YoloByteTracker` tự động kiểm tra `torch.cuda.is_available()` và chuyển sang chạy trên `CUDA` đồng thời hiển thị tên GPU ngay trên thanh HUD và Web Dashboard.
