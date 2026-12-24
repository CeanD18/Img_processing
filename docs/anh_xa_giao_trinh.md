# Tài liệu Ánh xạ Kỹ thuật Xử lý ảnh ↔ Giáo trình / Slide (NotebookLM)

> Nguồn đối chiếu bắt buộc: NotebookLM ID `d659e228-a244-4bee-bbea-dae9ae3f3704` (*"Giáo trình Xử lý ảnh"*).
> 1. **GT01:** `01_Giao trinh xu ly anh.pdf` (5 chương + phụ lục)
> 2. **GT02:** `02_Sandipan Dey - Hands-On Image Processing with Python` (Packt, 2018)
> 3. **GT03:** `03_Digital Image Processing 4th Edition` (Gonzalez & Woods)

---

## 1. Bảng ánh xạ tổng quan

| # | Kỹ thuật trong hệ thống | GT01 (`01_Giao trinh xu ly anh.pdf`) | GT02 (`Sandipan Dey, 2018`) | GT03 (`Gonzalez & Woods, 4th Ed`) | File & Hàm cài đặt |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | **Biểu diễn Raster & Vector** | Ch. 1, Mục `1.2.2.1` (Raster), `1.2.2.2` (Vector) | Ch. 1 (*Image types, numpy ndarray*, tr. 26–31) | Ch. 2, Mục `2.4` (Sampling & Quantization) | `src/config.py`, `src/geometry.py` (`normalized_to_pixel`, `pixel_to_normalized`) |
| 2 | **Không gian màu `YCrCb` / `HSV`** | — *(bổ sung từ GT02 & GT03)* | Ch. 1 (*Some color spaces: RGB, HSV, YCbCr*, tr. 26–28) | Ch. 6, Mục `6.2` (HSI Eqs. `6-16`–`6-19`); Ch. 8, Mục `8.11` ($R'G'B' \to Y'C_bC_r$ Eq. `8-60`) | `src/dip_pipeline.py` (`DIPPipeline.enhance_color_space`) |
| 3 | **Biến đổi Gamma (Power-Law)** | Ch. 2, Mục `2.1.2` (Tăng giảm độ sáng) | Ch. 1 (tr. 37) & Ch. 4 (*Power-law transform*, tr. 136) | Ch. 3, Mục `3.2` (Eq. `3-5`: $s = c r^\gamma$) | `src/dip_pipeline.py` (`apply_gamma_lut`) |
| 4 | **Cân bằng lược đồ cục bộ `CLAHE`** | Ch. 2, Mục `2.1.1` (Histogram) & `2.1.5` (Cân bằng Histogram) | Ch. 4 (*Histogram equalization & Adaptive HE*, tr. 147–151) | Ch. 3, Mục `3.3` (Eq. `3-15` & *Local Histogram* Eqs. `3-28`–`3-29`) | `src/dip_pipeline.py` (`apply_clahe`) |
| 5 | **Lọc khử nhiễu `Gaussian` / `Median` / `Bilateral`** | Ch. 1, Mục `1.1.2.3`; Ch. 2, Mục `2.2.1` (Phép cuộn & mẫu) | Ch. 4 (*Gaussian* tr. 160; *Median* tr. 163; *Bilateral* tr. 166) | Ch. 3, Mục `3.5` (Gaussian Eq. `3-45`); Ch. 5, Mục `5.3` (Median Eq. `5-27`) | `src/dip_pipeline.py` (`DIPPipeline.denoise`) |
| 6 | **Trừ khung hình (`Frame-Diff`)** | — *(toán tử điểm giữa 2 ảnh)* | Ch. 1 (*Difference between consecutive video frames*, tr. 48) | Ch. 2, Mục `2.6` (Eq. `2-24`); Ch. 10, Mục `10.8` (Eqs. `10-115`–`10-117`) | `src/dip_pipeline.py` (`DIPPipeline.compute_motion_gate`) |
| 7 | **Phân ngưỡng tự động `Otsu`** | Ch. 2, Mục `2.1.3` & `2.1.6` (Tách ngưỡng tự động) | Ch. 8 (*Thresholding & Otsu's segmentation*, tr. 285) | Ch. 10, Mục `10.3` (Eqs. `10-61`–`10-63`, cực đại hóa $\sigma_B^2(k)$) | `src/dip_pipeline.py` (`DIPPipeline.compute_motion_gate`) |
| 8 | **Hình thái học (`Opening` / `Closing`)** | Ch. 2, Mục `2.3.1` (`Dilation`, `Erosion`, `OPEN`, `CLOSE`) & `2.3.2` | Ch. 6 (*Erosion/Dilation/Opening/Closing*, tr. 223–225, 241) | Ch. 9, Mục `9.2` (Eq. `9-5`) & `9.3` (Eqs. `9-10`, `9-11`) | `src/dip_pipeline.py` (`DIPPipeline.compute_motion_gate`) |
| 9 | **Rút gọn đa giác `Douglas-Peucker`** | Ch. 5, Mục `5.1` (*Rút gọn số lượng điểm biểu diễn*) & `5.2` | — *(bổ sung từ GT01 & GT03)* | Ch. 11, Mục `11.2` (*Polygonal Approximation*) | `src/geometry.py` (`simplify_polygon_douglas_peucker`) |
| 10 | **Điểm trong đa giác (Ray Casting)** | Ch. 3, **Định nghĩa 3.5** (*in(P, C)* khi cắt số lẻ lần) | — | Ch. 11, Mục `11.2` (Đường biên kín) | `src/geometry.py` (`point_in_polygon`) |
| 11 | **Hòa trộn tuyến tính (`Alpha-blending`)** | — | Ch. 1 (*$\alpha$-blending two images*, tr. 32, 45) | Ch. 8, Eq. `8-68`: $f_w = (1-\alpha)f + \alpha w$ | `src/visualizer.py` (`render_frame`) |
| 12 | **Đối chứng `HOG + SVM` vs `YOLOv8`** | Ch. 1, Mục `1.1.2.5` (Trích chọn đặc điểm) & `1.1.2.6` (Nhận dạng) | Ch. 7 (*HOG*, tr. 260), Ch. 9 (*HOG+SVM + NMS*, tr. 356–359), Ch. 10–11 (*CNN & YOLO*, tr. 367, 406) | Ch. 11 (`11.7` Histogram hướng gradient); Ch. 12 (`12.5`–`12.6` Deep CNN) | `src/detector_tracker.py`, `scripts/benchmark_hog_vs_yolo.py` |

---

## 2. Diễn giải công thức cốt lõi & lý do chọn tham số mặc định

### 2.1. Tăng cường sáng trên kênh `Y` (`YCrCb`) / `V` (`HSV`)
- **Công thức Gamma (GT03 Eq. 3-5):**
  $$s = 255 \cdot \left(\frac{r}{255}\right)^\gamma$$
  Cài đặt bằng bảng tra cứu `LUT` 256 phần tử (`cv2.LUT`) cho tốc độ O(1) mỗi điểm ảnh.
- **Công thức CLAHE:** Nâng cấp từ cân bằng Histogram toàn cục (GT03 Eq. `3-15`):
  $$s_k = (L - 1)\sum_{j=0}^{k} p_r(r_j)$$
  Chia ảnh thành lưới `8×8` ô, cắt ngưỡng đỉnh histogram tại `clip_limit = 2.0` để tránh khuếch đại nhiễu, sau đó nội suy song tuyến giữa các ô lân cận để xóa hiệu ứng ô vuông (*blocky effect* nêu ở GT03 Mục `3.3`).

### 2.2. Khử nhiễu không gian
- **Gaussian (GT03 Eq. 3-45):** $G(s, t) = K \cdot e^{-(s^2 + t^2)/(2\sigma^2)}$ — lọc tuyến tính đối xứng tròn, làm mịn nhiễu Gauss trước khi trừ ảnh.
- **Median (GT03 Eq. 5-27):** $\hat{f}(x, y) = \text{median}_{(r,c) \in S_{xy}} \{g(r, c)\}$ — lọc thống kê thứ tự phi tuyến, loại nhiễu muối tiêu vượt trội.
- **Bilateral (GT02 Ch. 4 tr. 166):** Trọng số kết hợp cả khoảng cách không gian lẫn chênh lệch cường độ sáng, giúp làm mượt vùng phẳng mà vẫn giữ biên đối tượng sắc nét.

### 2.3. Motion Gate (`Frame-Diff + Otsu + Hình thái học`)
1. **Ảnh hiệu (GT03 Eq. 2-24 & 10.8):** $d_t(x, y) = |I_t(x, y) - I_{t-1}(x, y)|$.
2. **Ngưỡng sàn bảo vệ (`motion_min_diff = 15`):** Nếu toàn ảnh hiệu đều nhỏ hơn 15 (cảnh hoàn toàn đứng yên, chỉ còn nhiễu cảm biến 1–2 mức xám), trả ngay mặt nạ 0 để tránh thuật toán Otsu ép chia nhiễu nhỏ thành chuyển động giả.
3. **Otsu (GT03 Eq. 10-62):** Chọn ngưỡng $k^*$ cực đại hóa phương sai giữa lớp:
   $$\sigma_B^2(k) = \frac{[m_G P_1(k) - m(k)]^2}{P_1(k)[1 - P_1(k)]}$$
4. **Hình thái học (GT01 2.3.1, GT03 Eq. 9-10 & 9-11):**
   - **Opening:** $X \circ B = (X \ominus B) \oplus B$ — co trước, giãn sau để xóa các đốm trắng nhiễu lẻ.
   - **Closing:** $X \bullet B = (X \oplus B) \ominus B$ — giãn trước, co sau để lấp lỗ hổng bên trong bóng người.

### 2.4. Rút gọn đa giác & kiểm tra điểm trong vùng cấm
- **Douglas-Peucker (GT01 Mục 5.1):** Loại bỏ đỉnh trung gian nếu khoảng cách vuông góc tới đoạn nối hai đầu mút nhỏ hơn $\varepsilon = \text{epsilon\_ratio} \times \text{chu\_vi}$. Mặc định `epsilon_ratio = 0.008` vừa loại đỉnh thừa khi người dùng vẽ tay, vừa giữ sát hình dáng vùng cấm.
- **Điểm trong chu tuyến (GT01 Định nghĩa 3.5):** Kẻ nửa đường thẳng từ điểm neo chân người `bottom-center`; nếu cắt chu tuyến vùng cấm số lẻ lần $\Rightarrow$ đang ở trong vùng cấm (`cv2.pointPolygonTest >= 0`).

### 2.5. Hòa trộn hiển thị `Alpha-blending`
- **Công thức (GT03 Eq. 8-68):** $f_{out}(x, y) = (1 - \alpha) f(x, y) + \alpha w(x, y)$ với $\alpha = 0.30$ mặc định để vừa nhìn rõ vùng cấm vừa không che khuất người bên trong.
