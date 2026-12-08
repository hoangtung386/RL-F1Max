# 05. Phân hệ Evaluation, Thống kê & Trực quan hóa kết quả

Tài liệu này mô tả hệ thống đánh giá thống nhất (`src/rl_f1max/evaluation/`) và hệ thống sinh biểu đồ / bảng biểu cho bài báo (`src/rl_f1max/visualization/`).

---

## Phần A: Đánh giá thống nhất & Kiểm định thống kê (`src/rl_f1max/evaluation/`)

### 1. Hàm độ đo duy nhất (`fmax.py` — kế thừa & mở rộng)
- Giữ nguyên lõi `weighted_pr_curve` và `weighted_fmax` đã được kiểm chứng khớp `cafaeval` đến sai số `1e-6`.
- Đảm bảo hỗ trợ đánh giá **không gian nhãn đầy đủ** khi đầu vào dự đoán chỉ nằm trên tập `top-K`:
  - Các term ngoài `top-K` có điểm dự đoán bằng `0.0` (không bao giờ vượt ngưỡng $t \ge 0.01$), do đó `pred_weight` và `tp_weight` chỉ cần tính trên các cột `top-K`, trong khi `gt_weight` bắt buộc lấy từ **toàn bộ nhãn thật đã lan truyền (`labels_full`)**.
  - Điều này vừa tiết kiệm RAM/thời gian tính toán, vừa đảm bảo công bằng tuyệt đối và giữ nguyên kết quả chính xác như đánh giá trên toàn bộ DAG.
- Thêm hàm tiện ích `evaluate_all_namespaces(...)` tính riêng cho 3 nhánh **BPO, CCO, MFO** và điểm trung bình 3 nhánh, luôn trả về kèm **coverage** (tỷ lệ protein có ít nhất một dự đoán với trọng số IA dương tại ngưỡng $t^*$).

### 2. Paired Bootstrap theo protein (`bootstrap.py`)
Vì 5 outer fold quá nhỏ cho kiểm định Wilcoxon ($p_{\min} = 0.0625$ không thể đạt $0.05$), sử dụng **paired bootstrap theo protein**:
- Ghép dự đoán outer-test của cả 5 fold (trung bình theo 3 seed hoặc phân tích từng seed) để có tập dự đoán OOF gộp trên toàn bộ tập protein có nhãn.
- Thực hiện `n_resamples = 1000` lần lấy mẫu có hoàn lại theo chỉ số protein (dùng chung một tập chỉ số bootstrap cho cả hai phương pháp A và B trong mỗi lần lặp).
- Tính phân phối chênh lệch $\Delta F_{\max}^{(b)} = F_{\max}^{(b)}(A) - F_{\max}^{(b)}(B)$ cho từng nhánh và trung bình 3 nhánh.
- Xuất: `delta_mean`, khoảng tin cậy 95% `[ci_low, ci_high]` (phân vị 2.5% và 97.5%), và xác suất $P(\Delta F_{\max} > 0)$ / p-value hai phía.
- **Tối ưu tốc độ:** Vì mỗi protein có sẵn `(tp_weight, pred_weight, gt_weight)` tại mỗi ngưỡng $t$ trên lưới 99 ngưỡng, chỉ cần tính ma trận đóng góp cấp protein một lần rồi lấy tổng có trọng số tần suất bootstrap (multinomial counts), giúp chạy 1000 lần bootstrap chỉ trong vài giây.

### 3. Tổng hợp kết quả & xuất bảng bài báo (`metrics.py`, `tables.py`)
Tự động đọc các file kết quả từ `results/runs/` và xuất ra `results/paper/tables/` ở cả 3 định dạng (`.csv`, `.md`, `.tex`):
- **Bảng 1 (Main Results):** Ma trận đầy đủ giữa các mô hình nền (`MLP + BCE`, `MLP + ASL`, `MLP + Soft-F1`) × các phương pháp hậu xử lý (`Global τ`, `Per-class τ`, `Per-depth τ`, `Supervised τ_i`, `RL τ_i (A)`, `RL τ_i (B)`), cộng 2 baseline tham chiếu (`Naive`, `kNN`). Mỗi ô báo cáo `mean ± std` qua 5 fold × 3 seed cho BPO, CCO, MFO, trung bình 3 nhánh và **coverage**.
- **Bảng 2 (Ablation Study):** Ảnh hưởng của từng thành phần (True Path Rule trong reward, Action Space A vs B, bỏ Embedding PCA, bỏ Taxon).
- **Bảng 3 (Statistical Significance):** Khoảng tin cậy 95% paired bootstrap cho chênh lệch:
  - `RL` vs `Global τ` (kiểm định H1)
  - `RL` vs `Per-class τ` (kiểm định H1)
  - `RL` vs `Supervised τ_i` (kiểm định H2)
  - `RL` trên `ASL` / `Soft-F1` vs `Global τ` tương ứng (kiểm định H3)

---

## Phần B: Trực quan hóa kết quả & Chẩn đoán (`src/rl_f1max/visualization/`)

Toàn bộ biểu đồ dùng chung một phong cách xuất bản khoa học trong `style.py` (DPI 300, bảng màu thân thiện người mù màu, xuất đồng thời `.png` và `.pdf`/`.svg`):

1. **Biểu đồ huấn luyện (`training_plots.py`):**
   - Đường cong train/val loss và val $F_{\max}$ của các mô hình nền (BCE, ASL, Soft-F1).
   - **Hình 2 (bài báo):** Đường hội tụ song song của **RL mean reward**, **OOF $F_{\max}$** và **OOF coverage** theo số bước huấn luyện — minh họa rõ sự khác biệt giữa reward từng protein và $F_{\max}$ cấp tập dữ liệu, giải thích lý do chọn checkpoint theo OOF $F_{\max}$.
2. **Phân tích hành vi chính sách RL (`policy_plots.py`):**
   - **Hình 3 (bài báo):** Phân phối ngưỡng $\tau_i$ mà chính sách RL học được:
     - Theo **độ khó của protein** (số lượng nhãn thật đã lan truyền, hoặc F1 của protein dưới ngưỡng toàn cục).
     - Theo **nhóm độ sâu GO** (`1–2`, `3–4`, `5–6`, `≥7`) với Action Space B.
     - So sánh trực quan phân phối $\tau_i$ của RL với $\tau^*_i$ của Oracle và $\hat{\tau}_i$ của Supervised Regression.
3. **Biểu đồ đánh giá & so sánh (`evaluation_plots.py`):**
   - Đường cong IA-weighted Precision–Recall cho các phương pháp chính trên 3 nhánh.
   - Forest plot / Error-bar plot cho khoảng tin cậy 95% bootstrap của $\Delta F_{\max}$ (đường tham chiếu tại 0).
   - Biểu đồ phân tán **Coverage vs $F_{\max}$** để kiểm chứng chính sách không "lách" độ đo bằng cách bỏ trống dự đoán trên các protein khó.
4. **Sơ đồ pipeline (Hình 1):** Lưu bản vẽ vector/SVG hoặc script sinh sơ đồ tại `results/paper/figures/` mô tả luồng `Embedding → Base MLP → Threshold Policy (RL / Supervised) → Score Calibration & True Path Rule → IA-weighted Fmax`.
