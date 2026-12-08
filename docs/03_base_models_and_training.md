# 03. Phân hệ Base Models, Model Training & Baselines

Tài liệu này định nghĩa thiết kế chi tiết cho việc huấn luyện mô hình nền (`models/`, `training/`) và toàn bộ hệ thống đối chứng (`baselines/`) để đảm bảo kiểm định công bằng các giả thuyết H1, H2, H3.

---

## Phần A: Kiến trúc mô hình nền & Hàm mất mát (`src/rl_f1max/models/`)

### 1. Kiến trúc `BaseMLP` (`mlp.py`)
Do giới hạn phần cứng (GTX 1650 4 GB VRAM, ~8 GB RAM), mô hình nền nhận đầu vào là vector embedding tính sẵn (ESM-2 hoặc ProtT5) và dự đoán logits cho không gian nhãn top-K của từng nhánh (huấn luyện riêng theo từng nhánh BPO / CCO / MFO hoặc multi-head có cấu hình rõ trong YAML):
- Khối ẩn chuẩn hóa: `Linear -> LayerNorm (hoặc BatchNorm1d) -> GELU/ReLU -> Dropout`, tùy chọn kết nối dư (Residual block) khi có $\ge 2$ tầng ẩn.
- Đầu ra: raw logits kích thước `num_topk_terms` (không áp sigmoid trong `forward` để ổn định số học với loss và dễ lấy logit cho bước hiệu chỉnh ngưỡng $s'_{ik}$).
- Hỗ trợ khởi tạo trọng số tất định theo seed và báo cáo số lượng tham số.

### 2. Các hàm mất mát (`losses.py`)
Phục vụ kiểm định giả thuyết **H3** (lợi ích của chính sách ngưỡng vẫn tồn tại khi đổi hàm loss của mô hình nền):
- **`BCELoss` (`BCEWithLogitsLoss`):** Baseline huấn luyện chuẩn, hỗ trợ `pos_weight` tùy chọn.
- **`AsymmetricLoss` (ASL):** Giảm trọng số mẫu âm dễ ($\gamma_-$ lớn, $\gamma_+$ nhỏ, probability margin $m$) để xử lý mất cân bằng nhãn cực mạnh trong GO multi-label.
- **`SoftF1Loss` (IA-weighted Differentiable F1):** Xấp xỉ khả vi của F1 có trọng số IA trên từng mini-batch:
  $$\mathcal{L}_{\text{Soft-F1}} = 1 - \frac{2 \sum_k w_k \, \hat{p}_k y_k + \epsilon}{\sum_k w_k \hat{p}_k + \sum_k w_k y_k + \epsilon}$$
  (có tùy chọn tính theo macro-protein hoặc micro-batch, quy định qua YAML).

---

## Phần B: Phân hệ Model Training & Nested OOF (`src/rl_f1max/training/`)

### 1. `BaseModelTrainer` (`trainer.py`)
Chuẩn hóa hoàn toàn vòng lặp huấn luyện thay vì viết rải rác trong script:
- **Mixed Precision (AMP):** Hỗ trợ `torch.amp.autocast` khi chạy trên CUDA để giảm VRAM tiêu thụ trên GTX 1650.
- **Optimizer & Scheduler:** AdamW + CosineAnnealingLR / ReduceLROnPlateau, kèm gradient clipping.
- **Early Stopping & Checkpoint Selection:** Đánh giá định kỳ trên validation fold bằng **IA-weighted $F_{\max}$** (sau `propagate_max` trên không gian nhãn đầy đủ) chứ không chỉ dựa vào validation loss.
- **Quản lý bộ nhớ chặt chẽ:** Gọi `torch.cuda.empty_cache()` và `gc.collect()` sau mỗi fold; ghi lại peak VRAM/RAM vào log.
- **Ghi lịch sử huấn luyện:** Ghi `results/runs/{base_model}__base_{ns}/seed_{s}/history.csv` (các cột `seed, outer_fold, inner_fold, epoch, train_loss, val_loss, val_fmax, val_coverage, lr`) và `inner_metrics.csv` (`best_epoch`, `best_val_fmax`, `best_val_coverage` mỗi inner fold). `metrics.csv` cùng thư mục có dòng `method = base_raw` (Fmax trên outer test của xác suất thô sau `propagate_max`). Cờ `--save-checkpoints` lưu `outer_{k}/inner_{j}/best_base.pt` vào cùng thư mục; mặc định tắt.

### 2. Điều phối Nested Out-of-Fold (`nested_oof.py`)
Thực thi chính xác giao thức chống rò rỉ dữ liệu (README 4.2):
- Đọc `data/processed/splits.parquet` cố định.
- Lặp qua từng `seed` $\in \{0, 1, 2\}$ và từng `outer_fold` $k \in \{0..4\}$:
  1. Lấy tập train của outer fold $k$ (4/5 dữ liệu) và outer test $k$ (1/5 dữ liệu).
  2. Chạy vòng lặp 4 `inner_fold` trên phần train: huấn luyện 4 mô hình inner độc lập.
  3. Ghép dự đoán trên 4 validation inner folds thành ma trận **OOF predictions** đầy đủ cho toàn bộ phần train của outer fold $k$ (mọi điểm xác suất đều sinh ra từ mô hình chưa từng thấy protein đó).
  4. Tính xác suất trên outer test $k$ bằng **trung bình xác suất** của 4 mô hình inner (ensemble tự nhiên, giảm phương sai).
  5. Lưu gọn dạng `float16` hoặc `float32` nén vào `data/oof_predictions/{model}_{loss}/seed_{s}/outer_{k}/` gồm `oof_probs.npy`, `test_probs.npy`, `oof_ids.npy`, `test_ids.npy`, (các mảng lớn). `config_resolved.yaml`, `manifest.json`, `metrics.csv` và `history.csv` nằm trong `results/runs/{model}__base_{ns}/seed_{s}/`.

---

## Phần C: Hệ thống Baselines đối chứng (`src/rl_f1max/baselines/`)

Tách bạch hoàn toàn khỏi phân hệ RL để đảm bảo tính minh bạch và công bằng về ngân sách tinh chỉnh siêu tham số:

### 1. Reference Baselines (`reference.py`)
Đo lường xem MLP có thực sự học được vượt qua chuyển giao thống kê/tương đồng đơn giản hay không:
- **`NaiveBaseline`:** Gán cho mọi protein điểm dự đoán bằng tần suất xuất hiện của term đó trong phần train (sau lan truyền).
- **`KNNEmbeddingBaseline`:** Tìm $k=10$ láng giềng gần nhất theo độ tương đồng cosine trên embedding (chỉ trong phần train của outer fold), điểm dự đoán = trung bình có trọng số cosine của nhãn đã lan truyền của $k$ láng giềng. Xử lý theo batch để không tràn RAM.

### 2. Post-hoc Threshold Baselines (`thresholds.py`)
Tất cả chỉ được **fit trên OOF của phần train** trong từng outer fold, sau đó quy đổi về điểm số $s'_{ik}$ và áp True Path Rule trước khi đánh giá trên outer test:
- **`GlobalThreshold`:** Quét ngưỡng toàn cục $\tau$ tối ưu $F_{\max}$ trên OOF (trên thực tế chính là đánh giá trực tiếp điểm gốc $p_{ik}$ sau `propagate_max`).
- **`PerClassThreshold`:** Tối ưu ngưỡng riêng $\tau_k$ cho từng term $k \in \text{top-K}$ trên OOF (kèm regularization / shrinkage về $\tau_{\text{global}}$ cho các term hiếm để tránh overfitting).
- **`PerDepthThreshold`:** Tối ưu vector ngưỡng $\tau_1, \dots, \tau_D$ theo $D$ nhóm độ sâu GO bằng coordinate ascent hoặc tối ưu hóa đen hộp trên OOF $F_{\max}$.

### 3. Supervised Oracle Regression (`oracle.py`, `supervised_policy.py`) — Baseline bắt buộc cho H2
- **`oracle.py`:** Vì reward (IA-weighted F1 theo từng protein) là hàm tất định và tính được nhanh theo $\tau$, với mỗi protein $i$ trong tập OOF train:
  - Action space A: quét lưới 1 chiều $\tau \in [0.05, 0.95]$ (ví dụ bước 0.01) để tìm $\tau^*_i = \arg\max_\tau R_i(\tau)$ (có hỗ trợ bật/tắt True Path Rule).
  - Action space B: tối ưu theo nhóm độ sâu (coordinate search theo từng nhóm độ sâu) để tìm vector $\boldsymbol{\tau}^*_i \in [0.05, 0.95]^D$.
- **`supervised_policy.py`:** Huấn luyện một mạng hồi quy có **cùng đầu vào (`state_builder`) và cùng kiến trúc thân mạng (backbone)** với mạng chính sách RL để dự đoán $\hat{\tau}_i \approx \tau^*_i$ (loss MSE/Huber trong không gian logit hoặc giá trị ngưỡng, chọn checkpoint theo OOF $F_{\max}$).
- Đây là chốt chặn khoa học quan trọng nhất: nếu RL không vượt hoặc ngang bằng có ý nghĩa so với Supervised Oracle Regression, giả thuyết H2 sẽ bị bác bỏ một cách minh bạch.
