# 04. Phân hệ Học tăng cường (Reinforcement Learning — `src/rl_f1max/rl/`)

Đây là đóng góp cốt lõi của dự án. Khác với bản thiết kế sơ sài trước đây (gộp chung mọi thứ vào một thư mục `policy/`), phân hệ Học tăng cường được tách thành một module độc lập `src/rl_f1max/rl/` với đầy đủ cấu trúc chuẩn của một bài toán **Contextual Bandit (1-step MDP)**, tách bạch rõ **Environment — Action Space — Reward — Policy Network — Algorithm — Score Calibration — Trainer**.

---

## 1. Hình thức hóa bài toán Học tăng cường

Với mỗi protein $i$ và vector xác suất dự đoán $p_i \in [0, 1]^K$ từ mô hình nền (trên tập OOF của phần train):
- **Ngữ cảnh / Trạng thái (State $s_i \in \mathbb{R}^d$):** Do `features/state_builder.py` cung cấp (thống kê vector xác suất $p_i$ + embedding PCA-64 + one-hot loài), chuẩn hóa chỉ trên train fold.
- **Hành động (Action $a_i$):**
  - **Action Space A (Scalar):** Chọn một ngưỡng duy nhất $\tau_i \in [\tau_{\min}, \tau_{\max}] = [0.05, 0.95]$.
  - **Action Space B (Per-depth Vector):** Chọn một vector ngưỡng $\boldsymbol{\tau}_i = (\tau_{i,1}, \dots, \tau_{i,D}) \in [0.05, 0.95]^D$ ứng với $D$ nhóm độ sâu GO (mặc định $D = 4$: độ sâu `1–2`, `3–4`, `5–6`, `≥7`).
- **Chính sách (Policy $\pi_\theta(a \mid s)$):** Chính sách ngẫu nhiên liên tục dùng **phân phối Beta** co giãn vào đoạn $[\tau_{\min}, \tau_{\max}]$.
- **Phần thưởng (Reward $R_i(a_i)$):** IA-weighted F1 của riêng protein $i$ khi áp ngưỡng $a_i$ lên $p_i$, sau khi lan truyền True Path Rule (và đánh giá trên **toàn bộ nhãn thật đã lan truyền**, không chỉ top-K).
- **Lợi thế (Advantage $A_i$):**
  $$A_i = R_i(a_i) - R_{\text{global}, i}$$
  trong đó $R_{\text{global}, i}$ là IA-weighted F1 của protein $i$ dưới ngưỡng toàn cục tối ưu $\tau_{\text{global}}$ (baseline theo từng protein, giúp giảm mạnh phương sai gradient mà không cần học mạng Value Critic phức tạp).

---

## 2. Thiết kế chi tiết từng module trong `src/rl_f1max/rl/`

### 2.1. `action_space.py` — Quản lý không gian hành động
- Định nghĩa lớp trừu tượng/enum cho `ActionSpaceMode` (`SCALAR`, `PER_DEPTH`).
- Cung cấp hàm ánh xạ thuận/nghịch giữa không gian chuẩn hóa $u \in (0, 1)^m$ (đầu ra của phân phối Beta) và không gian ngưỡng thực $\tau \in [\tau_{\min}, \tau_{\max}]^m$:
  $$\tau = \tau_{\min} + (\tau_{\max} - \tau_{\min}) \cdot u$$
- Khi ở chế độ `PER_DEPTH`, ánh xạ nhanh vector ngưỡng kích thước `(batch_size, D)` sang ma trận ngưỡng theo từng term `(batch_size, K)` bằng phép chỉ mục mảng `depth_bin_of_term` (vector hóa hoàn toàn).

### 2.2. `reward.py` — Hàm phần thưởng vector hóa
- Tính IA-weighted F1 cho từng protein trong một mini-batch **không dùng vòng lặp Python theo protein**:
  1. Tạo dự đoán nhị phân `pred = (probs >= thresholds)` có kích thước `(B, K)`.
  2. Nếu `use_tpr_in_reward=True` (mặc định): áp dụng True Path Rule nhị phân bằng phép nhân ma trận thưa (hoặc lan truyền trên tập con đóng tổ tiên) trước khi tính trọng số. Hỗ trợ cờ `use_tpr_in_reward=False` cho thí nghiệm **Ablation**.
  3. Tính `pred_weight = pred @ w_topk`, `tp_weight = (pred & truth_topk) @ w_topk`, còn `gt_weight` được tính sẵn từ **toàn bộ ma trận nhãn thật đầy đủ (`labels_full`)** để đảm bảo term ngoài top-K vẫn bị tính là bỏ sót (giảm recall).
  4. Tính $P_i = \frac{\text{tp}_i}{\text{pred}_i}$ (0 nếu `pred_i == 0`), $R_i = \frac{\text{tp}_i}{\text{gt}_i}$ (0 nếu `gt_i == 0`), và $F_{1, i} = \frac{2 P_i R_i}{P_i + R_i}$.
- Cho phép tính sẵn $R_{\text{global}, i}$ một lần duy nhất trước khi huấn luyện RL để tăng tốc và giữ ổn định baseline.

### 2.3. `environment.py` — `ContextualBanditEnv`
- Đóng gói dữ liệu của một fold OOF train (state tensor, probs, full `gt_weight`, `truth_topk`, `w_topk`, `R_global`, và cấu trúc DAG phục vụ TPR).
- Giao diện rõ ràng theo chuẩn RL:
  - `sample_batch(batch_size)` hoặc duyệt theo mini-batch epoch trên tập OOF train.
  - `step(batch_indices, actions)` $\rightarrow$ trả về `StepResult(rewards, advantages, coverages, info)`.
- Theo dõi thêm các chỉ số chẩn đoán ngay trong môi trường: tỷ lệ protein có dự đoán rỗng (`empty_pred_rate`), độ lệch ngưỡng trung bình so với $\tau_{\text{global}}$.

### 2.4. `policy_network.py` — `BetaPolicyNetwork`
- Kiến trúc mạng nơ-ron gọn nhẹ (MLP với LayerNorm + GELU/ReLU + Dropout, đồng nhất với mạng trong `supervised_policy.py` để đảm bảo công bằng cho H2).
- Đầu ra gồm hai tham số hình dạng của phân phối Beta cho mỗi chiều hành động $m \in \{1, D\}$:
  $$\alpha = \text{softplus}(h_\alpha) + 1.0, \qquad \beta = \text{softplus}(h_\beta) + 1.0$$
  (cộng $1.0$ đảm bảo phân phối Beta luôn đơn đỉnh / lõm, tránh hiện tượng phân phối hình chữ U dồn hết xác suất ra hai biên $0$ và $1$).
- Hai chế độ suy luận rõ ràng:
  - **Huấn luyện (`sample`):** Lấy mẫu $u \sim \text{Beta}(\alpha, \beta)$, tính `log_prob(u)` và `entropy()`.
  - **Đánh giá (`deterministic`):** Dùng kỳ vọng $\mathbb{E}[u] = \frac{\alpha}{\alpha + \beta}$ (hoặc mode) để suy ra ngưỡng tất định $\tau_i$ khi đánh giá trên validation/test.

### 2.5. `reinforce.py` — Thuật toán REINFORCE với Entropy Bonus
- Hàm mục tiêu cho một mini-batch kích thước $B$:
  $$\mathcal{L}(\theta) = -\frac{1}{B} \sum_{i=1}^{B} \tilde{A}_i \log \pi_\theta(u_i \mid s_i) - \beta_{\text{ent}} \cdot \frac{1}{B} \sum_{i=1}^{B} \mathcal{H}\big(\pi_\theta(\cdot \mid s_i)\big)$$
  trong đó $\tilde{A}_i$ là advantage $R_i - R_{\text{global}, i}$ (có tùy chọn chuẩn hóa theo batch `normalize_advantage` và clipping để ổn định huấn luyện), $\beta_{\text{ent}}$ là hệ số entropy bonus (có thể giảm dần theo lịch trình cosine/linear).
- Ghi nhận đầy đủ các chỉ số nội bộ của RL mỗi bước: `policy_loss`, `mean_reward`, `mean_advantage`, `mean_entropy`, `grad_norm`, `mean_alpha`, `mean_beta`, `mean_tau`.

### 2.6. `calibration.py` — Đưa ngưỡng động về dạng điểm số
Vì $F_{\max}$ quét một ngưỡng toàn cục trên điểm số, **mọi chính sách ngưỡng động** (RL, Supervised, Per-class, Per-depth) đều bắt buộc đi qua cùng một hàm chuẩn hóa trước khi chấm điểm:
$$s'_{ik} = \sigma\!\left(\frac{\text{logit}(\text{clip}(p_{ik}, \epsilon, 1-\epsilon)) - \text{logit}(\tau_{i, d(k)})}{T}\right)$$
Sau đó áp dụng `graph.propagate_max(s', topk_indices)` để đảm bảo tính nhất quán theo True Path Rule trên điểm số thực.
- Nhiệt độ $T > 0$ là siêu tham số được chọn trên OOF (mặc định $T = 1.0$ hoặc tinh chỉnh trên cùng ngân sách cho mọi phương pháp).

### 2.7. `trainer.py` — Vòng lặp huấn luyện RL & Chọn checkpoint chống lệch mục tiêu
- **Vấn đề lệch mục tiêu (Objective Mismatch):** Trung bình reward từng protein $\frac{1}{N}\sum_i F_{1,i}$ **không đồng nhất** với $F_{\max}$ cấp tập dữ liệu; ngoài ra chính sách có thể "lách" precision bằng cách đẩy $\tau_i$ lên rất cao cho protein khó (làm sụt giảm mạnh **coverage**).
- **Cơ chế xử lý bắt buộc trong `RLTrainer`:**
  1. Tách tập OOF của outer fold thành `rl_train` và `rl_val` (hoặc dùng inner validation fold theo đúng cụm) để theo dõi hội tụ mà không chạm vào outer test.
  2. Định kỳ mỗi `eval_every` bước: chạy suy luận tất định $\rightarrow$ đổi về điểm số $s'_{ik}$ $\rightarrow$ `propagate_max` $\rightarrow$ chấm **OOF $F_{\max}$ và coverage** bằng `rl_f1max.evaluation.fmax`.
  3. **Chỉ lưu `best_policy.pt` theo OOF $F_{\max}$ cao nhất** (không chọn theo `mean_reward`).
  4. Ghi log song song cả `mean_reward`, `val_fmax` (OOF Fmax) và `val_coverage` (OOF coverage) theo từng epoch vào `rl_history.csv`, kèm dòng `epoch=0` cho policy warm-start, để vẽ **Hình 2** cho bài báo.
  5. Kiểm soát ngân sách tinh chỉnh siêu tham số (số cấu hình thử) ngang bằng với `SupervisedPolicy` và `PerClass/PerDepth`.

---

## 3. Kế hoạch Ablation riêng cho phân hệ RL

Mọi thí nghiệm ablation đều điều khiển bằng YAML (`configs/rl/ablations.yaml`), không tạo bản sao code:
1. **True Path Rule trong reward:** `use_tpr_in_reward: true` vs `false`.
2. **Action space:** `SCALAR` (A) vs `PER_DEPTH` (B).
3. **Thành phần State:** đầy đủ vs bỏ `embedding_pca` vs bỏ `taxon_onehot`.
4. **Thành phần RL:** có/không entropy bonus; baseline advantage $R_{\text{global}, i}$ vs moving-average baseline.
