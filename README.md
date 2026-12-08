# RL-F1Max — Chính sách ngưỡng hậu kỳ tối ưu IA-weighted F<sub>max</sub> cho CAFA 6

Hệ thống nghiên cứu và thực nghiệm học tăng cường (**Contextual Bandit / REINFORCE**) học chính sách chọn ngưỡng hậu kỳ theo từng protein (và theo nhóm độ sâu Gene Ontology) nhằm trực tiếp tối ưu độ đo **IA-weighted F<sub>max</sub>** cho bài toán phân loại đa nhãn phân cấp **CAFA 6** trên ba nhánh **BPO, CCO, MFO**.

> **Tài liệu kiến trúc & bàn giao kỹ thuật:** Toàn bộ thiết kế phân hệ, ranh giới phụ thuộc và quy chuẩn phát triển được quản lý tập trung tại [`docs/README.md`](./docs/README.md) và [`AGENT.md`](./AGENT.md).

---

## 1. Câu hỏi nghiên cứu & Giả thuyết

Trong CAFA 6, mô hình nền thường được huấn luyện bằng các hàm mất mát khả vi cấp nhãn (như BCE), trong khi độ đo đánh giá chính thức là **IA-weighted F<sub>max</sub>** — một hàm phi khả vi, tính theo trọng số Information Accretion (IA) trên một ngưỡng toàn cục sau khi lan truyền True Path Rule.

Dự án kiểm định xem một **chính sách chọn ngưỡng động theo từng protein** có mang lại cải thiện thực chất và có ý nghĩa thống kê hay không thông qua ba giả thuyết:

- **H1 (Hiệu quả của ngưỡng động):** Ngưỡng thích ứng theo protein (Action A) hoặc theo protein × nhóm độ sâu GO (Action B) đạt $F_{\max}$ cao hơn ngưỡng toàn cục (`Global τ`) và ngưỡng theo lớp (`Per-class τ`) trên cùng một mô hình nền.
- **H2 (Giá trị thực của Học tăng cường):** Chính sách RL đạt kết quả vượt trội hoặc ngang bằng **Hồi quy có giám sát tới ngưỡng Oracle (`Supervised Oracle Regression`)** khi dùng chung vector trạng thái, cùng kiến trúc mạng và cùng ngân sách tinh chỉnh.
- **H3 (Tính bổ trợ với hàm mất mát):** Lợi ích của chính sách ngưỡng hậu kỳ vẫn duy trì khi đổi hàm mất mát của mô hình nền sang **Asymmetric Loss (ASL)** hoặc **IA-weighted Soft-F1**, cho thấy hậu xử lý bằng RL bổ sung chứ không chỉ thay thế việc đổi loss.

---

## 2. Dữ liệu & Ràng buộc phần cứng

### Dữ liệu gốc (`dataset/` — chỉ đọc)

| Tệp | Nội dung | Lưu ý thiết kế |
|---|---|---|
| `Train/train_sequences.fasta` | 82.404 chuỗi protein có nhãn | Dùng để phân cụm tương đồng chuỗi (MMseqs2) và sinh embedding |
| `Train/train_terms.tsv` | 537.027 cặp `(EntryID, term, aspect)` | **Chưa lan truyền tổ tiên**; bắt buộc lan truyền trước mọi bước khác |
| `Train/train_taxonomy.tsv` | Mã loài (NCBI taxon) theo protein | Dùng làm đặc trưng ngữ cảnh cho chính sách ngưỡng |
| `Train/go-basic.obo` | Gene Ontology `releases/2025-06-01` | 40.122 term; chỉ giữ `is_a` và `part_of` trong cùng namespace |
| `IA.tsv` | Trọng số Information Accretion (40.122 term) | Term gốc có IA = 0; giá trị thiếu/phi hữu hạn đặt về 0 |
| `Test/testsuperset.fasta` | 224.309 protein **không có nhãn** | Chỉ dùng cho suy luận nộp Kaggle; không dùng đánh giá cục bộ |

> **Protein Embeddings:** Đặt các file embedding tính sẵn (ESM-2 hoặc ProtT5, mean-pooled) vào `data/embeddings/` dưới dạng `.npy` kèm file danh sách ID theo đúng thứ tự hàng và file `metadata.json` ghi rõ tên mô hình, nguồn, cách pooling và độ dài cắt chuỗi. Các dòng `Text` trong `sample_submission.tsv` nằm ngoài phạm vi dự án.

### Phần cứng tham chiếu
- **Cấu hình mục tiêu:** GPU GTX 1650 (4 GB VRAM, Turing `sm_75`), ~8 GB RAM.
- **Thiết kế tương thích:** Không fine-tune mô hình ngôn ngữ protein; đọc embedding qua `memmap`; lưu ma trận nhãn dạng `scipy.sparse.csr_matrix`; huấn luyện có hỗ trợ AMP và giải phóng VRAM giữa các fold.

---

## 3. Cài đặt môi trường & Kiểm thử chất lượng

Môi trường được quản lý thống nhất bằng `pyproject.toml` và [uv](https://docs.astral.sh/uv/) (Python 3.11–3.12, PyTorch CUDA 12.6).

```bash
# 1. Tạo môi trường ảo và cài toàn bộ phụ thuộc (gồm nhóm dev: pytest, ruff)
uv sync

# 2. Kiểm tra chuẩn mã nguồn (PEP 8, isort, Google docstrings, type hints) và chạy toàn bộ test
uv run ruff check . && uv run ruff format --check .
uv run pytest -v
```

- **Máy không có GPU:** Đổi URL index `pytorch-cu126` trong `pyproject.toml` sang `https://download.pytorch.org/whl/cpu`.
- **Quy chuẩn quản lý thư viện:** Luôn dùng `uv add <pkg>`, không dùng `pip install` trực tiếp và không tạo `requirements.txt`.

---

## 4. Thiết kế thực nghiệm & Cơ chế khoa học

### 4.1. Chia dữ liệu chống rò rỉ tương đồng chuỗi
- Phân cụm protein bằng **MMseqs2** (`mmseqs easy-cluster --min-seq-id 0.3 -c 0.8`), sau đó chia **5 outer folds × 4 inner folds** bằng `GroupKFold` theo `cluster_id`.
- Tập split chỉ tạo **một lần duy nhất** tại `data/processed/splits.parquet` và được dùng chung cho mọi mô hình, baseline và thí nghiệm ablation.

### 4.2. Giao thức Nested Out-of-Fold (OOF)
Để tránh việc chính sách ngưỡng học trên xác suất quá tự tin của tập train, với mỗi outer fold $k \in \{0..4\}$:
1. Huấn luyện 4 mô hình nền trên 4 inner folds của phần train để thu ma trận xác suất **OOF thuần túy** cho toàn bộ phần train.
2. Xác suất trên outer test $k$ bằng **trung bình ensemble** của 4 mô hình inner.
3. Mọi ngưỡng hậu xử lý (`Global`, `Per-class`, `Per-depth`), `PolicyStateBuilder` (PCA, mã loài, StandardScaler), `Supervised Oracle` và `RL Policy` chỉ được fit trên OOF phần train, rồi đánh giá **một lần duy nhất** trên outer test $k$.

### 4.3. Không gian nhãn & Độ đo chuẩn CAFA
- **Không gian dự đoán:** Top-$K$ term phổ biến nhất *sau lan truyền* theo từng nhánh (mặc định: **1500 BPO, 500 CCO, 500 MFO**), được đóng theo tổ tiên (`ancestor-closed`) và luôn báo cáo tỷ lệ độ phủ trọng số IA.
- **Không gian đánh giá:** **Toàn bộ nhãn thật đã lan truyền** (các term nằm ngoài top-$K$ vẫn đóng góp vào mẫu số recall thông qua `gt_weights` đầy đủ).
- **Hàm độ đo duy nhất (`rl_f1max.evaluation.fmax`):** Vector hóa theo block, khớp với `cafaeval` chính thức đến sai số $\le 10^{-6}$ trên bộ test tự động, luôn báo cáo song song **IA-weighted $F_{\max}$** và **Coverage** (nhằm phát hiện sớm hiện tượng lách precision bằng cách bỏ trống dự đoán ở protein khó).

### 4.4. Quy đổi ngưỡng động về dạng điểm số
Vì $F_{\max}$ quét một ngưỡng toàn cục trên điểm số thực, mọi phương pháp ngưỡng động đều đi qua cùng phép hiệu chỉnh trước khi chấm:

$$s'_{ik} = \sigma\!\left(\frac{\operatorname{logit}(p_{ik}) - \operatorname{logit}(\tau_{i, d(k)})}{T}\right)$$

Khi đó mốc toàn cục $0.5$ trên $s'_{ik}$ tương đương chính xác với quyết định $p_{ik} \ge \tau_{i, d(k)}$. Sau hiệu chỉnh, điểm số được lan truyền theo True Path Rule (`propagate_max`: $s_{\text{cha}} \leftarrow \max(s_{\text{cha}}, s_{\text{con}})$) trước khi tính $F_{\max}$.

### 4.5. Chính sách Học tăng cường (Contextual Bandit) & Baseline Oracle
- **Trạng thái (State):** Hợp nhất thống kê vector xác suất $p_i$ (top-$k$, entropy, tổng, số term vượt mốc, thống kê theo nhóm độ sâu GO) + Embedding giảm chiều **PCA-64** + **one-hot loài** (chuẩn hóa không rò rỉ trong từng fold).
- **Không gian hành động (Action):**
  - **Action A (Scalar):** $\tau_i \in [0.05, 0.95]$.
  - **Action B (Per-depth):** $\boldsymbol{\tau}_i \in [0.05, 0.95]^D$ theo $D = 4$ nhóm độ sâu đường dài nhất từ gốc (`1–2`, `3–4`, `5–6`, `≥7`).
- **Phần thưởng & Tối ưu RL (`src/rl_f1max/rl/`):**
  - Reward $R_i$ là **IA-weighted F1 cấp protein** (đánh giá trên `gt_weights` đầy đủ, có bật/tắt True Path Rule cho ablation).
  - Chính sách **Beta đơn đỉnh** ($\alpha, \beta \ge 1$) được **warm-start quanh $\tau_{\text{global}}$** (`init_concentration=12.0`).
  - Huấn luyện bằng **Multi-sample REINFORCE (`n_action_samples=4`)** kết hợp baseline pha trộn `0.5 * R_global + 0.5 * RLOO` (Leave-One-Out) để giảm phương sai gradient, kèm entropy bonus giảm dần và CosineAnnealingLR.
  - **Chọn checkpoint bắt buộc theo OOF $F_{\max}$** (kèm đánh giá epoch 0), không chọn theo reward trung bình.
- **Baseline bắt buộc cho H2 (`Supervised Oracle Regression`):** Quét tìm ngưỡng oracle $\tau^*_i$ tối ưu reward tất định trên OOF train, sau đó huấn luyện mạng hồi quy cùng backbone và cùng vector trạng thái với RL.

---

## 5. Ma trận thực nghiệm, Ablation & Kiểm định thống kê

Mọi cấu hình dùng chung split, chung embedding và cùng ngân sách tinh chỉnh siêu tham số:

| Mô hình nền \ Hậu xử lý | Global $\tau$ | Per-class $\tau$ | Per-depth $\tau$ | Supervised $\tau_i$ | RL $\tau_i$ (A, B) |
|---|:---:|:---:|:---:|:---:|:---:|
| **MLP + BCE** | ✓ | ✓ | ✓ | ✓ | ✓ |
| **MLP + ASL** | ✓ | ✓ | | ✓ | ✓ |
| **MLP + Soft-F1** | ✓ | | | | ✓ |

- **Baseline tham chiếu:** **Naive** (tần suất term sau lan truyền) và **kNN cosine** ($k = 10$ trên embedding) nhằm kiểm chứng mô hình nền học được vượt qua chuyển giao tương đồng đơn giản.
- **Bộ thí nghiệm Ablation (`configs/rl/ablations.yaml`):**
  - Bỏ True Path Rule trong reward (`no_tpr_reward`).
  - So sánh không gian hành động A vs. B (`action_scalar`).
  - Bỏ thành phần state: bỏ Embedding PCA (`no_embedding_pca`), bỏ Taxon (`no_taxon`).
  - Bỏ entropy bonus (`no_entropy_bonus`).
- **Kiểm định thống kê:** Chạy **5 outer folds × 3 seeds (`0, 1, 2`)**, báo cáo `mean ± std`. Dùng **Paired Bootstrap theo protein** ($N = 1000$ lần lấy mẫu lại trên OOF gộp) để ước lượng khoảng tin cậy 95% cho $\Delta F_{\max}$ (tránh hạn chế lực kiểm định của Wilcoxon với $n = 5$).

---

## 6. Hướng dẫn chạy Pipeline thực nghiệm

Mỗi giai đoạn được đóng gói thành một CLI độc lập trong `pipelines/`, đọc toàn bộ siêu tham số từ `configs/` và tự động ghi `config_resolved.yaml` + `manifest.json` (git commit, seed, phiên bản, RAM/VRAM) vào thư mục kết quả:

```bash
# Giai đoạn 1: Lan truyền nhãn, chọn top-K đóng tổ tiên, phân cụm MMseqs2 & tạo splits.parquet
uv run python pipelines/01_prepare_data.py \
  --config configs/data.yaml

# Giai đoạn 2: Sinh báo cáo thống kê và bộ biểu đồ khám phá dữ liệu (results/eda/)
uv run python pipelines/02_run_eda.py \
  --config configs/eda.yaml

# Giai đoạn 3: Huấn luyện mô hình nền Nested OOF (đổi config sang mlp_asl.yaml / mlp_soft_f1.yaml cho H3)
uv run python pipelines/03_train_base_models.py \
  --config configs/models/mlp_bce.yaml \
  --embeddings data/embeddings/esm2.npy \
  --embedding-ids data/embeddings/ids.txt \
  --namespace biological_process

# Giai đoạn 4A: Chạy toàn bộ baselines (Naive, kNN, Global/Per-class/Per-depth τ, Supervised Oracle)
uv run python pipelines/04_run_baselines.py \
  --oof-dir data/oof_predictions/mlp_bce_biological_process \
  --embeddings data/embeddings/esm2.npy \
  --embedding-ids data/embeddings/ids.txt \
  --namespace biological_process \
  --seed 0

# Giai đoạn 4B: Huấn luyện chính sách RL REINFORCE (thêm --ablation <tên> cho bảng Ablation)
uv run python pipelines/05_train_rl_policy.py \
  --config configs/rl/reinforce_depth.yaml \
  --oof-dir data/oof_predictions/mlp_bce_biological_process \
  --embeddings data/embeddings/esm2.npy \
  --embedding-ids data/embeddings/ids.txt \
  --namespace biological_process \
  --seed 0

# Giai đoạn 5: Tổng hợp Bảng 1 & 3 (.csv/.md/.tex), Paired Bootstrap và xuất Hình 2–3
uv run python pipelines/06_evaluate_and_report.py \
  --config configs/evaluation.yaml \
  --metrics-csv results/runs/*/seed_*/metrics.csv
```

---

## 7. Danh mục kết quả cho bài báo

- [ ] **Bảng 1:** $F_{\max}$ 3 nhánh (BPO, CCO, MFO) và trung bình kèm coverage cho toàn bộ ma trận thực nghiệm và 2 baseline tham chiếu.
- [ ] **Bảng 2:** Kết quả Ablation (True Path Rule trong reward, Action Space A vs. B, thành phần State, Entropy bonus).
- [ ] **Bảng 3:** Khoảng tin cậy 95% Paired Bootstrap cho chênh lệch $\Delta F_{\max}$ giữa RL với Global $\tau$, Per-class $\tau$ và Supervised Oracle $\tau_i$.
- [ ] **Hình 1:** Sơ đồ kiến trúc tổng thể: Embedding → Base MLP → Chính sách ngưỡng (RL / Supervised) → Hiệu chỉnh $s'_{ik}$ & True Path Rule → IA-weighted $F_{\max}$.
- [ ] **Hình 2:** Đường hội tụ song song của RL mean reward, OOF $F_{\max}$ và OOF coverage theo epoch.
- [ ] **Hình 3:** Phân phối ngưỡng $\tau_i$ đã học theo độ khó của protein (số nhãn thật đã lan truyền) và theo nhóm độ sâu GO.

---

## 8. Tài liệu kiến trúc chi tiết (`docs/`)

| Tài liệu | Nội dung |
|---|---|
| [`docs/01_architecture_and_structure.md`](./docs/01_architecture_and_structure.md) | Kiến trúc tổng thể, luồng dữ liệu, tổ chức module và quy tắc phụ thuộc |
| [`docs/02_data_processing_and_eda.md`](./docs/02_data_processing_and_eda.md) | Thiết kế Data Processing, trích xuất đặc trưng không rò rỉ và EDA |
| [`docs/03_base_models_and_training.md`](./docs/03_base_models_and_training.md) | Kiến trúc Base MLP, hàm mất mát (BCE/ASL/Soft-F1), Nested OOF và Baselines |
| [`docs/04_reinforcement_learning.md`](./docs/04_reinforcement_learning.md) | Thiết kế chuyên sâu phân hệ Học tăng cường Contextual Bandit (`src/rl_f1max/rl/`) |
| [`docs/05_evaluation_and_visualization.md`](./docs/05_evaluation_and_visualization.md) | Đánh giá khớp `cafaeval`, Paired Bootstrap và hệ thống sinh bảng/hình bài báo |
| [`docs/06_refactor_roadmap_and_standards.md`](./docs/06_refactor_roadmap_and_standards.md) | Lộ trình phát triển, chuẩn tái lập thực nghiệm và quy chuẩn code (`ruff`/`pytest`) |
