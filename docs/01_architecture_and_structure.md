# 01. Kiến trúc tổng thể & Cấu trúc thư mục chuẩn mực

## 1. Tại sao cần refactor kiến trúc?

Bản prototype hiện tại mới chỉ có 3 file lõi (`go_graph.py`, `annotations.py`, `fmax.py`) và chưa tách bạch các giai đoạn cốt lõi của một dự án nghiên cứu ML/RL chuẩn mực:
- Chưa có phân hệ **Data Processing** đầy đủ (đọc FASTA/taxonomy, phân cụm MMseqs2, tách split cố định, xây dựng tập nhãn top-K song song với toàn bộ ground truth, chuẩn hóa embedding & đặc trưng).
- Chưa có phân hệ **Data Visualization & EDA** để kiểm tra phân phối dữ liệu trước huấn luyện và phân tích hành vi mô hình / chính sách sau huấn luyện.
- Chưa có phân hệ **Model Training** chuẩn hóa (trainer, scheduler, early stopping, nested OOF orchestrator, logging, quản lý VRAM/RAM).
- Chưa tách bạch **Reinforcement Learning** thành một hệ thống độc lập có cấu trúc rõ ràng (Environment, State, Action Space, Policy Network, Agent/Algorithm, Trainer, Calibration) so với các phương pháp **Baselines** (Reference & Post-hoc & Supervised Oracle).
- Chưa có hệ thống **Experiment Tracking, Configuration Schema** và **Evaluation / Paper Reporting** bài bản.

## 2. Luồng kiến trúc tổng thể (End-to-End Pipeline)

```text
[dataset/ (read-only)]
   │  go-basic.obo, train_terms.tsv, train_sequences.fasta, train_taxonomy.tsv, IA.tsv
   ▼
(Stage 1) Data Processing & Feature Preparation
   │  • Parse OBO DAG & tính độ sâu (longest path from root)
   │  • Lan truyền nhãn thật (is_a, part_of, cùng namespace) -> csr_matrix
   │  • Phân cụm chuỗi MMseqs2 (--min-seq-id 0.3) -> 5-fold GroupKFold cố định
   │  • Chọn không gian dự đoán top-K (1500 BPO / 500 CCO / 500 MFO) & tính độ phủ IA
   │  • Kiểm tra & căn chỉnh embedding (.npy) + mã hóa taxon
   ▼
(Stage 2) Exploratory Data Analysis (EDA & Data Visualization)
   │  • Báo cáo thống kê dữ liệu, phân phối độ sâu GO, phân phối IA, độ phủ top-K
   │  • Kiểm tra cân bằng cụm / loài giữa các outer fold
   ▼
(Stage 3) Base Model Training (Nested OOF: 5 outer × 4 inner folds)
   │  • Huấn luyện MLP với BCE / ASL / Soft-F1 trên phần train (4 inner folds)
   │  • Sinh xác suất OOF trên train (để fit ngưỡng/RL) và xác suất trung bình trên outer test
   │  • Lưu predictions, checkpoints, metrics & run manifest
   ▼
(Stage 4A) Baselines                          (Stage 4B) Reinforcement Learning (RL)
   │  • Reference: Naive, kNN (cosine)           │  • State Builder (prob stats + PCA-64 + taxon)
   │  • Post-hoc: Global τ, Per-class τ,         │  • Contextual Bandit Env (vectorized IA-F1 reward,
   │    Per-depth τ                              │    True Path Rule, baseline advantage R - R_global)
   │  • Supervised Oracle: lưới τ* -> hồi quy    │  • Beta Policy Network + REINFORCE + Entropy Bonus
   │                                             │  • Checkpoint selection theo OOF Fmax
   ▼                                             ▼
(Stage 5) Score Calibration & True Path Rule Propagation
   │  • Quy đổi ngưỡng động τ_{i,d(k)} -> điểm số s'_{ik} = σ((logit p_{ik} - logit τ) / T)
   │  • Lan truyền max theo DAG lên điểm số (propagate_max)
   ▼
(Stage 6) Unified Evaluation, Statistical Testing & Visualization
   │  • Chấm IA-weighted Fmax & Coverage bằng một hàm duy nhất (khớp cafaeval ≤ 1e-6)
   │  • Paired bootstrap 1000 lần theo protein (95% CI cho chênh lệch Fmax)
   │  • Sinh Bảng 1–3, Hình 1–3 và biểu đồ chẩn đoán cho bài báo
```

## 3. Cấu trúc thư mục chuẩn mực

```text
RL-F1Max/
├── pyproject.toml                  # Quản lý deps & cấu hình ruff/pytest (uv)
├── uv.lock
├── .python-version
├── README.md                       # Tổng quan khoa học, giả thuyết H1–H3, thiết kế thực nghiệm
├── AGENT.md                        # Quy tắc vận hành bắt buộc cho AI Agent
│
├── docs/                           # Bộ tài liệu kiến trúc & kim chỉ nam refactor
│   ├── README.md
│   ├── 01_architecture_and_structure.md
│   ├── 02_data_processing_and_eda.md
│   ├── 03_base_models_and_training.md
│   ├── 04_reinforcement_learning.md
│   └── 05_evaluation_and_visualization.md
│
├── configs/                        # Toàn bộ siêu tham số & đường dẫn (không hardcode trong src/)
│   ├── paths.yaml                  # Đường dẫn gốc tới dataset/, data/, results/
│   ├── data.yaml                   # Tham số OBO, top-K, MMseqs2, GroupKFold, PCA, taxon
│   ├── eda.yaml                    # Cấu hình sinh báo cáo & biểu đồ EDA
│   ├── models/
│   │   ├── mlp_bce.yaml
│   │   ├── mlp_asl.yaml
│   │   └── mlp_soft_f1.yaml
│   ├── baselines/
│   │   ├── reference.yaml          # Naive, kNN
│   │   ├── thresholds.yaml         # Global, Per-class, Per-depth τ
│   │   └── supervised_oracle.yaml  # Lưới tìm τ* & mạng hồi quy có giám sát
│   ├── rl/
│   │   ├── reinforce_scalar.yaml   # Action space A (một ngưỡng τ_i)
│   │   ├── reinforce_depth.yaml    # Action space B (vector τ_i theo D nhóm độ sâu)
│   │   └── ablations.yaml          # Biến thể bỏ TPR reward, bỏ embedding, bỏ taxon
│   └── evaluation.yaml             # Bootstrap N=1000, seeds [0,1,2], cấu hình xuất bảng/hình
│
├── dataset/                        # Dữ liệu gốc Kaggle CAFA 6 (CHỈ ĐỌC)
├── data/                           # Dữ liệu dẫn xuất (git-ignored)
│   ├── embeddings/                 # Embedding tính sẵn (.npy) + protein_ids + metadata.json
│   ├── processed/                  # splits.parquet, labels_full.npz, topk_terms.json, depths.npy
│   └── oof_predictions/            # Xác suất OOF & outer-test theo model/loss/fold/seed
│
├── src/rl_f1max/                   # Thư viện lõi (chỉ chứa logic thuần, có type hints & docstrings)
│   ├── __init__.py
│   ├── config/                     # Schema & loader cho YAML configs
│   │   ├── __init__.py
│   │   ├── schemas.py              # Dataclass kiểm tra hợp lệ config
│   │   └── loader.py               # Đọc & hợp nhất config + override CLI
│   │
│   ├── data/                       # Phân hệ Data Processing
│   │   ├── __init__.py
│   │   ├── go_graph.py             # [ĐÃ CÓ] OBO DAG, ancestor closure, propagate_labels/max, + depth
│   │   ├── annotations.py          # [ĐÃ CÓ] Đọc train_terms, IA, build_label_matrix
│   │   ├── fasta.py                # Đọc FASTA & taxonomy, kiểm tra khớp ID
│   │   ├── embeddings.py           # Đọc .npy embedding (memmap), căn chỉnh thứ tự protein
│   │   ├── splitting.py            # Giao diện MMseqs2 cluster & tạo GroupKFold cố định
│   │   ├── label_space.py          # Chọn top-K sau lan truyền, ánh xạ top-K <-> full DAG, tính IA coverage
│   │   └── dataset.py              # PyTorch Dataset/DataLoader tối ưu RAM (sparse -> mini-batch dense)
│   │
│   ├── features/                   # Trích xuất đặc trưng cho chính sách ngưỡng (dùng chung RL & Supervised)
│   │   ├── __init__.py
│   │   ├── prob_stats.py           # Thống kê vector xác suất (top-k, entropy, sum, count > 0.5, ...)
│   │   ├── embedding_pca.py        # Fit PCA trên train fold & transform không rò rỉ
│   │   ├── taxonomy.py             # Mã hóa one-hot các loài phổ biến (fit trên train fold)
│   │   └── state_builder.py        # Hợp nhất thành state vector chuẩn hóa (hỗ trợ ablation)
│   │
│   ├── models/                     # Kiến trúc mạng & hàm mất mát cho mô hình nền
│   │   ├── __init__.py
│   │   ├── mlp.py                  # Kiến trúc Base MLP (LayerNorm/BatchNorm, Dropout, Residual tùy chọn)
│   │   └── losses.py               # BCEWithLogits, Asymmetric Loss (ASL), Soft-F1 Loss
│   │
│   ├── training/                   # Phân hệ Model Training & Nested OOF Orchestration
│   │   ├── __init__.py
│   │   ├── trainer.py              # Vòng lặp train/val chuẩn (AMP, early stopping, grad clip, VRAM cleanup)
│   │   ├── nested_oof.py           # Điều phối 5 outer × 4 inner folds, xuất OOF & test predictions
│   │   └── checkpoints.py          # Lưu/nạp checkpoint kèm metadata (seed, fold, epoch, OOF Fmax)
│   │
│   ├── baselines/                  # Toàn bộ phương pháp đối chứng (tách biệt hẳn với RL)
│   │   ├── __init__.py
│   │   ├── reference.py            # Naive baseline (tần suất term) & kNN cosine trên embedding
│   │   ├── thresholds.py           # Global τ, Per-class τ, Per-depth τ (fit chỉ trên OOF train)
│   │   ├── oracle.py               # Quét lưới tìm ngưỡng oracle τ*_i vector hóa cho từng protein
│   │   └── supervised_policy.py    # Hồi quy có giám sát dự đoán τ*_i từ cùng state & kiến trúc mạng
│   │
│   ├── rl/                         # Phân hệ Học tăng cường (Reinforcement Learning) độc lập
│   │   ├── __init__.py
│   │   ├── action_space.py         # Định nghĩa Action Space A (scalar) & B (per-depth vector) trong [0.05, 0.95]
│   │   ├── calibration.py          # Quy đổi ngưỡng động τ -> điểm số s'_{ik} (temperature T) + TPR max
│   │   ├── reward.py               # Tính reward vector hóa (IA-weighted F1 theo protein, có/không TPR)
│   │   ├── environment.py          # ContextualBanditEnv (reset, step, tính baseline advantage R - R_global)
│   │   ├── policy_network.py       # BetaPolicyNetwork (xuất tham số α, β của phân phối Beta)
│   │   ├── reinforce.py            # Thuật toán REINFORCE (log_prob, advantage norm, entropy bonus)
│   │   └── trainer.py              # Vòng lặp huấn luyện RL, đánh giá định kỳ & chọn checkpoint theo OOF Fmax
│   │
│   ├── evaluation/                 # Phân hệ Đánh giá & Kiểm định thống kê
│   │   ├── __init__.py
│   │   ├── fmax.py                 # [ĐÃ CÓ] weighted_pr_curve, weighted_fmax (khớp cafaeval ≤ 1e-6)
│   │   ├── bootstrap.py            # Paired bootstrap theo protein (1000 lần) tính 95% CI cho ΔFmax
│   │   ├── metrics.py              # Tổng hợp 3 nhánh (BPO/CCO/MFO), mean ± std theo fold, coverage check
│   │   └── tables.py               # Xuất Bảng 1, Bảng 2 (Ablation), Bảng 3 (Bootstrap CI) dạng CSV/LaTeX/MD
│   │
│   ├── visualization/              # Phân hệ Data Visualization & Paper Figures
│   │   ├── __init__.py
│   │   ├── style.py                # Theme matplotlib/seaborn thống nhất (font, palette, DPI 300)
│   │   ├── eda_plots.py            # Biểu đồ khám phá dữ liệu (nhãn, độ sâu GO, IA, độ phủ top-K, cụm)
│   │   ├── training_plots.py       # Đường học base model & Hình 2 (hội tụ RL reward vs OOF Fmax)
│   │   ├── policy_plots.py         # Hình 3 (phân phối τ_i theo độ khó protein & theo nhóm độ sâu GO)
│   │   └── evaluation_plots.py     # Biểu đồ PR curve, so sánh Fmax & coverage, khoảng tin cậy bootstrap
│   │
│   └── utils/                      # Tiện ích dùng chung
│       ├── __init__.py
│       ├── seed.py                 # Thiết lập seed đồng bộ (random, numpy, torch, cuda)
│       ├── logging.py              # Structured logger & ghi run manifest (commit, config, seed, time)
│       └── memory.py               # Giám sát RAM/VRAM và giải phóng bộ nhớ giữa các fold
│
├── pipelines/                      # Các script chạy thực nghiệm theo từng giai đoạn (thin CLI wrappers)
│   ├── 01_prepare_data.py          # Chạy Data Processing -> data/processed/
│   ├── 02_run_eda.py               # Chạy Data Visualization & báo cáo EDA -> results/eda/
│   ├── 03_train_base_models.py     # Huấn luyện Nested OOF cho MLP (BCE / ASL / Soft-F1)
│   ├── 04_run_baselines.py         # Chạy Naive, kNN, Global/Per-class/Per-depth τ, Supervised Oracle
│   ├── 05_train_rl_policy.py       # Huấn luyện chính sách RL (Action A/B & các ablation)
│   └── 06_evaluate_and_report.py   # Tổng hợp điểm, chạy bootstrap, xuất Bảng 1–3 & Hình 1–3
│
├── tests/                          # Bộ kiểm thử tự động (pytest)
│   ├── conftest.py                 # [ĐÃ CÓ] Fixture DAG nhỏ & dữ liệu giả lập
│   ├── data/                       # Test go_graph, annotations, label_space, splitting
│   ├── features/                   # Test state_builder, không rò rỉ PCA/taxon
│   ├── models/                     # Test MLP forward/backward, BCE/ASL/Soft-F1
│   ├── baselines/                  # Test global/per-class/per-depth τ & oracle
│   ├── rl/                         # Test reward vector hóa, calibration, Beta policy, REINFORCE step
│   ├── evaluation/                 # Test fmax (gồm đối chiếu cafaeval) & bootstrap
│   └── integration/                # Test end-to-end mini pipeline trên tập giả lập 8 protein
│
└── results/                        # Kết quả chạy thực nghiệm (mỗi run có thư mục + manifest riêng)
    ├── eda/                        # Báo cáo & biểu đồ khám phá dữ liệu
    ├── runs/                       # Log, checkpoint, metrics từng lần chạy theo experiment/seed
    └── paper/                      # Bảng 1–3 & Hình 1–3 đã chốt (KHÔNG ghi đè tùy tiện)
```

### Quy ước đặt tên run và schema metrics

- Thư mục run: `results/runs/{base_model}__{group}_{namespace}/seed_{s}/`, với `group` là `base` (stage 3), `baselines` (stage 4) hoặc tên cấu hình RL như `rl_depth` (stage 5). Ablation thêm `__{ablation}` sau tên method, ví dụ `mlp_bce__rl_depth__no_taxon_molecular_function`.
- `.npy` lớn của stage 3 nằm ở `data/oof_predictions/{base_model}_{namespace}/`.
- Mọi `metrics.csv` có cùng cột: `base_model, method, namespace, seed, outer_fold, fmax, coverage, best_epoch`. `method` không chứa base model hay namespace (`base_raw`, `global_tau`, `per_class_tau`, `per_depth_tau`, `supervised_oracle`, `naive`, `knn_embedding`, `rl_depth`, ...).
- Stage 6 glob `results/runs/*/seed_*/metrics.csv`.
- Cấu trúc thư mục có timestamp và `metrics.json` (nếu còn được nhắc ở tài liệu khác) đã lỗi thời; code dùng `seed_{s}/` và `metrics.csv`.

## 4. Quy tắc phụ thuộc giữa các tầng (Dependency Rules)

Để tránh mã nguồn rối rắm và rò rỉ dữ liệu, chiều phụ thuộc phải tuân theo một hướng nghiêm ngặt:

1. `utils/` và `config/` không phụ thuộc vào bất kỳ module nghiệp vụ nào khác.
2. `data/` chỉ phụ thuộc `utils/` và thư viện chuẩn (`numpy`, `scipy`, `pandas`).
3. `features/` chỉ phụ thuộc `data/` và `utils/` — tuyệt đối không nhập `models/` hay `rl/`.
4. `models/` và `training/` không được biết đến sự tồn tại của `rl/` hay `baselines/`.
5. `rl/` và `baselines/` **ngang hàng và độc lập với nhau**, cùng tiêu thụ chung đầu ra từ `features/` (state), `data/go_graph.py` (DAG), `rl/calibration.py` (hoặc hàm đổi điểm chung) và `evaluation/fmax.py` (hàm chấm điểm duy nhất).
6. `evaluation/` chỉ đọc điểm số đã lan truyền và ground truth; không phụ thuộc `models/`, `training/`, `rl/` hay `baselines/`.
7. `visualization/` chỉ đọc dữ liệu đã xử lý hoặc bảng kết quả/metrics đã lưu; không tự chạy huấn luyện.
8. `pipelines/` chỉ làm nhiệm vụ đọc CLI/YAML và điều phối lời gọi vào `src/rl_f1max/`; **không viết logic thuật toán trong `pipelines/`**.
