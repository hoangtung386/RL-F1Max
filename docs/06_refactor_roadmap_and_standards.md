# 06. Lộ trình Refactor & Quy chuẩn kỹ thuật

Tài liệu này xác định thứ tự triển khai an toàn từng pha (Phase 0 → Phase 6), cách quản lý cấu hình / kết quả, và tiêu chí nghiệm thu bắt buộc cho mỗi bước.

---

## 1. Lộ trình Refactor theo từng pha

Mỗi pha kết thúc bằng việc chạy thành công `uv run ruff check .`, `uv run ruff format --check .` và `uv run pytest`.

### Phase 0 — Nền móng cấu hình & tiện ích
- Tạo `src/rl_f1max/config/` (`schemas.py`, `loader.py`) và `src/rl_f1max/utils/` (`seed.py`, `logging.py`, `memory.py`).
- Tạo bộ file YAML ban đầu trong `configs/` (`paths.yaml`, `data.yaml`, `eda.yaml`, `models/`, `baselines/`, `rl/`, `evaluation.yaml`).
- Di chuyển và giữ nguyên hoạt động của 3 bộ test hiện có (`test_go_graph.py`, `test_annotations.py`, `test_fmax.py`).

### Phase 1 — Data Processing & EDA
- Mở rộng `go_graph.py` thêm `node_depths`, `namespace_indices`, `depth_bins` (kèm unit test tính tay trên DAG nhỏ).
- Triển khai `fasta.py`, `embeddings.py`, `splitting.py`, `label_space.py`, `dataset.py`.
- Triển khai `visualization/style.py` và `visualization/eda_plots.py`.
- Viết `pipelines/01_prepare_data.py` và `pipelines/02_run_eda.py`.
- **Nghiệm thu:** Chạy thành công trên dữ liệu thật (hoặc fixture test) sinh `splits.parquet`, `labels_full.npz`, `label_space.json` và bộ biểu đồ `results/eda/`.

### Phase 2 — Feature Extraction & Base Model Training (Nested OOF)
- Triển khai `features/` (`prob_stats.py`, `embedding_pca.py`, `taxonomy.py`, `state_builder.py`) kèm test kiểm tra không rò rỉ dữ liệu (chỉ fit trên train fold).
- Triển khai `models/` (`mlp.py`, `losses.py`: BCE, ASL, Soft-F1) và `training/` (`trainer.py`, `nested_oof.py`, `checkpoints.py`).
- Viết `pipelines/03_train_base_models.py`.
- **Nghiệm thu:** Test integration chạy 2 outer × 2 inner fold trên dữ liệu giả lập không lỗi, VRAM/RAM được dọn sạch, xuất đúng định dạng OOF & outer-test predictions.

### Phase 3 — Hệ thống Baselines đối chứng
- Triển khai `baselines/` (`reference.py`: Naive & kNN; `thresholds.py`: Global, Per-class, Per-depth; `oracle.py`; `supervised_policy.py`).
- Triển khai hàm quy đổi điểm số `rl/calibration.py` dùng chung.
- Viết `pipelines/04_run_baselines.py`.
- **Nghiệm thu:** Unit test chứng minh `oracle.py` tìm đúng $\tau^*_i$ tính bằng tay; mọi phương pháp ngưỡng đều đi qua `calibration` + `propagate_max` + `weighted_fmax`.

### Phase 4 — Phân hệ Học tăng cường (RL)
- Triển khai đầy đủ `src/rl_f1max/rl/` (`action_space.py`, `reward.py`, `environment.py`, `policy_network.py`, `reinforce.py`, `trainer.py`).
- Viết `pipelines/05_train_rl_policy.py` hỗ trợ cả Action A, Action B và toàn bộ cấu hình ablation.
- **Nghiệm thu:**
  - Unit test đối chiếu `reward.py` vector hóa với vòng lặp tính tay trên 4–8 protein giả lập (cả có và không có TPR).
  - Unit test kiểm tra gradient chạy qua `BetaPolicyNetwork` và `REINFORCE` không NaN/Inf.
  - Xác nhận checkpoint được chọn theo **OOF $F_{\max}$** chứ không theo reward.

### Phase 5 — Đánh giá, Bootstrap & Xuất báo cáo bài báo
- Mở rộng `evaluation/fmax.py` (hỗ trợ top-K scores với full ground truth), triển khai `evaluation/bootstrap.py`, `metrics.py`, `tables.py`.
- Triển khai `visualization/training_plots.py`, `policy_plots.py`, `evaluation_plots.py`.
- Viết `pipelines/06_evaluate_and_report.py`.
- **Nghiệm thu:** Test `fmax.py` tiếp tục khớp `cafaeval` đến `1e-6`; test `bootstrap.py` cho khoảng tin cậy hợp lý và tái lập theo seed; sinh đủ Bảng 1–3 và Hình 2–3.

### Phase 6 — Tích hợp End-to-End & (Tùy chọn) Suy luận tập Test
- Viết `tests/integration/test_end_to_end.py` chạy trọn vẹn toàn bộ pipeline (Data → Base Model → Baselines → RL → Evaluation → Tables/Plots) trên tập giả lập nhỏ trong dưới 30 giây.
- (Khi cần nộp Kaggle) Triển khai `pipelines/07_predict_submission.py`.

---

## 2. Quản lý thực nghiệm & Tái lập kết quả (Reproducibility)

Mỗi lần chạy bất kỳ pipeline nào (từ `03` đến `06`) đều phải tạo một thư mục kết quả riêng trong `results/runs/<experiment_name>/<timestamp>_seed<s_id>/` chứa:
- `config_resolved.yaml`: Toàn bộ cấu hình đã giải quyết (kể cả override CLI).
- `manifest.json`: `git_commit`, `git_dirty`, `seed`, `python_version`, `torch_version`, `device`, `start_time`, `end_time`, `tuning_trial_count` (ghi lại số lần thử siêu tham số để đảm bảo công bằng giữa RL và baseline).
- `metrics.json` & `history.csv`: Toàn bộ chỉ số theo từng bước / fold.

---

## 3. Quy chuẩn mã nguồn & Kiểm thử

1. **Môi trường duy nhất:** Luôn dùng `uv run ...` và `uv add` (khi có sự đồng ý của người dùng). Không tạo `requirements.txt` hay môi trường conda riêng.
2. **Lint & Format:** Tuân thủ tuyệt đối cấu hình `[tool.ruff]` trong `pyproject.toml`:
   - Line length tối đa `100`.
   - Type annotations đầy đủ (`ANN`) và Google-style docstrings (`D`) cho toàn bộ `src/` và `pipelines/`.
   - Thư mục `tests/` được miễn `D` và `ANN`.
3. **Vector hóa & Hiệu năng:**
   - Cấm vòng lặp Python theo từng protein trong `reward.py`, `oracle.py`, `fmax.py`, `go_graph.py`.
   - Ma trận nhãn lớn giữ ở `scipy.sparse.csr_matrix`.
   - Gọi `torch.cuda.empty_cache()` giữa các fold và xử lý theo block/batch để chạy ổn định trên 4 GB VRAM / 8 GB RAM.
4. **Quy tắc an toàn:**
   - Không sửa hoặc xóa `dataset/`, `data/embeddings/`, và các kết quả đã chốt trong `results/paper/`.
   - Luôn hỏi người dùng trước khi xóa checkpoint, ghi đè file kết quả đã có, đổi logic split/lan truyền nhãn, hoặc thêm thư viện ngoài.
