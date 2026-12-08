# AGENT.md — Sổ tay Vận hành, Tinh chỉnh & Thực nghiệm Tự động trên GPU cho RL-F1Max

Tài liệu này là **Quy trình Vận hành Chuẩn (Standard Operating Procedure — SOP)** dành cho đội AI Agent làm việc trong kho mã nguồn **RL-F1Max**. Mục tiêu là cho phép AI Agent tự khởi chạy, vận hành liên tục trên GPU (GTX 1650 4 GB VRAM / 8 GB RAM), tinh chỉnh siêu tham số có kỷ luật, chẩn đoán gốc rễ khi kết quả chưa đạt, và tạo ra bộ bằng chứng thực nghiệm đạt chuẩn công bố **tạp chí khoa học hạng Q2** trên bài toán **CAFA 6**.

> **Tài liệu bắt buộc đọc trước khi hành động:** [README.md](https://www.google.com/search?q=./README.md) và toàn bộ tài liệu kiến trúc trong [docs/README.md](https://www.google.com/search?q=./docs/README.md) (`01_architecture_and_structure.md` → `05_evaluation_and_visualization.md`).

---

## 0. Nhiệm vụ Tổng thể, Điều kiện Hoàn thành & Giới hạn Tự động hóa

### 0.1. Nhiệm vụ
Khi được giao việc trong kho mã này mà không có chỉ định khác, nhiệm vụ mặc định là **chạy toàn bộ thực nghiệm end-to-end** (Stage 1 → Stage 6, đủ 3 nhánh × 3 loss × 3 seed), rồi **dừng và báo cáo** cho người dùng. Agent không tự mở rộng phạm vi (không sửa thuật toán, không đổi giả thuyết, không viết bài báo).

### 0.2. Trình tự bắt buộc
| Pha | Việc phải làm | Điều kiện qua pha |
|---|---|---|
| P0 | Đọc `README.md`, `docs/01`–`05`, mục 1–9 của tài liệu này. Chạy mục 2 (Pre-Flight). | Mọi kiểm tra Pre-Flight đạt. Thiếu embedding thì xem 0.4 |
| P1 | Stage 1, Stage 2 (mục 4). | Qua cổng kiểm định của từng Stage |
| P2 | Stage 3 pilot (MFO, `mlp_bce`, seed 0) rồi đối chiếu ngưỡng mục 1.2. | Đạt "Tối thiểu chấp nhận". Nếu không, làm HPO mục 5 hoặc chẩn đoán mục 6 |
| P3 | Stage 3 đầy đủ theo ma trận mục 4. | Có `metrics.csv` (dòng `base_raw`) cho đủ 9 tổ hợp nhánh × loss × 3 seed |
| P4 | Stage 4A, 4B theo ma trận mục 4. | Có `metrics.csv` cho mọi run trong ma trận |
| P5 | Stage 5 (`06_evaluate_and_report.py`). | Có Bảng 1–3 và các hình do pipeline sinh ra |
| P6 | Điền checklist mục 10; ghi rõ mục nào chưa đạt. | Báo cáo cuối (0.5) |

### 0.3. Điều kiện kết thúc
Dự án chỉ được coi là xong khi cả hai điều sau đúng:
1. Mọi ô trong ma trận mục 4 đã chạy, hoặc có dòng `experiment_ledger.csv` giải thích vì sao không chạy được.
2. Báo cáo cuối (0.5) đã gửi cho người dùng.

Số liệu không đạt ngưỡng Q2 **không** phải lý do để chạy lặp vô hạn. Làm theo mục 5 (HPO có ngân sách) rồi mục 6 (chẩn đoán), sau đó dừng và báo cáo trung thực theo mục 1.3. Mọi số trong báo cáo phải trích từ file do pipeline sinh ra.

### 0.4. Điểm phải dừng và hỏi người dùng (ngoài mục 9)
- **Chưa có embedding** trong `data/embeddings/`. Repo không có script sinh embedding và việc sinh cần thêm thư viện (`transformers`, `fair-esm`...), thuộc nhóm cần phê duyệt ở mục 9. Agent không tự bịa hay thay bằng dữ liệu giả.
- Thiếu `dataset/` hoặc `mmseqs2` (nếu cần chạy phân cụm).
- Dung lượng đĩa trống dưới 35 GB (mục 2.3).

### 0.5. Báo cáo cuối
Gồm: bảng kết quả 3 nhánh + Mean + Coverage so với ngưỡng mục 1.2 cho H1/H2/H3; danh sách run đã chạy hoặc thất bại; các mục checklist mục 10 chưa đạt; các bước thủ công đã làm (0.6); số giờ GPU ước tính.

### 0.6. Việc code hiện **chưa** tự động hóa (Agent phải làm tay hoặc báo người dùng)
| Việc | Thực trạng | Cách xử lý |
|---|---|---|
| `experiment_ledger.csv` | Không script nào ghi file này | Agent tự nối thêm 1 dòng (16 cột, mục 3.4) sau mỗi lệnh chạy, bằng shell `>>` |
| Resume khi bị ngắt | Pipeline không tự bỏ qua fold đã xong | Agent kiểm tra thủ công trước khi chạy lại (mục 3.3) |
| `tuning_trial_count` trong `manifest.json` | Pipeline không ghi trường này | Ghi vào ledger (cột `tuning_trial_id`) và nêu trong báo cáo cuối |
| Hình 1 (sơ đồ kiến trúc) | Không có code sinh hình | Báo người dùng, không tự vẽ rồi coi như số liệu thật |
| Hình 3 (`--tau-npy`, `--truth-npy`) | Không script nào sinh `truth.npy` | Chỉ chạy khi người dùng đồng ý một bước dựng `truth` từ `labels_full.npz`; nếu không, ghi "chưa có" trong báo cáo |
| Chọn cấu hình tốt nhất sau HPO | Không có công cụ HPO tự động | Agent sửa YAML từng trial, chạy trên Outer Fold 0 / Seed 0 và ghi ledger (mục 5) |

---

## 1. Hiến chương Nhiệm vụ & Ngưỡng Nghiệm thu hướng tới Bài báo Q2

### 1.1. Câu hỏi nghiên cứu & Trách nhiệm cốt lõi của AI Agent
Mọi thực nghiệm trong dự án phải phục vụ trực tiếp việc kiểm định 3 giả thuyết khoa học trên **CAFA 6** (3 nhánh **BPO, CCO, MFO**, độ đo **IA-weighted $F_{\max}$** khớp `cafaeval` $\le 10^{-6}$, đánh giá trên **toàn bộ nhãn thật đã lan truyền**):
- **H1 (Hiệu quả của ngưỡng động):** Chính sách chọn ngưỡng theo protein (Action A) hoặc theo protein × nhóm độ sâu GO (Action B) cho $F_{\max}$ cao hơn ngưỡng toàn cục (`Global τ`) và ngưỡng theo lớp (`Per-class τ`) trên cùng một mô hình nền.
- **H2 (Đóng góp thực chất của Học tăng cường):** Chính sách RL (`REINFORCE` với phân phối Beta) đạt kết quả vượt trội hoặc ngang bằng **Hồi quy có giám sát tới ngưỡng Oracle (`Supervised Oracle Regression`)** khi dùng cùng trạng thái, cùng kiến trúc mạng và cùng ngân sách tinh chỉnh.
- **H3 (Tính bổ trợ qua hàm mất mát):** Lợi ích của chính sách ngưỡng hậu kỳ vẫn tồn tại khi đổi hàm mất mát của mô hình nền từ `BCE` sang `Asymmetric Loss (ASL)` và `IA-weighted Soft-F1`.

### 1.2. Hệ thống Ngưỡng Nghiệm thu Q2 (Multi-Tier Quality Gates)

Mọi số liệu trong bảng dưới đây áp dụng cho thiết lập chuẩn **split cố định theo cụm MMseqs2 (`--min-seq-id 0.3`)**, **5 outer folds × 3 seeds (`0, 1, 2`)**, sử dụng embedding mô hình ngôn ngữ protein (**ESM-2 650M** hoặc **ProtT5-XL-U50**).

| Tiêu chí đánh giá | Cảnh báo đỏ (STOP & Chẩn đoán) | Tối thiểu chấp nhận (Min Q2) | Mục tiêu chuẩn Q2 (Target) | Mức mạnh (Strong Q2 / Q1) |
|---|---|---|---|---|
| **Base MLP — MFO $F_{\max}$** | $< 0.46$ | $\ge 0.50$ | $\ge 0.53$ | $\ge 0.57$ |
| **Base MLP — CCO $F_{\max}$** | $< 0.52$ | $\ge 0.56$ | $\ge 0.59$ | $\ge 0.63$ |
| **Base MLP — BPO $F_{\max}$** | $< 0.33$ | $\ge 0.36$ | $\ge 0.39$ | $\ge 0.43$ |
| **Base MLP — Mean 3 nhánh** | $< 0.44$ | $\ge 0.47$ | $\ge 0.50$ | $\ge 0.54$ |
| **Base MLP vs. kNN (trên cụm $\le 30\%$)** | MLP $\le$ kNN | MLP $>$ kNN ($+0.010$) | MLP $>$ kNN ($+0.020$) | MLP $>$ kNN ($+0.035$) |
| **H1: RL vs. Global $\tau$** | $\Delta < +0.002$ hoặc CI cắt `0` trên cả 3 nhánh | $\Delta \ge +0.004$ trên Mean; CI $> 0$ ở $\ge 2/3$ nhánh | $\Delta \ge +0.008$ trên Mean; CI $> 0$ (`p < 0.01`) trên cả 3 nhánh | $\Delta \ge +0.012$ trên Mean; CI $> 0$ (`p < 0.002`) trên cả 3 nhánh |
| **H1: RL vs. Per-class $\tau$** | Per-class $>$ RL ở $\ge 2/3$ nhánh | RL $>$ Per-class ($\Delta \ge +0.004$) & std fold thấp hơn | RL $>$ Per-class ($\Delta \ge +0.008$) & CI $> 0$ | RL $>$ Per-class ($\Delta \ge +0.015$) & CI $> 0$ |
| **H2: RL vs. Supervised Oracle** | Oracle $>$ RL có ý nghĩa thống kê (`CI < 0`) | RL $\ge$ Oracle trên Mean (chênh lệch $\ge 0.000$ hoặc thắng rõ ở protein khó) | RL $>$ Oracle ($\Delta \ge +0.003$, 95% CI $> 0$ trên $\ge 1$ nhánh hoặc Mean) | RL $>$ Oracle ($\Delta \ge +0.005$, 95% CI $> 0$ trên $\ge 2/3$ nhánh) |
| **H3: RL trên ASL & Soft-F1** | Lợi ích RL $\le 0$ trên cả ASL và Soft-F1 | $\Delta > +0.002$ trên ít nhất ASL hoặc Soft-F1 | $\Delta \ge +0.004$ trên cả ASL và Soft-F1 (CI $> 0$) | $\Delta \ge +0.007$ trên cả ASL và Soft-F1 |
| **Chống Reward Hacking (Coverage)** | Coverage $< 0.90$ hoặc giảm $> 3.0\%$ điểm so với Global | Coverage $\ge 0.94$ & giảm $\le 2.0\%$ điểm | Coverage $\ge 0.96$ & giảm $\le 1.0\%$ điểm | Coverage $\ge 0.98$ (gần bằng Global $\tau$) |
| **Độ ổn định 3 seeds (`0, 1, 2`)** | `std > 0.010` hoặc có seed NaN | `std <= 0.006` | `std <= 0.004` | `std <= 0.002` |
| **Độ phủ IA của Top-K (Data Gate)** | BPO $< 0.65$ hoặc MFO/CCO $< 0.75$ | BPO $\ge 0.70$, MFO/CCO $\ge 0.80$ | BPO $\ge 0.75$, MFO/CCO $\ge 0.85$ | BPO $\ge 0.80$, MFO/CCO $\ge 0.90$ |

### 1.3. Nguyên tắc Trung thực Khoa học (Negative-Result Protocol)
- **Tuyệt đối không được** nới lỏng chia cụm MMseqs2, rò rỉ dữ liệu từ outer test, cherry-pick 1 seed đẹp, hay cắt bớt nhãn thật ngoài top-K chỉ để đẩy điểm vượt ngưỡng Q2.
- Nếu sau toàn bộ chu trình HPO (Mục 5) và Chẩn đoán 5 tầng (Mục 6) mà **H2 không thắng có ý nghĩa thống kê** (ví dụ Supervised Oracle ngang bằng RL), Agent phải giữ nguyên số liệu trung thực và lập báo cáo phân tích sâu (phân tách theo độ khó protein, độ sâu GO, chi phí tính toán, độ nhạy với nhiễu nhãn) để nhóm tác giả định vị bài báo theo hướng *empirical study / critical comparison* — hoàn toàn có giá trị công bố Q2 nếu thí nghiệm chặt chẽ.

---

## 2. Kiểm tra Sức khỏe Hệ thống trước khi Chạy (Pre-Flight Checklist)

Trước khi khởi chạy bất kỳ chuỗi thực nghiệm GPU nào, AI Agent bắt buộc chạy lần lượt 4 kiểm tra sau và dừng ngay nếu có bước thất bại:

### 2.1. Kiểm tra môi trường & chất lượng mã nguồn
```bash
# 1. Xác nhận GPU, driver CUDA và VRAM trống
nvidia-smi

# 2. Xác nhận PyTorch nhìn thấy GPU và kiến trúc Turing (sm_75) hoạt động bình thường
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

# 3. Xác nhận toàn bộ lint, format và 42+ unit/integration tests (gồm đối chiếu cafaeval)
uv run ruff check . && uv run ruff format --check .
uv run pytest -q
```

### 2.2. Kiểm tra toàn vẹn dữ liệu gốc & Embedding đầu vào
Chạy script kiểm định nhanh (chỉ đọc) trước Stage 1 & Stage 3:
- **Dữ liệu gốc (`dataset/`):** Xác nhận đủ 6 tệp (`Train/go-basic.obo`, `Train/train_terms.tsv`, `Train/train_sequences.fasta`, `Train/train_taxonomy.tsv`, `IA.tsv`, `Test/testsuperset.fasta`).
- **Embedding (`data/embeddings/`):**
  1. Tồn tại file `.npy`, file ID tương ứng và file `metadata.json` (ghi rõ tên mô hình, pooling, độ dài cắt chuỗi).
  2. Không chứa bất kỳ giá trị `NaN` hoặc `Inf`.
  3. Tỷ lệ vector có L2-norm $< 10^{-6}$ bằng `0%`.
  4. 100% `protein_id` trong `data/processed/splits.parquet` đều có trong file ID của embedding.

### 2.3. Ước lượng dung lượng đĩa cứng trước khi chạy Nested OOF
Mỗi ma trận `oof_probs.npy` cho 82.404 protein × 1.500 term (BPO, `float32`) có dung lượng khoảng:
- 1 outer fold train (4/5 dữ liệu): $65{,}923 \times 1{,}500 \times 4\text{ bytes} \approx 395\text{ MB}$.
- 5 outer folds × 1 seed × 1 loss (BPO): $\approx 2.0\text{ GB}$ (CCO/MFO mỗi nhánh $\approx 0.65\text{ GB}$).
- 3 seeds × 3 losses × 3 nhánh: tổng cộng khoảng **25–30 GB** cho `data/oof_predictions/`.
- **Quy tắc bắt buộc:** Kiểm tra `df -h` trước khi chạy Stage 3. Nếu dung lượng trống $< 35\text{ GB}$, ưu tiên chạy xong từng nhánh hoặc báo người dùng trước khi bắt đầu.

---

## 3. Vận hành Liên tục trên GPU GTX 1650 (4 GB VRAM / 8 GB RAM)

### 3.1. Ma trận cấu hình tài nguyên an toàn theo từng nhánh

| Nhánh | Số term Top-K | `batch_size` mặc định | `eval_batch_size` | `use_amp` | `num_workers` | VRAM ước tính |
|---|---:|---:|---:|:---:|---:|---:|
| `biological_process` (BPO) | 1500 | 256 (fallback 128 → 64) | 512 (fallback 256) | `true` | `0` | 1.8 – 2.8 GB |
| `cellular_component` (CCO) | 500 | 256 (fallback 128) | 512 | `true` | `0` | 1.0 – 1.6 GB |
| `molecular_function` (MFO) | 500 | 256 (fallback 128) | 512 | `true` | `0` | 1.0 – 1.6 GB |

### 3.2. Quy tắc thực thi hàng đợi & chống xung đột GPU
1. **Tuyệt đối chạy tuần tự (Single-GPU Queue):** Không bao giờ khởi chạy song song 2 tiến trình PyTorch trên cùng 1 GPU 4 GB.
2. **Thứ tự ưu tiên theo nhánh:** Luôn chạy theo thứ tự **`molecular_function` (MFO) → `cellular_component` (CCO) → `biological_process` (BPO)**. MFO và CCO nhẹ và hội tụ nhanh hơn BPO 3×, giúp phát hiện sớm lỗi cấu hình hoặc lỗi dữ liệu trước khi tốn nhiều giờ trên BPO.
3. **Dọn bộ nhớ cưỡng bức:** Đảm bảo `cleanup_memory()` (`gc.collect()` + `torch.cuda.empty_cache()`) luôn chạy giữa các fold và giữa các seed.
4. **Giám sát nhiệt độ & VRAM:** Giữa mỗi giai đoạn lớn, ghi nhận `nvidia-smi --query-gpu=memory.used,temperature.gpu,utilization.gpu --format=csv,noheader`. Nếu nhiệt độ GPU $> 85^\circ\text{C}$ liên tục, chèn khoảng nghỉ 30 giây giữa các outer fold.

### 3.3. Cơ chế Tự động Phục hồi Sự cố (Failure & OOM Recovery Matrix)

| Sự cố phát hiện | Dấu hiệu nhận biết | Hành động tự động của AI Agent | Khi nào phải DỪNG & hỏi người dùng |
|---|---|---|---|
| **CUDA Out of Memory** | `torch.cuda.OutOfMemoryError` | Giảm `batch_size` một nấc (`256→128→64`), giảm `eval_batch_size` (`512→256`), gọi `cleanup_memory()`, ghi chú vào `experiment_ledger.csv` và chạy lại fold bị ngắt. | Đã giảm tới `batch_size=32` mà vẫn OOM. |
| **System RAM OOM / Killed** | Exit code `137` (`SIGKILL`) | Kiểm tra `mmap=True` đã bật cho embeddings chưa, giảm `_BLOCK_ROWS` hoặc xử lý từng outer fold tách tiến trình (subprocess) để OS thu hồi RAM hoàn toàn. | Vẫn bị `SIGKILL` khi chạy riêng từng fold với `mmap=True`. |
| **NaN / Inf trong Loss hoặc Gradient** | `loss=nan`, `grad_norm=inf` | Giảm `lr` xuống một nửa (`1e-3→5e-4`), kiểm tra `grad_clip=1.0`, kiểm tra `init_prior_bias=true`; với `Soft-F1` thử tắt `use_amp` (chạy `fp32`). | Vẫn NaN sau 2 lần giảm `lr` ở `fp32` (nghi lỗi dữ liệu đầu vào). |
| **RL Reward Hacking (Coverage sụt)** | `val_coverage < 0.90` | Loại bỏ cấu hình khỏi danh sách ứng viên, giảm `tau_max` (`0.95→0.85`), tăng `entropy_coef`, tăng `init_concentration`. | Coverage vẫn $< 0.92$ trên mọi cấu hình RL. |
| **Mất điện / Ngắt tiến trình giữa chừng** | Thiếu `metrics.csv` hoặc thiếu `outer_4` | Pipeline không tự resume. Agent kiểm tra `results/runs/<run>/seed_<s>/metrics.csv` có đủ 5 dòng `outer_fold` chưa. Seed nào đủ thì bỏ qua, seed nào thiếu thì chạy lại cả seed đó bằng `--seeds` (Stage 3) hoặc `--seed` (Stage 4, 5). Ghi đè file đã có cần xin phép (mục 9). | File `.npy` hoặc `.pt` bị hỏng (corrupted EOF) cần xóa để chạy lại. |

### 3.4. Chuẩn Sổ cái Thực nghiệm (`results/runs/experiment_ledger.csv`)
Code không tự ghi file này. Agent tự nối dòng bằng shell sau mỗi lệnh chạy (lấy `val_oof_fmax`, `test_fmax_mean`... từ `metrics.csv` / `inner_metrics.csv`; để trống ô chưa có). Mọi lần chạy (kể cả trial thất bại hoặc bị OOM) **phải** được ghi 1 dòng nối tiếp (append-only, không xóa dòng cũ) vào `results/runs/experiment_ledger.csv` với đúng 16 cột:
```text
timestamp_utc,stage,experiment,namespace,seed,outer_folds,config_path,tuning_trial_id,val_oof_fmax,val_oof_cov,test_fmax_mean,test_fmax_std,test_cov_mean,runtime_sec,peak_rss_mb,status_notes
```
Trước khi đề xuất một trial HPO mới, AI Agent **bắt buộc đọc `experiment_ledger.csv`** để không chạy trùng cấu hình đã thử và để xác định hướng dịch chuyển siêu tham số có cơ sở.

---

## 4. Hàng đợi Thực nghiệm Đầy đủ (Master Execution Queue: Stage 1 → Stage 6)

### Stage 1 — Tiền xử lý dữ liệu & Cố định Split (Chạy 1 lần duy nhất)
```bash
uv run python pipelines/01_prepare_data.py --config configs/data.yaml
```
*(Nếu đã chạy MMseqs2 trước đó, truyền `--clusters data/processed/mmseqs/train_cluster.tsv`.)*

**Cổng kiểm định Stage 1 (Bắt buộc Pass trước khi qua Stage 2):**
- [ ] `data/processed/labels_full.npz` có số hàng khớp `protein_ids.npy` và kiểu dữ liệu `bool` CSR.
- [ ] `data/processed/splits.parquet` có đủ `outer_fold` (`0..4`) và `inner_fold_0..4`; **0 cụm bị chia cắt** giữa các fold; chênh lệch số lượng protein giữa fold lớn nhất và nhỏ nhất $< 10\%$.
- [ ] `data/processed/label_space.json` cho cả 3 nhánh đều đóng theo tổ tiên (`propagate_max` không báo lỗi) và `ia_coverage_annotations` đạt ngưỡng Mục 1.2.

### Stage 2 — Phân tích Khám phá Dữ liệu & Trực quan hóa (EDA Gate)
```bash
uv run python pipelines/02_run_eda.py --config configs/eda.yaml
```
**Cổng kiểm định Stage 2:** Xác nhận đã sinh đủ `labels_per_protein`, `ia_by_depth`, `topk_ia_coverage`, `split_diagnostics` và `eda_summary.json` trong `results/eda/`. Kiểm tra `ia_by_depth` xác nhận trọng số IA tăng theo độ sâu GO (cơ sở cho Action Space B) và kiểm tra số term trong mỗi depth bin không bị rỗng.

### Biến dùng chung cho Stage 3–5
```bash
EMB=data/embeddings/<emb>.npy          # thay bằng file thật
IDS=data/embeddings/<ids>.txt
NS_LIST="molecular_function cellular_component biological_process"   # thứ tự MFO → CCO → BPO
LOSS_LIST="bce asl soft_f1"                                         # thứ tự BCE → ASL → Soft-F1
```
Tên `base_model` bằng `experiment_name` trong `configs/models/mlp_<loss>.yaml` (`mlp_bce`, `mlp_asl`, `mlp_soft_f1`). Thư mục OOF là `data/oof_predictions/mlp_<loss>_<namespace>`. Mọi lệnh chạy tuần tự, sau mỗi lệnh ghi 1 dòng vào `experiment_ledger.csv` (mục 3.4).

### Stage 3 — Huấn luyện Mô hình Nền (Nested OOF 5×4 folds × 3 seeds)
**Pilot trước (bắt buộc):** `mlp_bce` + `molecular_function` + seed `0`. Đối chiếu `inner_metrics.csv` và dòng `base_raw` trong `metrics.csv` với ngưỡng mục 1.2. Chưa đạt thì HPO Base Model (mục 5) trước khi nhân lên 3 seeds.

**Chạy đầy đủ (9 tổ hợp, mỗi tổ hợp 3 seeds):**
```bash
for NS in ${NS_LIST}; do
  for LOSS in ${LOSS_LIST}; do
    uv run python pipelines/03_train_base_models.py \
      --config configs/models/mlp_${LOSS}.yaml \
      --embeddings ${EMB} --embedding-ids ${IDS} \
      --namespace ${NS} --seeds 0 1 2
  done
done
```
Không dùng `--save-checkpoints` (chỉ cần khi suy luận trên dữ liệu mới, dự án không nộp Kaggle).

### Stage 4A — Toàn bộ Baselines đối chứng (Reference + Post-hoc + Supervised Oracle)
Chạy cho cả 3 loss (Bảng 1 và H3 cần đủ), 3 nhánh, 3 seeds. Mỗi lệnh tạo 6 baseline: Naive, kNN, Global, Per-class, Per-depth, Supervised Oracle.
```bash
for NS in ${NS_LIST}; do
  for LOSS in ${LOSS_LIST}; do
    for SEED in 0 1 2; do
      uv run python pipelines/04_run_baselines.py \
        --oof-dir data/oof_predictions/mlp_${LOSS}_${NS} \
        --embeddings ${EMB} --embedding-ids ${IDS} \
        --namespace ${NS} --seed ${SEED}
    done
  done
done
```

### Stage 4B — Phân hệ Học tăng cường (RL Main + H3 + Full Ablation Suite)
Ma trận thực nghiệm bài báo:
1. **Chính sách chính, `MLP + BCE`, 3 nhánh × 3 seeds:** Action B (`reinforce_depth.yaml`, run `rl_depth`) và Action A (`reinforce_scalar.yaml`, run `rl_scalar`).
2. **H3, `MLP + ASL` và `MLP + Soft-F1`, 3 nhánh × 3 seeds:** Action B (và Action A nếu Action A thắng ở nhánh đó).
3. **Ablation, `MLP + BCE`, 3 nhánh × 3 seeds:** 5 cờ `--ablation`: `no_tpr_reward`, `action_scalar`, `no_embedding_pca`, `no_taxon`, `no_entropy_bonus`.

```bash
# (1) và (2): Action B trên cả 3 loss; Action A chỉ trên BCE
for NS in ${NS_LIST}; do
  for LOSS in ${LOSS_LIST}; do
    for SEED in 0 1 2; do
      uv run python pipelines/05_train_rl_policy.py \
        --config configs/rl/reinforce_depth.yaml \
        --oof-dir data/oof_predictions/mlp_${LOSS}_${NS} \
        --embeddings ${EMB} --embedding-ids ${IDS} --namespace ${NS} --seed ${SEED}
    done
  done
  for SEED in 0 1 2; do
    uv run python pipelines/05_train_rl_policy.py \
      --config configs/rl/reinforce_scalar.yaml \
      --oof-dir data/oof_predictions/mlp_bce_${NS} \
      --embeddings ${EMB} --embedding-ids ${IDS} --namespace ${NS} --seed ${SEED}
  done
done

# (3) Ablation trên BCE
for NS in ${NS_LIST}; do
  for ABL in no_tpr_reward action_scalar no_embedding_pca no_taxon no_entropy_bonus; do
    for SEED in 0 1 2; do
      uv run python pipelines/05_train_rl_policy.py \
        --config configs/rl/reinforce_depth.yaml --ablation ${ABL} \
        --oof-dir data/oof_predictions/mlp_bce_${NS} \
        --embeddings ${EMB} --embedding-ids ${IDS} --namespace ${NS} --seed ${SEED}
    done
  done
done
```
**Thứ tự ưu tiên khi thiếu thời gian GPU:** hoàn tất (1) và Stage 4A của `mlp_bce` trước, rồi (2) cho H3, rồi (3).

### Stage 5 — Tổng hợp, Paired Bootstrap ($N = 1000$) & Xuất Tài nguyên Bài báo
```bash
uv run python pipelines/06_evaluate_and_report.py \
  --config configs/evaluation.yaml \
  --rl-run mlp_bce__rl_depth_molecular_function \
  --rl-run mlp_bce__rl_depth_cellular_component \
  --rl-run mlp_bce__rl_depth_biological_process
# Mặc định: tự glob results/runs/*/seed_*/metrics.csv, đọc `comparisons` trong configs/evaluation.yaml
# và gộp điểm theo outer fold của từng seed. Thêm --infer-comparisons để so mọi rl_* với
# global_tau / per_class_tau / supervised_oracle cùng base model; --skip-bootstrap để bỏ bootstrap.
# Hình 3 (--tau-npy, --truth-npy) và Hình 1: xem mục 0.6, chưa tự động.
```
Đầu ra: `results/paper/tables/` (Bảng 1–3) và `results/paper/figures/` (Hình 2, đường học base model, coverage vs Fmax, PR curves, bootstrap forest). Agent đọc log của lệnh để biết cặp so sánh nào bị bỏ qua vì thiếu run, rồi chạy bù trước khi tuyên bố xong.

---

## 5. Chiến lược Tinh chỉnh Siêu tham số Liên tục (Iterative HPO Playbook)

### 5.1. Luật thép khi tinh chỉnh (Anti-Leakage & Budget Parity)
1. **Cô lập tuyệt đối Outer Test:** Toàn bộ quá trình HPO **chỉ được chấm điểm bằng `val_oof_fmax` trên inner validation của Outer Fold 0, Seed 0** (tập `inner_fold_0 == 0`). Outer test folds `0..4` bị khóa kín cho tới khi YAML tối ưu được chốt.
2. **Ngân sách ngang bằng (Strict Budget Parity):**
   - `RL Policy (Action A/B)`: tối đa **16 trials / nhánh**.
   - `Supervised Oracle Regression`: tối đa **16 trials / nhánh** (cùng kiến trúc thân mạng `hidden_dims` và `dropout` với RL).
   - `Per-class τ` & `Per-depth τ`: tối đa **16 trials / nhánh** (quét shrinkage / max_delta / temperature).
   - Ghi chính xác `tuning_trial_count` vào `manifest.json` của lần chạy chính thức.
3. **Chiến lược 3 Đợt (3-Wave Structured Search):**
   - **Wave 1 — Thăm dò trục chính (6 trials):** Quét 1 yếu tố tại một thời điểm (One-Factor-at-a-Time) trên các tham số có độ nhạy cao nhất.
   - **Wave 2 — Tinh lọc tổ hợp mạnh (6 trials):** Kết hợp Top-2 cấu hình tốt nhất của Wave 1 và tinh chỉnh các tham số điều chuẩn/thăm dò.
   - **Wave 3 — Hiệu chỉnh nhiệt độ & độ nhạy (4 trials):** Quét `temperature T` và kiểm tra độ ổn định coverage.
4. **Quy tắc dừng sớm HPO:** Nếu 4 trials liên tiếp trong cùng một Wave cho mức tăng `val_oof_fmax < +0.0005`, dừng Wave đó ngay để tiết kiệm giờ GPU.

### 5.2. Không gian tìm kiếm cho Mô hình Nền (`configs/models/*.yaml`)

| Tham số | Giá trị mặc định | Lưới tìm kiếm khuyến nghị | Ghi chú vận hành |
|---|---|---|---|
| `hidden_dims` | `[1024, 512]` | `[512, 256]`, `[1024, 512]`, `[1536, 768]`, `[1024, 512, 256]` | BPO thường cần mạng rộng hơn CCO/MFO |
| `dropout` | `0.3` | `0.2`, `0.3`, `0.4`, `0.5` | Tăng nếu val loss tăng sớm sau epoch 8 |
| `norm` | `layer` | `layer`, `batch` | `layer` ổn định hơn khi `batch_size <= 64` |
| `lr` | `1e-3` | `3e-4`, `5e-4`, `1e-3`, `2e-3` | `Soft-F1` thường cần `3e-4` đến `5e-4` |
| `weight_decay` | `1e-4` | `1e-5`, `1e-4`, `5e-4`, `1e-3` | Tăng mạnh nếu overfitting trên MFO/CCO |
| `init_prior_bias` | `true` | Luôn giữ `true` | Tránh sụp đổ epoch 1 của `Soft-F1` và `ASL` |
| **ASL:** `gamma_neg` | `4.0` | `2.0`, `3.0`, `4.0`, `6.0` | `gamma_neg` quá cao có thể đẩy xác suất quá sát 1 |
| **ASL:** `clip` | `0.05` | `0.02`, `0.05`, `0.10` | Giảm xuống `0.02` nếu precision thấp |
| **Soft-F1:** `macro_protein` | `true` | `true`, `false` | So sánh macro-protein vs micro-batch; tăng `epochs` lên `40–50` |

### 5.3. Không gian tìm kiếm cho Baselines hậu xử lý (`configs/baselines/*.yaml`)

| Phương pháp | Siêu tham số | Lưới tìm kiếm (tối đa 16 trials / nhánh) |
|---|---|---|
| **Hiệu chỉnh chung** | `temperature` ($T$) | `0.5`, `0.75`, `1.0`, `1.25`, `1.5`, `2.0` |
| **Per-class $\tau$** | `shrinkage_strength` | `10.0`, `25.0`, `50.0`, `100.0` |
| **Per-class $\tau$** | `min_positives` | `10`, `15`, `25`, `50` |
| **Per-class $\tau$** | `max_delta` | `0.10`, `0.15`, `0.20`, `0.30` |
| **Per-depth $\tau$** | `grid_step`, `max_coordinate_rounds` | `grid_step` $\in \{0.02, 0.05\}$, `rounds` $\in \{2, 3, 4\}$ |
| **Supervised Oracle** | `lr`, `loss`, `oracle_grid_step` | `lr` $\in \{3\text{e-}4, 1\text{e-}3, 3\text{e-}3\}$, `loss` $\in \{\text{huber}, \text{mse}\}$, `step` $\in \{0.01, 0.02\}$ |

### 5.4. Không gian tìm kiếm cho Phân hệ Học tăng cường (`configs/rl/*.yaml`)

| Đợt (Wave) | Tham số | Lưới giá trị | Tác động kỹ thuật |
|---|---|---|---|
| **Wave 1 (Gradient & RLOO)** | `n_action_samples` | `4`, `8`, `16` | Cắt giảm phương sai policy gradient nhờ RLOO baseline |
| **Wave 1** | `lr` | `1e-4`, `3e-4`, `5e-4`, `1e-3` | Quá lớn gây dao động mạnh; quá nhỏ kẹt ở epoch 0 |
| **Wave 1** | `advantage_clip` | `3.0`, `5.0`, `null` | Chống gradient spike từ protein có 1 nhãn IA cực lớn |
| **Wave 2 (Thăm dò & Warm-start)** | `init_concentration` | `6.0`, `12.0`, `20.0` | Nhỏ = thăm dò rộng quanh $\tau_{\text{global}}$; lớn = bảo thủ |
| **Wave 2** | `entropy_coef` | `0.002`, `0.01`, `0.03` | Giữ `entropy_coef_end = 0.1 * entropy_coef` |
| **Wave 2** | `hidden_dims`, `dropout` | `[128, 64]`, `[256, 128]`; `dropout` $\in \{0.05, 0.1, 0.2\}$ | Đồng bộ kiến trúc này sang `Supervised Oracle` để giữ công bằng H2 |
| **Wave 3 (Calibration & Coverage)** | `temperature` ($T$) | `0.5`, `0.75`, `1.0`, `1.5`, `2.0` | Điều chỉnh độ dốc đường cong $s'_{ik}$ quanh mốc 0.5 |
| **Wave 3** | `tau_min, tau_max` | `[0.05, 0.95]` (hoặc `[0.10, 0.85]` nếu coverage tụt) | Ngăn chính sách đẩy $\tau_i \to 0.95$ gây bỏ trống dự đoán |

### 5.5. Bảng Ánh xạ Triệu chứng `rl_history.csv` → Chỉnh Siêu tham số Ngay lập tức

| Quan sát trong `rl_history.csv` / `test_tau.npy` | Chẩn đoán nguyên nhân | Điều chỉnh cụ thể ở trial tiếp theo |
|---|---|---|
| `best_epoch == 0` trên $\ge 3/5$ folds; `mean_tau` gần như không đổi | Chính sách quá bảo thủ quanh warm-start hoặc `lr` quá nhỏ | Giảm `init_concentration` (`12→6`), tăng `lr` (`5e-4→1e-3`), tăng `n_action_samples` (`4→8`) |
| `policy_loss` và `val_fmax` dao động hỗn loạn qua từng epoch | Phương sai REINFORCE cao hoặc `lr` quá lớn | Tăng `n_action_samples` (`4→16`), giảm `lr` (`5e-4→2e-4`), đặt `advantage_clip: 3.0`, bật `normalize_advantage: true` |
| `mean_entropy` tụt sát biên âm rất sớm (trước epoch 10) | Sụp đổ thăm dò (Premature Convergence) | Tăng `entropy_coef` (`0.01→0.03`), tăng `epochs` lên `60` |
| `mean_reward` tăng đều nhưng `val_fmax` giảm dần | Lệch mục tiêu (per-protein F1 $\neq$ dataset $F_{\max}$) hoặc reward hacking | Kiểm tra `val_coverage`; nếu giảm, hạ `tau_max` xuống `0.85`, tinh chỉnh `temperature` $T \in \{1.25, 1.5\}$, kiểm tra `use_tpr_in_reward=true` |
| `val_fmax` của Action B thấp hơn Action A dù reward cao hơn | Overfitting theo độ sâu do nhóm độ sâu lớn quá ít term | Kiểm tra số lượng term theo bin trong `label_space.json`; giảm số bin độ sâu hoặc tăng `dropout` (`0.1→0.2`) & `weight_decay` (`1e-4→5e-4`) |

---

## 6. Hệ thống Chẩn đoán Gốc rễ 5 Tầng (Khi Kết quả vẫn Dưới Ngưỡng Q2)

Nếu AI Agent đã dùng hết ngân sách HPO (Mục 5) mà chỉ số vẫn nằm trong **vùng cảnh báo đỏ (Mục 1.2)**, **tuyệt đối không chạy thêm trial mù quáng**. Thực hiện lần lượt 5 tầng chẩn đoán từ gốc đến ngọn sau:

### Tầng 1 — Kiểm toán lại Data Processing & Không gian nhãn (`data/processed/`, `results/eda/`)
1. **Kiểm toán trần Recall từ Top-K (`label_space.json`):**
   - Xem `ia_coverage_annotations`. Nếu BPO $< 0.70$ hoặc MFO/CCO $< 0.80$, mô hình bị "kịch trần" recall ngay từ khâu chọn nhãn.
   - *Đề xuất khắc phục:* Tăng `top_k` trong `configs/data.yaml` (BPO `1500 → 2500/3000`, CCO/MFO `500 → 800/1000`) và chạy lại kiểm định IA coverage.
2. **Kiểm toán phân bố nhóm độ sâu GO (`depth_bins`):**
   - Đếm số term và tổng trọng số IA trong từng bin `0, 1, 2, 3`. Nếu bin `≥7` chiếm $< 3\%$ số term (hoặc có quá ít mẫu dương), việc học ngưỡng riêng cho bin đó sẽ chỉ tạo nhiễu.
   - *Đề xuất khắc phục:* Điều chỉnh `depth_bin_edges` trong `configs/data.yaml` theo phân vị độ sâu thực tế của từng nhánh (ví dụ `[2, 4]` cho CCO/MFO và `[2, 4, 6]` cho BPO).
3. **Kiểm toán rò rỉ & mất cân bằng Split (`splits.parquet`):**
   - Kiểm tra `results/eda/split_diagnostics.png` và thống kê số nhãn dương trung bình trên mỗi outer fold.
   - Xác minh không có protein nào bị mất nhãn do sai khác định dạng ID (`sp|P12345|NAME` vs `P12345`) giữa FASTA, `train_terms.tsv`, `train_taxonomy.tsv` và embedding.
   - *(Ràng buộc an toàn: Mọi thay đổi logic tạo split hoặc lan truyền nhãn trong `pipelines/01_prepare_data.py` đều **phải xin phép người dùng trước khi sửa**.)*

### Tầng 2 — Kiểm toán Embedding & Trích xuất Trạng thái (`data/embeddings/`, `src/rl_f1max/features/`)
1. **Đánh giá sức mạnh biểu diễn của Embedding:**
   - Nếu `Base MLP` không vượt nổi ngưỡng tối thiểu Q2 (Mean $< 0.47$) ngay cả sau HPO, nút thắt nằm ở embedding đầu vào:
     - Đang dùng ESM-2 bản nhỏ (`8M`/`35M`/`150M`) → đề xuất nâng lên **ESM-2 650M (`esm2_t33_650M_UR50D`)** hoặc **ProtT5-XL-U50**.
     - Nếu đã dùng 1 trong 2 mô hình trên mà vẫn chưa đạt mục tiêu → đề xuất ghép nối chuẩn hóa L2 `concat([L2(ESM-2), L2(ProtT5)])` (giữ ở dạng `.npy` tính sẵn, không fine-tune).
2. **Kiểm toán `PolicyStateBuilder`:**
   - Kiểm tra tỷ lệ phương sai giải thích của `PCA-64` (nếu $< 35\%$ → thử `pca_dim: 128`; nếu $> 85\%$ và RL bị overfit → thử `pca_dim: 32`).
   - Kiểm tra độ phủ của `top_taxa: 32` (nếu $> 50\%$ protein rơi vào cột `other` → thử `top_taxa: 64`).
   - Kiểm tra phân bố thống kê đầu ra của `PolicyStateBuilder` có giá trị ngoại lai cực lớn ($|z| > 20$) làm bão hòa `LayerNorm` hay không.

### Tầng 3 — Kiểm toán Mô hình Nền & Lệch phân phối OOF vs. Outer Test
1. **Kiểm tra khoảng cách OOF vs. Outer Test:**
   - Trong Nested OOF, xác suất OOF sinh ra từ **1 mô hình inner**, còn xác suất outer test là **trung bình ensemble của 4 mô hình inner**. Ensemble thường có phương sai thấp hơn và xác suất ít cực đoan hơn 1 mô hình đơn.
   - *Kiểm tra:* So sánh histogram phân bố xác suất và giá trị $\tau_{\text{global}}$ tối ưu giữa `oof_probs` và `test_probs` (chỉ để chẩn đoán hậu kiểm, không dùng để fit!). Nếu phân phối lệch mạnh, tinh chỉnh nhiệt độ $T$ hoặc áp dụng Platt/temperature scaling trên từng mô hình inner trước khi ghép OOF.
2. **Kiểm tra chất lượng xác suất của `ASL` và `Soft-F1`:**
   - `ASL` có xu hướng đẩy xác suất lên cao hơn `BCE`; `Soft-F1` có xu hướng đẩy xác suất nhị phân hóa sát 0 và 1. Do đó **không dùng chung cùng một khoảng khởi tạo hoặc nhiệt độ $T$ cứng nhắc** mà để RL tự warm-start theo đúng $\tau_{\text{global}}$ của từng loss.

### Tầng 4 — Phân tích Lỗi Phân tầng cho RL (Stratified Error Analysis)
Khi RL chỉ thắng nhẹ hoặc hòa với `Global τ` / `Supervised Oracle`, chạy phân tích phân tầng trên tập OOF validation theo 3 lát cắt:
1. **Theo độ khó protein (số nhãn thật đã lan truyền):** Chia 3 nhóm `Ít nhãn (1–5)`, `Trung bình (6–20)`, `Nhiều nhãn (>20)`. Xem RL tăng hay giảm F1 ở nhóm nào và $\tau_i$ học được có tương quan nghịch hợp lý với số nhãn không (tạo nền cho **Hình 3** bài báo).
2. **Theo mức độ tự tin của mô hình nền ($\max_k p_{ik}$):** Kiểm tra xem ở các protein có $\max_k p_{ik} < \tau_{\text{global}}$ (bị Global $\tau$ bỏ trống), RL có biết hạ $\tau_i$ để cứu recall một cách thông minh hay không.
3. **Theo nhánh độ sâu GO (Depth 1–2 vs ≥7):** Kiểm tra xem Action B có học được ngưỡng thấp hơn cho các term sâu (IA cao, xác suất dự đoán thường thấp hơn term gốc) hay không.

### Tầng 5 — Báo cáo Leo thang cho Người dùng (Escalation Protocol)
Nếu sau Tầng 1 → Tầng 4 mà kết quả vẫn chưa vượt ngưỡng Q2, AI Agent **dừng tự động chạy thêm**, tổng hợp 1 báo cáo ngắn gồm đúng 4 mục gửi người dùng:
1. **Bảng tóm tắt kết quả tốt nhất hiện tại** (3 nhánh + Mean + Coverage + Bootstrap CI) so với ngưỡng Q2.
2. **Chẩn đoán gốc rễ có số liệu dẫn chứng** (trích từ `eda_summary.json`, `label_space.json`, `history.csv`, `rl_history.csv`).
3. **Danh sách 2–3 đề xuất can thiệp lớn** (ví dụ: đổi embedding sang ProtT5/ESM-2 650M, tăng top-K, bổ sung đặc trưng trạng thái, hoặc điều chỉnh mục tiêu H2), kèm ước lượng thời gian GPU và ảnh hưởng đến phạm vi bài báo.
4. **Chờ quyết định phê duyệt** trước khi sửa các phần nằm trong ranh giới an toàn.

---

## 7. Chín Quy tắc Khoa học Bắt buộc & Tự kiểm Chống Rò rỉ

Mọi kết quả được đưa vào `results/paper/` phải vượt qua toàn bộ 9 chốt chặn sau:
1. **Không rò rỉ dữ liệu:** Mọi bước fit (`PCA`, `TaxonomyEncoder`, `StandardScaler`, `init_output_bias`, `Global/Per-class/Per-depth τ`, `Oracle`, `Supervised`, `RL`) chỉ chạy trên tập train/OOF của outer fold. Cấm tuyệt đối dùng outer test để chọn ngưỡng, checkpoint hay siêu tham số.
2. **Split cố định duy nhất:** Chỉ đọc `data/processed/splits.parquet` (chia theo cụm MMseqs2). Không tự chia lại trong bất kỳ script nào.
3. **Lan truyền nhãn thật trước:** Mọi thống kê tần suất, chọn top-K, huấn luyện và đánh giá đều dùng nhãn đã lan truyền theo `is_a` và `part_of` trong cùng namespace.
4. **Đánh giá trên toàn bộ nhãn thật:** Luôn truyền `gt_weights` tính trên toàn bộ namespace (không chỉ top-K). Term ngoài top-K tính là bỏ sót.
5. **Một hàm độ đo duy nhất:** Toàn bộ phương pháp chấm bằng `rl_f1max.evaluation.fmax` (đã đối chiếu khớp `cafaeval` $\le 10^{-6}$), luôn báo cáo kèm **Coverage**.
6. **Quy đổi ngưỡng động về điểm số:** Mọi chính sách ngưỡng động phải đi qua `rl_f1max.rl.calibration.calibrate_and_propagate` trước khi chấm $F_{\max}$. Không so F1 ở ngưỡng cố định với $F_{\max}$.
7. **Chọn checkpoint RL theo OOF $F_{\max}$:** Không chọn theo `mean_reward`.
8. **Tái lập 100%:** Chạy đủ 3 seeds (`0, 1, 2`), dùng `seed_everything`, lưu đầy đủ `config_resolved.yaml` và `manifest.json` (`git_commit`, `git_dirty`, `seed`, `tuning_trial_count`, `memory_mb`).
9. **Ngân sách tinh chỉnh ngang nhau:** RL và Baselines phải có cùng số lượng trial HPO; báo cáo minh bạch trong bài báo.

---

## 8. Quy chuẩn Mã nguồn, Kiểm thử & Quy trình Sửa Code

### 8.1. Chuẩn chất lượng mã nguồn
- Tuân thủ toàn bộ quy tắc `[tool.ruff]` trong `pyproject.toml`: PEP 8 (`E`, `W`), pyflakes (`F`), isort (`I`), pep8-naming (`N`), Google-style docstrings (`D`), type annotations đầy đủ (`ANN`), bugbear (`B`), pyupgrade (`UP`), numpy (`NPY`), simplifications (`SIM`), ruff (`RUF`). Thư mục `tests/` được miễn `D` và `ANN`.
- **Ranh giới kiến trúc (`docs/01_architecture_and_structure.md`):**
  - `pipelines/` chỉ là CLI wrapper mỏng, **không chứa logic thuật toán**.
  - Không hardcode siêu tham số hoặc đường dẫn trong `src/` — mọi tham số phải đọc từ `configs/*.yaml`.
  - Mọi phép tính trên tập protein lớn (`go_graph.py`, `reward.py`, `oracle.py`, `fmax.py`, `bootstrap.py`) phải **vector hóa hoàn toàn** (không vòng lặp Python theo từng protein).

### 8.2. Quy trình 5 bước khi chỉnh sửa mã nguồn
1. Đọc tài liệu phân hệ tương ứng trong `docs/` và file YAML trong `configs/`.
2. Sửa mã nguồn gọn gàng, đúng tầng phụ thuộc, cập nhật Google docstrings và type hints.
3. Viết hoặc cập nhật unit test trong `tests/<phân_hệ>/`:
   - Khi sửa `go_graph.py`, `rl/reward.py`, `rl/environment.py`, `baselines/oracle.py` hoặc `evaluation/fmax.py`: bắt buộc có test tính đáp án bằng tay trên 4–8 protein & DAG nhỏ, đồng thời giữ test đối chiếu `cafaeval` pass ở ngưỡng `1e-6`.
4. Chạy bộ kiểm định bắt buộc và chỉ báo cáo hoàn thành khi đạt **0 lỗi, 0 cảnh báo**:
```bash
uv run ruff check . && uv run ruff format --check .
uv run pytest -v
```
5. Báo cáo ngắn gọn: danh sách tệp đã sửa, kết quả `ruff`/`pytest`, và ảnh hưởng tới các thực nghiệm đang chạy (nếu có).

---

## 9. Ranh giới An toàn & Danh mục Hành động Cần Phê duyệt

### Cấm tuyệt đối (Không bao giờ thực hiện)
- Sửa, di chuyển hoặc xóa bất kỳ tệp nào trong `dataset/` và `data/embeddings/`.
- Ghi đè hoặc xóa các bảng/hình đã chốt trong `results/paper/`.
- Tự ý tạo `requirements.txt`, chạy `pip install` ngoài `uv`, hoặc chỉnh sửa `uv.lock` thủ công.
- Nén dữ liệu hoặc xuất báo cáo có số liệu không trích trực tiếp từ đầu ra chạy thật.

### Phải DỪNG lại và xin phép người dùng trước khi thực hiện
1. Xóa checkpoint đã huấn luyện (`.pt`, `.pth`) hoặc ghi đè file kết quả thực nghiệm (`.csv`, `oof_probs.npy`) đã tồn tại.
2. Thay đổi logic tạo split (MMseqs2 / `GroupKFold`) hoặc logic lan truyền nhãn trong `pipelines/01_prepare_data.py`.
3. Thêm thư viện Python mới (`uv add`) hoặc cài công cụ hệ thống ngoài (như `mmseqs2`).
4. Thay đổi phạm vi giả thuyết H1/H2/H3, thay đổi kiến trúc bài báo hoặc chuyển đổi định nghĩa độ đo.

---

## 10. Checklist Chốt Kết quả Bài báo Q2 (Final Paper Readiness Gate)

Trước khi tuyên bố hoàn tất toàn bộ thực nghiệm và khóa thư mục `results/paper/`, AI Agent phải xác nhận đủ 10 hạng mục sau:
- [ ] **Bảng 1 (`table1_main_results.{csv,md,tex}`):** Đủ 3 nhánh BPO/CCO/MFO + Mean + Coverage (`mean ± std` qua 5 fold × 3 seed) cho toàn bộ ma trận `MLP + {BCE, ASL, Soft-F1}` × `{Global, Per-class, Per-depth, Supervised Oracle, RL (A), RL (B)}` cộng `Naive` và `kNN`.
- [ ] **Bảng 2 (`table2_ablation.{csv,md,tex}`):** Đủ cả 5 biến thể Ablation (`no_tpr_reward`, `action_scalar`, `no_embedding_pca`, `no_taxon`, `no_entropy_bonus`) đối chiếu với bản RL đầy đủ.
- [ ] **Bảng 3 (`table3_bootstrap_ci.{csv,md,tex}`):** Đủ Paired Bootstrap ($N = 1000$) 95% CI & p-value cho `RL vs Global τ`, `RL vs Per-class τ`, `RL vs Supervised Oracle`, và `RL trên ASL/Soft-F1`.
- [ ] **Hình 1:** Sơ đồ kiến trúc end-to-end rõ ràng, sắc nét (vector `.pdf`/`.svg` + `.png` 300 DPI).
- [ ] **Hình 2 (`fig2_rl_convergence.{png,pdf}`):** Đường hội tụ song song RL mean reward, OOF $F_{\max}$ và OOF coverage theo epoch.
- [ ] **Hình 3 (`fig3_learned_thresholds.{png,pdf}`):** Phân phối ngưỡng $\tau_i$ học được theo độ khó protein và theo nhóm độ sâu GO.
- [ ] **Biểu đồ bổ trợ:** PR Curves (`fig_pr_curves`) và Bootstrap Forest Plot (`fig_bootstrap_forest`) đã xuất đủ ở 300 DPI.
- [ ] **Kiểm tra nhất quán:** Số liệu giữa `.csv`, `.md`, `.tex` và `experiment_ledger.csv` khớp 100% tới chữ số thập phân thứ 4.
- [ ] **Kiểm tra tái lập:** Mọi thư mục run chính thức đều có `manifest.json` với `git_dirty: false`, `seed` rõ ràng và `tuning_trial_count` bằng nhau giữa RL và Baseline.
- [ ] **Kiểm tra sạch mã nguồn:** `uv run ruff check .`, `uv run ruff format --check .` và `uv run pytest` pass 100%.
