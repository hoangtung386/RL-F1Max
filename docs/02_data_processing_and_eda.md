# 02. Phân hệ Data Processing & Data Visualization (EDA)

Tài liệu này quy định thiết kế chi tiết cho hai phân hệ nền tảng còn thiếu hoặc chưa đầy đủ: **tiền xử lý dữ liệu (`src/rl_f1max/data/`, `src/rl_f1max/features/`)** và **trực quan hóa khám phá dữ liệu (`src/rl_f1max/visualization/eda_plots.py`)**.

---

## Phần A: Data Processing (`src/rl_f1max/data/`)

### 1. Mở rộng `go_graph.py` (kế thừa mã nguồn hiện có)
Mã nguồn hiện tại đã có `GOGraph.from_obo`, `ancestor_closure`, `propagate_labels`, `propagate_max` và `_node_heights`. Cần bổ sung:
- **`node_depths` (độ sâu từ gốc):** Tính độ dài **đường dài nhất từ gốc** (root có độ sâu 0, con trực tiếp của root có độ sâu 1, ...) cho từng term trong mỗi namespace. Giá trị này dùng trực tiếp để chia $D$ nhóm độ sâu (mặc định 4 nhóm: `1–2`, `3–4`, `5–6`, `≥7`) cho cả `Per-depth τ` và `RL Action Space B`.
- **`namespace_indices(namespace)`:** Trả về chỉ số các nút thuộc một nhánh cụ thể (`biological_process`, `cellular_component`, `molecular_function`).
- **`depth_bins(edges)`:** Ánh xạ từng term sang chỉ số nhóm độ sâu $d(k) \in \{0, \dots, D-1\}$ dựa trên danh sách ngưỡng từ `configs/data.yaml`.

### 2. Đọc chuỗi, loài và kiểm tra toàn vẹn (`fasta.py`)
- Đọc `dataset/Train/train_sequences.fasta` (82.404 protein) và `dataset/Test/testsuperset.fasta` (224.309 protein) bằng parser gọn nhẹ (không cần kéo thêm thư viện nặng trừ khi có sự đồng ý của người dùng).
- Đọc `dataset/Train/train_taxonomy.tsv`, trích xuất chiều dài chuỗi và mã loài (`taxon_id`) cho từng protein.
- Xác thực tính nhất quán ID giữa `train_sequences.fasta`, `train_terms.tsv`, `train_taxonomy.tsv` và tệp ID của embedding trong `data/embeddings/`. Ghi cảnh báo rõ nếu có protein thiếu nhãn hoặc thiếu loài.

### 3. Phân cụm chuỗi & tạo split cố định (`splitting.py`)
- **Chống rò rỉ tương đồng chuỗi:** Gọi (hoặc đọc kết quả từ) MMseqs2 (`mmseqs easy-cluster --min-seq-id 0.3`) trên `train_sequences.fasta` để gom các protein tương đồng chuỗi về cùng một cụm (`cluster_id`).
- Dùng `sklearn.model_selection.GroupKFold(n_splits=5)` theo `cluster_id` để gán `outer_fold` $\in \{0, 1, 2, 3, 4\}$.
- Trong mỗi `outer_fold`, tiếp tục dùng `GroupKFold(n_splits=4)` theo `cluster_id` trên tập train của fold đó để gán sẵn `inner_fold_for_outer_{k}` $\in \{0, 1, 2, 3\}$.
- Lưu một lần duy nhất vào `data/processed/splits.parquet` với các cột: `protein_id`, `cluster_id`, `taxon_id`, `seq_len`, `outer_fold`, `inner_fold_0` .. `inner_fold_4`.
- Mọi script sau đó chỉ đọc tệp này, **tuyệt đối không tự chia lại**.

### 4. Không gian nhãn dự đoán vs. không gian đánh giá (`label_space.py`)
- **Lan truyền trước:** Chạy `build_label_matrix` trên toàn bộ `train_terms.tsv` để tạo ma trận nhãn thật đã lan truyền `labels_full.npz` (`scipy.sparse.csr_matrix`, dtype `bool`).
- **Chọn top-K theo từng nhánh:** Với mỗi nhánh (BPO: 1500, CCO: 500, MFO: 500), đếm tần suất xuất hiện **sau lan truyền** và chọn top-K term phổ biến nhất.
- **Đảm bảo tính đóng theo tổ tiên (Ancestor Closure):** Kiểm tra và bổ sung (nếu cần) mọi tổ tiên của tập top-K để tập chỉ số dự đoán thỏa mãn yêu cầu `propagate_max` của `GOGraph`.
- **Tính độ phủ IA (IA Coverage):** Tính tỷ lệ $\frac{\sum_{k \in \text{top-K}} \text{IA}(k)}{\sum_{k \in \text{all}} \text{IA}(k)}$ và tỷ lệ tổng trọng số IA trên ground truth của tập train mà top-K bao phủ.
- Lưu ánh xạ sang `data/processed/label_space.json` (danh sách term top-K theo nhánh, chỉ số nút trong DAG, nhóm độ sâu, trọng số IA và báo cáo IA coverage).

### 5. Quản lý Embedding & PyTorch Dataset (`embeddings.py`, `dataset.py`)
- Hỗ trợ đọc embedding `.npy` (ESM-2 / ProtT5, mean-pooled) ở chế độ `mmap_mode="r"` để giữ mức dùng RAM dưới 8 GB.
- Lưu kèm `metadata.json` ghi rõ: tên mô hình embedding, nguồn, cách pooling, độ dài cắt chuỗi, số chiều.
- `ProteinDataset` cắt lát ma trận nhãn thưa `csr_matrix` theo từng mini-batch và chỉ chuyển sang dense tensor `float32` ở cấp độ batch trên GPU/CPU, tránh bung toàn bộ ma trận nhãn vào RAM.

---

## Phần B: Trích xuất đặc trưng trạng thái (`src/rl_f1max/features/`)

Module này dùng **chung** cho cả `RL Policy` và `Supervised Oracle Regression` nhằm đảm bảo công bằng tuyệt đối khi kiểm định giả thuyết H2:
1. **`prob_stats.py`:** Từ vector xác suất $p_i$ (sau mô hình nền, theo nhánh), trích xuất các thống kê mô tả độ tự tin & độ khó của protein:
   - Top-k xác suất lớn nhất (ví dụ $k \in \{1, 5, 10, 20, 50\}$) và các phân vị (quantiles).
   - Entropy trung bình/tổng của phân phối nhị phân từng nhãn.
   - Tổng xác suất $\sum_k p_{ik}$ (kỳ vọng số nhãn dương) và số term vượt các mốc `0.1, 0.3, 0.5, 0.7`.
   - Thống kê theo từng nhóm độ sâu GO (trung bình/max/tổng xác suất ở mỗi nhóm độ sâu $1..D$) để hỗ trợ Action Space B.
2. **`embedding_pca.py`:** Giảm chiều embedding xuống 64 chiều (mặc định). **Quy tắc chống rò rỉ:** `PCA.fit()` chỉ được gọi trên phần train của outer fold hiện tại, sau đó `transform()` cho OOF và outer test.
3. **`taxonomy.py`:** One-hot các loài phổ biến (top-M taxon + nhóm `other`), chỉ fit bảng mã loài trên phần train của outer fold.
4. **`state_builder.py`:** Ghép `[prob_stats, embedding_pca, taxon_onehot]`, chuẩn hóa `StandardScaler` (fit chỉ trên train fold), và hỗ trợ cờ cấu hình bật/tắt từng khối (`use_embedding`, `use_taxon`) cho thí nghiệm Ablation.

---

## Phần C: Data Visualization & EDA (`src/rl_f1max/visualization/eda_plots.py`)

Trước khi huấn luyện bất kỳ mô hình nào, `pipelines/02_run_eda.py` phải tạo ra bộ báo cáo và biểu đồ trực quan lưu tại `results/eda/`:

1. **Tổng quan phân bố nhãn theo 3 nhánh (BPO / CCO / MFO):**
   - Số lượng protein có nhãn, số term duy nhất trước và sau lan truyền True Path Rule.
   - Histogram số lượng nhãn trên mỗi protein (log-scale) để nhận diện protein "dễ" vs "khó / ít nhãn".
2. **Phân tích cấu trúc DAG & độ sâu GO:**
   - Phân phối số lượng term và trung bình trọng số IA theo từng mức độ sâu (depth 0 → max).
   - Biểu đồ chứng minh các term sâu có IA cao hơn (cơ sở khoa học cho ngưỡng theo độ sâu).
3. **Phân tích độ phủ top-K (Top-K IA Coverage Curve):**
   - Đường cong thể hiện tỷ lệ IA và tỷ lệ nhãn thật được bao phủ khi thay đổi $K$ (từ 100 đến 5000) cho từng nhánh, đánh dấu rõ mốc mặc định `1500 / 500 / 500`.
4. **Kiểm tra chất lượng chia dữ liệu (Split Diagnostics):**
   - Phân phối kích thước cụm MMseqs2.
   - So sánh phân bố nhãn, số protein và top loài giữa 5 outer fold để xác nhận không có fold nào bị lệch phân phối nghiêm trọng.
5. **Phân tích độ dài chuỗi & loài (Sequence & Taxonomy Overview):**
   - Phân phối độ dài chuỗi protein và tỷ trọng top-20 loài trong tập train so với tập test.
6. **Xuất tóm tắt dạng bảng (`results/eda/eda_summary.json` & `.md`):** Ghi lại toàn bộ số liệu thống kê làm tư liệu trích dẫn cho phần Dataset trong bài báo.
