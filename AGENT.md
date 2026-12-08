# AGENT.md — Quy tắc làm việc cho AI Agent trong RL-F1Max

Đọc `README.md` (Mục 4) và bộ tài liệu kiến trúc trong `docs/` (`docs/README.md`) trước khi sửa code. File này chỉ ghi những quy tắc agent phải tuân theo.

## 1. Bối cảnh tóm tắt
- Bài toán: CAFA 6, 3 nhánh BPO/CCO/MFO, độ đo IA-weighted F<sub>max</sub>.
- Đóng góp chính: chính sách ngưỡng theo protein (RL contextual bandit trong `src/rl_f1max/rl/`) đặt trên MLP huấn luyện từ embedding tính sẵn, so với ngưỡng global/per-class/per-depth và hồi quy ngưỡng oracle có giám sát (`src/rl_f1max/baselines/`).
- Phần cứng: GTX 1650 4 GB VRAM, khoảng 8 GB RAM. Không fine-tune ESM-2/ProtT5. Chỉ dùng embedding `.npy` trong `data/embeddings/`.

## 2. Môi trường
- Môi trường duy nhất là `pyproject.toml` + `uv.lock`. Chạy mọi lệnh qua `uv run ...`.
- Thêm thư viện bằng `uv add` (hoặc `uv add --dev`). Không dùng `pip install`, không tạo `requirements.txt` hay môi trường conda riêng.
- Kiểm tra trước khi báo xong việc:

```bash
uv run ruff check . && uv run ruff format --check .
uv run pytest
```

## 3. Đường dẫn
- `docs/`: Bộ tài liệu kiến trúc và kim chỉ nam phát triển.
- `dataset/`: dữ liệu gốc Kaggle. `train_terms.tsv` **chưa lan truyền**, trọng số IA ở `dataset/IA.tsv`.
- `data/embeddings/`, `data/processed/`, `data/oof_predictions/`: dữ liệu dẫn xuất.
- `src/rl_f1max/`: code thư viện, import dạng `from rl_f1max.evaluation.fmax import ...`.
- `pipelines/`: các script CLI mỏng điều phối thực nghiệm (không chứa logic thuật toán).
- `configs/`: toàn bộ siêu tham số và đường dẫn. Không hardcode trong `src/`.

## 4. Quy tắc khoa học (bắt buộc)
1. **Không rò rỉ dữ liệu.** Ngưỡng và chính sách chỉ fit trên OOF của phần train trong outer fold (nested OOF, README 4.2). Không bao giờ dùng fold test để chọn ngưỡng, checkpoint hay siêu tham số.
2. **Split cố định.** Chỉ đọc `data/processed/splits.parquet` (chia theo cụm MMseqs2). Không chia lại trong script khác.
3. **Lan truyền nhãn thật trước** khi đếm tần suất, chọn top-K hay tính độ đo. Chỉ dùng quan hệ `is_a` và `part_of`, trong cùng namespace.
4. **Đánh giá trên toàn bộ nhãn thật**, không chỉ top-K. Term ngoài top-K tính là bỏ sót.
5. **Một hàm độ đo duy nhất** (`rl_f1max.evaluation.fmax`) cho mọi phương pháp, và nó phải khớp `cafaeval` đến 1e-6. Luôn báo cáo kèm coverage.
6. **Ngưỡng động phải được đổi thành điểm số** (`rl_f1max.rl.calibration`, README 4.4) trước khi tính F<sub>max</sub>. Không so F1 ở ngưỡng cố định của RL với F<sub>max</sub> của baseline.
7. **Chọn checkpoint RL theo F<sub>max</sub> trên OOF**, không theo reward trung bình.
8. **Seed:** chạy với seed 0, 1, 2; đặt seed cho `random`, `numpy`, `torch` (và `torch.cuda`). Ghi seed, commit, config vào thư mục kết quả của mỗi lần chạy.
9. **Ngân sách tinh chỉnh ngang nhau** giữa phương pháp đề xuất và baseline. Ghi lại số lần thử.

## 5. Quy tắc code
- Lint và format theo `[tool.ruff]` trong `pyproject.toml`: PEP 8 (E, W), import (I), pep8-naming (N), pydocstyle kiểu Google (D), type hints (ANN). Thư mục `tests/` được miễn D và ANN.
- Type hints đầy đủ và docstring kiểu Google trong `src/` và `pipelines/`.
- Reward, True Path Rule và F<sub>max</sub> phải vector hóa (NumPy, `scipy.sparse` hoặc torch). Không lặp Python theo từng protein.
- Ma trận nhãn lớn dùng `scipy.sparse.csr_matrix`. Gọi `torch.cuda.empty_cache()` giữa các fold.
- Khi sửa `go_graph.py`, `rl/reward.py`, `rl/environment.py` hoặc `evaluation/fmax.py`: thêm test với 4–8 protein giả lập và một DAG nhỏ có tính được đáp án bằng tay, cộng một test so với `cafaeval`.

## 6. Ranh giới an toàn
Không sửa hoặc xóa:
- `dataset/`, `data/embeddings/`.
- Kết quả đã chốt trong `results/paper/`.

Phải hỏi người dùng trước khi:
- Xóa checkpoint (`.pt`, `.pth`) hoặc ghi đè file kết quả (`.csv`) đã có.
- Thay đổi logic tạo split hoặc lan truyền nhãn trong `pipelines/01_prepare_data.py`.
- Thêm thư viện Python mới hoặc công cụ ngoài (ví dụ MMseqs2).

## 7. Quy trình mặc định
1. Đọc tài liệu liên quan trong `docs/` và config trong `configs/` trước khi sửa pipeline hoặc mô hình.
2. Sửa code, viết hoặc cập nhật test.
3. Chạy ruff và pytest.
4. Báo cáo ngắn: file đã sửa, kết quả test.
