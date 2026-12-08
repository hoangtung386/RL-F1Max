# Bộ tài liệu kiến trúc & kim chỉ nam Refactor — RL-F1Max

Thư mục `docs/` là nguồn chuẩn mực duy nhất định hướng việc tổ chức lại toàn bộ dự án **RL-F1Max** từ bản prototype ban đầu thành một hệ thống nghiên cứu học máy / học tăng cường hoàn chỉnh, tách bạch trách nhiệm và có khả năng tái lập cao.

Mọi thành viên và AI Agent khi triển khai hoặc chỉnh sửa mã nguồn cần tuân thủ kiến trúc, giao diện dữ liệu và lộ trình trong bộ tài liệu này.

## Danh mục tài liệu

| Tài liệu | Phạm vi & nội dung chính |
|---|---|
| [`01_architecture_and_structure.md`](./01_architecture_and_structure.md) | Kiến trúc tổng thể, luồng dữ liệu end-to-end, cấu trúc thư mục chuẩn mực, ranh giới phụ thuộc giữa các module và hợp đồng dữ liệu (data contracts). |
| [`02_data_processing_and_eda.md`](./02_data_processing_and_eda.md) | Phân hệ **Data Processing** (OBO DAG, lan truyền nhãn, trọng số IA, phân cụm MMseqs2, tạo split cố định, quản lý embedding & đặc trưng) và **Data Visualization / EDA** (phân tích dữ liệu khám phá trước huấn luyện). |
| [`03_base_models_and_training.md`](./03_base_models_and_training.md) | Phân hệ **Base Models & Model Training** (kiến trúc MLP, hàm mất mát BCE / ASL / Soft-F1, trainer vòng lặp Nested OOF, quản lý VRAM 4 GB / RAM 8 GB, checkpointing) và các **Baselines** (Naive, kNN, Global / Per-class / Per-depth $\tau$, Supervised Oracle Regression). |
| [`04_reinforcement_learning.md`](./04_reinforcement_learning.md) | Phân hệ **Reinforcement Learning** độc lập và chuyên sâu: định nghĩa Contextual Bandit / 1-step MDP, State Builder, Action Spaces (A/B), Vectorized Environment & Reward, REINFORCE với phân phối Beta, chuẩn hóa điểm số $s'_{ik}$, kiểm soát coverage và chọn checkpoint theo OOF $F_{\max}$. |
| [`05_evaluation_and_visualization.md`](./05_evaluation_and_visualization.md) | Phân hệ **Evaluation, Statistics & Result Visualization**: chấm điểm IA-weighted $F_{\max}$ khớp `cafaeval`, coverage, paired bootstrap 1000 lần theo protein, kiểm định giả thuyết H1/H2/H3, và pipeline xuất bảng/hình cho bài báo. |
| [`06_refactor_roadmap_and_standards.md`](./06_refactor_roadmap_and_standards.md) | Lộ trình refactor theo từng pha (Phase 0 → Phase 6) từ mã nguồn hiện có, quy chuẩn code (`ruff`, `pytest`), quản lý cấu hình YAML, experiment tracking và tiêu chí nghiệm thu. |

## Nguyên tắc sử dụng bộ tài liệu

1. **Không thiết kế lại tùy tiện ngoài kiến trúc:** Mọi module mới phải đặt đúng vị trí trong cây thư mục chuẩn ở tài liệu `01` và tuân thủ ranh giới phụ thuộc.
2. **Bảo toàn tuyệt đối tính khoa học:** Mọi quy tắc trong `README.md` (Mục 4) và `AGENT.md` (Mục 4) — đặc biệt là không rò rỉ dữ liệu, nested OOF, split cố định theo cụm MMseqs2, lan truyền nhãn trước và đánh giá trên toàn bộ nhãn thật — là ràng buộc cứng không thể thỏa hiệp.
3. **Kế thừa an toàn mã nguồn đã kiểm chứng:** Các module cốt lõi hiện có (`go_graph.py`, `annotations.py`, `fmax.py`) cùng bộ test đối chiếu `cafaeval` được giữ làm nền móng và mở rộng dần theo lộ trình ở tài liệu `06`.
