# Nguồn số liệu

| File | Nội dung |
|---|---|
| [sgc-validation.json](sgc-validation.json) | B0, G0–G3, ablation và chênh lệch G3 − B0 theo seed |
| [sgc-test-dev.json](sgc-test-dev.json) | Đánh giá chính, ghép cặp B0 và G3 trên ba seed |
| [sgc-test-dev-supplement.json](sgc-test-dev-supplement.json) | G3 toàn ảnh, lượt bổ sung trên test-dev và chênh lệch so với trung bình B0 của đợt chính |
| [refinement.json](refinement.json) | Loss thử nghiệm, kết quả toàn ảnh và chia vùng FP32 |
| [crop-guidance.json](crop-guidance.json) | Thử nghiệm A/B/C seed 42, validation và test-dev |
| [freeze.json](freeze.json) | SHA-256 checkpoint và dữ liệu trong lượt đánh giá gốc |

Tất cả chênh lệch AP tính theo điểm AP trên thang 0–100. Đường dẫn `.remote-runs/` trong các JSON là định danh của lượt đo. Các tài nguyên tải để tái chạy nằm ở [models](../models/) và [datasets](../datasets/). SHA checkpoint của lượt chạy gốc và của bản đóng gói được nối trong manifest model.
