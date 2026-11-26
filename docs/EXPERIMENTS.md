# Quy trình thực nghiệm và phân công

| Tuần | Công việc | Điều kiện hoàn thành |
|---|---|---|
| 1 | Conversion, QA, class/ignore, evaluator, pilot | Kiểm tra overlays, annotations, thời gian/epoch, VRAM |
| 2 | B0 và H1 | Baseline checkpoint, selection cố định, disagreement/coverage; ghi quyết định H1 |
| 3 | G1, gradient/matching invariants | Unit/integration tests, finite loss, lambda=0 parity |
| 4 | G0/G2/G3, validation tuning | Ablation công bằng, chốt lambda/scale/gate/warm-up |
| 5 | Lặp seed, freeze, test, benchmark | Paired deltas, hai giao thức, latency/VRAM/GPU-hours |
| 6 | Giải thích kết quả, slide, demo, source release | Báo cáo cả thành công/thất bại, lệnh tái lập và artifacts |

TV1 phụ trách data/evaluator; TV2 baseline và H1; TV3 loss/ablation; TV4 quản lý
run/seed, phân tích, báo cáo và demo. Giao diện chung: `class_map.json`,
`matched_batch_*.npz`, resolved `config.json`, `best_metrics.json` và `results.json`.

## Những quyết định cần ghi trước chạy chính

- Input512, augment cố định, pretrained checkpoint/commit, optimizer, batch hiệu
  dụng, precision, EMA, epoch và seed.
- Lambda/threshold search space nhỏ, ngân sách GPU, tiêu chí dừng/tạm dừng nghiên cứu.
- Mức AP tổng thể chấp nhận giảm; mặc định code 0.5 điểm nhưng phải nêu là lựa chọn
  nghiên cứu, không phải ngưỡng được chứng minh trước.
- AP_small mục tiêu ≥1 điểm là target; kết luận phải dùng kết quả thật, paired seeds.
- Nếu đổi ngưỡng scale theo phân vị, lấy từ QA train và lưu vào config mới.

## Quy tắc diễn giải

- H1 không có bằng chứng: không lấy giảm một loss tự đặt làm bằng chứng phương pháp tốt.
- H1 có bằng chứng nhưng G3 không tăng AP: phân tích coverage, gradient strength,
  consensus quality, bottleneck resolution, tương quan giữa các nhóm.
- G1 xấu/G3 tốt: xem reliability có ngăn đồng thuận sai hay chỉ bỏ phần lớn objects.
- G2≈G1: xem tỷ lệ mọi bbox đều nhận w=2 và hiệu ứng chuẩn hóa.
- Cùng seed paired delta quan trọng hơn chỉ so hai run được chọn tốt nhất.
- Ba seed là kiểm tra ổn định hữu ích nhưng không tự chứng minh significance mạnh.

## Artifacts cần đưa vào báo cáo

1. QA và EDA, bbox/ignore trước-sau augmentation.
2. Bảng B0/G0/G1/G2/G3: AP/AP50/AP75/APs/m/l, per-class AP, recall, GPU-hours.
3. B0/G3 ba seed: mean ± sample std, paired delta AP_small và AP tổng.
4. H1: disagreement theo scale/class/occlusion/density, quan hệ với localization.
5. Gate: eligible groups/objects, đặc biệt eligible small / total small.
6. COCO và VisDrone tách giao thức; kết quả kiểm tra Python/MATLAB parity.
7. Benchmark cùng GPU/backend/precision và output shape; training peak VRAM.
8. Hình B0/G3 cùng threshold: ví dụ tốt lên, xấu đi, cùng sai, vùng đông đối tượng.
9. Hạn chế, kết quả âm, related work và phạm vi novelty chưa xác nhận.
10. Source + patch/lock + configs + environments + selected checkpoints + raw logs.

Không đưa AP, thời gian, checkpoint hoặc hình từ fixture synthetic vào bảng nghiên cứu.
