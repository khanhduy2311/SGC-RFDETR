# Kiểm chứng thực tế — cập nhật 12/11/2026

## Môi trường

Môi trường đang dùng là `env/bin/python` trực tiếp trên host `.161`: Python
3.10.15, PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124, NumPy 1.26.4,
Lightning 2.6.6. Đây là Python prefix riêng trong CS431, không phụ thuộc Python
hệ thống hay env của CS331. Cả 107 package khóa phiên bản đã được đối chiếu đúng;
`pip check` đạt. Hai container training cũ đã dừng và bị xóa trước khi chạy native.

Phiên smoke ban đầu dùng `.venv` và NVIDIA RTX 3090 Ti 24 GB; các lượt native hiện
tại dùng NVIDIA L40. RF-DETR và VisDrone toolkit được checkout đúng commit trong
`third_party.lock.json`; patch RF-DETR giữ nguyên.

Dependency lock không chứa đường dẫn máy: `requirements.lock.txt`. Danh sách
package native thực tế ở `env/locks/requirements.native.resolved.txt`; xác nhận
hoàn tất kiểm tra ở `env/locks/ready.json`. `requirements.resolved.txt` giữ lại
bản ghi của môi trường trước.

## Bộ kiểm thử

Kiểm thử đầy đủ trong env native trên `.161` (CPU):

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 env/bin/python -m pytest -q
env/bin/python -m pip check
```

Kết quả ngày 12/11 lúc 14:17 UTC: **70 tests passed** (54,22 giây), không skip.
Hai warnings thuộc fixture Lightning nhỏ và thư mục checkpoint của bài kiểm tra
resume. Log: `.remote-runs/native_env_migration_20261112/tests.log`.
Lint source/tests/scripts và kiểm tra cú pháp shell cũng đạt trước khi đóng băng
source cho lượt native.

Trước khi chạy B0 đầy đủ, đã chạy thêm `tests/test_baseline_stage.py`:
**2 passed** (0,30 giây), lint/format đạt. Các kiểm thử này xác nhận baseline
pilot không được dùng thay run hoàn tất và lỗi training chặn toàn bộ H1 phụ thuộc.
Ngày 12/11 bổ sung 6 tests cho stage/dispatcher ablation. Bộ kiểm tra liên quan
(stage ablation, dispatcher, config protocol, baseline stage): **22 passed** (1,90 giây).
Sau sửa khóa dispatcher sang native `/tmp`, 2 dispatcher tests chạy lại đạt.
Bộ 70 tests mới nhất đã bao gồm toàn bộ các tests này, thêm quyền GPU 6 giới hạn
G0/G2, kiểm tra env/interpreter và checkpoint resume cuối epoch.

Các kiểm tra đáng chú ý:

- Alignment theo GT/group dưới hoán vị query, missing groups, padded GT, duplicate
  matches, bbox không finite, không có GT và trường hợp không đủ reliability.
- Giá trị loss/gradient biết trước; consensus và reliability không nhận gradient;
  schedule warm-up/ramp; area tính sau transform; G0 scale gradient và normalizer.
- Criterion RF-DETR thật: lambda=0 giữ nguyên loss/gradient, SGC giữ base losses,
  G0 chỉ thay hai loss bbox cuối; auxiliary và encoder giữ nguyên. Spy xác nhận
  không có thêm lần Hungarian. Hai nhánh loss được ép chạy riêng và kiểm tra;
  nhánh batch dùng eager tensor kernel trên CPU, không tuyên bố đã kiểm thử Inductor.
- Converter bảo toàn ignore/others/score=0 và checksum; COCO perfect/empty cases,
  maxDets 20/100/300, xuất TXT ảnh không có detections.
- VisDrone port: union ignore mask, normal-GT priority, duplicate FP,
  continuous VOC AP và repeated-class aggregation theo toolkit được khóa.
- Config strict, baseline cùng seed/protocol/data, freeze phát hiện weights bị sửa,
  callback giữ đúng epoch sau fit, thống kê mean/sample-std và paired deltas.
- Quyền đọc JSON qua NAS chỉ mở khi job bật `SGC_SHARED_ARTIFACTS=1`; ghi cục bộ
  mặc định giữ quyền riêng. Hai trường hợp được kiểm thử độc lập.
- Lightning checkpoint có optimizer/scheduler state được ghi ngay cuối epoch
  trong lúc `fit` vẫn đang chạy. Bài kiểm thử CPU dùng Lightning thật xác nhận
  resume tiếp tục global step 4 → 6. `last.ckpt` là symlink tương đối tới checkpoint
  gần nhất để tránh ghi hai bản checkpoint lớn trên NAS.

Native preflight kiểm tra 4 DataLoader workers / 32 batches, tensor FD sharing,
cache Triton và toàn bộ đường dẫn 8.629 ảnh/annotation. Cả GPU 6 và 7 đã chạy BF16
matmul/backward, grid_sample backward, torchvision CUDA NMS, Hungarian Triton
batch 2 / 300 queries / 37, 317, 902 targets; objective khớp SciPy (sai số 0).
Các phép thử kernel này không phải số đo VRAM hoặc tốc độ training.
Bằng chứng: `.remote-runs/native_env_migration_20261112/` và
`env/locks/gpu6.json`, `env/locks/gpu7.json`.

## Chạy GPU qua toàn bộ pipeline

Tất cả các run dưới đây dùng **fixture tổng hợp**, được đánh dấu `pilot_completed`.
Chúng không được đưa vào `sgc report` hoặc `sgc freeze` như thí nghiệm VisDrone.

| Kiểm tra đã chạy | Artifact cục bộ | Kết quả kỹ thuật |
|---|---|---|
| B0: 128 px, G=3, Q=20, 2 optimizer steps, BF16, EMA, accumulation=2 | `runs/smoke_B0_end_to_end/` | Train, validation, lưu selected checkpoint thành công |
| G3 cùng cấu hình; mở gate và bỏ warm-up để kích hoạt SGC ngay | `runs/smoke_G3_end_to_end/` | Train, gradient, validation, save/load thành công; hash khởi tạo bằng B0 |
| G3 resume từ Lightning checkpoint | `runs/smoke_resume_G3/` | Khôi phục state: global_step 2 → 3 → 4; kiểm tra hash xác nhận lần resume cuối giữ nguyên CSV cũ |
| RF-DETR Small 512 px, pretrained chính thức, G=13, Q=300, BF16, EMA | `runs/pretrained_G3_512_pilot/` | 1 optimizer step, validation, lưu/nạp selected checkpoint thành công |
| COCO + VisDrone Python, xuất TXT và biểu đồ PR/AP PNG/PDF | `runs/pretrained_G3_512_pilot/evaluation/valid/` | Chạy được trên toàn bộ split synthetic valid |
| H1, deterministic group routing, matching traces, correctness breakdown | `outputs/smoke_H1_G3_final/` | JSON/CSV/NPZ và biểu đồ được sinh |
| Data QA trước/sau resize + flip, gồm cả ignore boxes | `outputs/synthetic_qa_final/` | Đã mở kiểm tra ảnh overlay |
| Phân tích lỗi tại ngưỡng cố định | `outputs/smoke_errors/` | JSON/CSV và biểu đồ được sinh |
| Demo B0–G3 từ hai checkpoint | `outputs/smoke_comparison.jpg` | Ảnh so sánh và predictions JSON được sinh |
| Benchmark wiring ở 128 px | `outputs/smoke_benchmark_G3.json` | Eval chỉ trả 20 queries, SGC tắt ở inference |

Lệnh smoke 512 đã chạy:

```bash
sgc pilot --config configs/G3.yaml --steps 1 \
  --dataset outputs/synthetic/synthetic_coco --output runs/pretrained_G3_512_pilot \
  --set epochs=1 --set batch_size=1 --set grad_accum_steps=1 --set num_workers=0 \
  --set sgc.warmup_epochs=0 --set sgc.ramp_epochs=0 --set sgc.quality_threshold=0
```

Không chạy lại nguyên lệnh vào thư mục đã có artifact; chọn output mới.
Log kỹ thuật của phiên nằm trong `.cache/*smoke*.log`, `.cache/pretrained-512-pilot.log`,
`.cache/resume-*.log` và `.cache/evaluate-512-final.log`.
`outputs/verification.json` ghi kết quả kiểm chứng và hash source ở thời điểm bàn giao;
`outputs/environment_final.json` xác nhận package đang import có hook SGC.

Trên `.161`, runtime đã qua kiểm tra CPU 4 DataLoader workers / 32 batches và
ghi/đọc cache bằng chính Triton cache manager. GPU 5 (L40) đã chạy BF16 backward,
grid sample backward, CUDA NMS và Hungarian Triton cho 37/317/902 targets với
300 queries, batch 2; objective khớp SciPy. Artifact nằm trong
`.remote-runs/runtime_cache_preflight_20261111/` và
`.remote-runs/gpu_matcher_check_20261111/`. Đây là chẩn đoán runtime sau lỗi cache,
không phải một lần train lại hoặc số đo VRAM training.

Pilot B0 trên **dữ liệu VisDrone thật** đã hoàn tất ở
`.remote-runs/visdrone_B0_pilot_retry2_20261111/`: 100 optimizer steps, 512×512,
batch 2, accumulation 8, BF16, 13 groups, GPU 5 của `.161`. Validation đủ 548 ảnh;
100 loss values, trọng số model/EMA và optimizer state đều hữu hạn. Đã load lại
`best.pt` và `last.ckpt` trên CPU, xác nhận global_step=100 cùng optimizer,
scheduler và callback state. Cấu hình và hash khởi tạo khớp lượt trước.
`outputs/pilot_B0_100_verification.json` lưu kết quả và checksum checkpoint.
Pilot này chưa duyệt hết một epoch và không phải kết quả nghiên cứu cuối cùng.

## B0 đầy đủ, H1 và kiểm tra SGC trên dữ liệu thật

B0 seed 42 hoàn tất 40 epochs / 16.200 optimizer updates, exit code 0;
40 bản ghi epoch, mọi loss hữu hạn. Best EMA ở epoch 30 (index 29):
validation AP 20,3572457; AP_small 10,4976924. Đã nạp best/last trên CPU,
xác nhận tensors hữu hạn và last checkpoint có optimizer/scheduler state.
Toàn job gồm H1 mất khoảng 8 giờ 08 phút; peak PyTorch allocated khoảng 2,14 GiB.

H1 có 200 ảnh mỗi split, đúng checkpoint/selection cố định. Valid: mean pairwise
1-IoU small/medium/large = 0,2600 / 0,0594 / 0,0114; Spearman với localization
error = 0,8457. Train có cùng chiều kết quả. Đây là bằng chứng quan sát ủng hộ
chạy G0–G3, không chứng minh quan hệ nhân quả hoặc mức tăng AP. Phạm vi coverage,
phân tích theo lớp và bootstrap mô tả được lưu trong
`outputs/study_20261111/h1_review.json`.

G1 và G3 đã chạy kiểm tra riêng 2 optimizer steps trên VisDrone thật, full validation
548 ảnh, loss SGC khác 0 và hữu hạn; hash khởi tạo bằng B0. Chỉ các pilot này bỏ
warm-up/ramp và pilot G3 mở gate để kiểm tra nhánh loss. Các lượt chính giữ nguyên
warm-up 5 epochs, ramp 5 epochs, gate 0,2 và lambda tối đa 0,1.
Bằng chứng: `outputs/study_20261111/active_sgc_verification.json`.
G3 seed 42 đã hoàn tất 40 epochs / 16.200 optimizer updates, validation và H1
train/valid. Selected EMA: AP 20,2245449; AP_small 10,5321294, tức chỉ tăng khoảng
0,0344 điểm AP_small so với B0. Đây chưa phải bằng chứng về cải thiện ổn định qua
seeds. Run được giữ ở `.remote-runs/visdrone_ablation_main_20261112/runs/G3_seed42`.

Ngày 12/11 lúc 14:20 UTC, G1 đã chạy bằng env native trên GPU 7, G0 trên GPU 6;
G2 xếp sau G0. Cấu hình chính giữ nguyên 40 epochs, 512×512, batch 2,
accumulation 8. Hash trọng số khởi tạo của cả G0/G1 khớp B0 và loss ở các bước
đầu hữu hạn. Trạng thái cập nhật tại
`.remote-runs/visdrone_native_controller_20261112/queue_status.json`.

G0/G1 native là lượt chạy mới từ pretrained. Khi dừng Docker theo yêu cầu, hai
lượt chưa hoàn tất không có full checkpoint: cấu hình cũ
`save_top_k=0, save_last=True` chỉ ghi `last.ckpt` khi kết thúc fit trong Lightning
đang dùng. `best.pt` chỉ chứa trọng số inference, không đủ khôi phục optimizer.
Đã giữ nguyên artifact cũ và sửa callback thành lưu checkpoint cuối từng epoch;
không thay loss, EMA selection hay protocol. Không coi các lượt mới là resume.

## Những điều chưa được kiểm chứng

- Dữ liệu thật đã được tải và kiểm tra sau phiên smoke ban đầu. Trạng thái pilot
  trên server khác được ghi riêng ở [DATA_AND_SERVERS.md](DATA_AND_SERVERS.md).
  B0/H1 và G3 seed 42 đã hoàn tất; toàn bộ ablations, ba seeds và final test-dev
  chưa hoàn tất.
- Một bước ở 512 px trên vài bbox tổng hợp chỉ xác nhận cấu hình hoạt động. Nó không
  chứng minh đủ VRAM cho ảnh VisDrone dày đặc, thời gian/epoch hay ngân sách 9 runs.
- Chưa có MATLAB/Octave runtime: driver chính thức đã được viết, nhưng chưa chạy
  đối chiếu Python với công cụ chính thức trên ít nhất 20 ảnh có ignore.
- Benchmark smoke chỉ warm-up 2/đo 5 lượt. Không dùng FPS này trong báo cáo;
  thí nghiệm chính phải warm-up 50/đo 200–500 lượt, cùng GPU không có tải cạnh tranh.
- CUDA grid_sample backward và Flash Attention có cảnh báo nondeterminism. Seed
  được cố định nhưng không cam kết bitwise. Resume giữa epoch của pilot có cảnh báo
  dataloader không khôi phục chính xác thứ tự; ưu tiên checkpoint cuối epoch.

H1 đã có bằng chứng quan sát được lưu riêng; H2 và mức tăng AP_small chưa được xác nhận.
Checkpoint, ảnh và số AP từ fixture synthetic chỉ phục vụ kiểm chứng phần mềm.
