# Giao thức đánh giá

## COCO-positive-only

COCO JSON giữ positives score=1, category 1..10, bbox được clip theo ảnh gốc.
Không giả lập VisDrone ignored regions bằng `iscrowd`. Metrics lấy trực tiếp từ
precision/recall arrays của pycocotools; AP theo 101 recall thresholds và IoU .50:.05:.95.
AP_small/medium/large dùng area của GT tại ảnh gốc. Việc tổng hợp trực tiếp tránh
`COCOeval.summarize()` hardcode maxDets=100 cho AP tổng khi chạy cap khác.

Tất cả metrics tổng hợp dùng thang 0..100; undefined=-1 trong pycocotools được chuyển
thành JSON null. Không có vật thể lớn thì AP_large=null, không phải 0. Không có
detection nhưng có GT thì AP=0.

Inference giữ upstream postprocessor, sigmoid/top-k, không thêm NMS và không cắt
score theo threshold demo. Các label thuộc background slot bị bỏ trước khi map
internal 0..9 → COCO/VisDrone 1..10. Nghiên cứu chính giữ num_select=300,maxDets=100.
Thay cap hoặc resolution phải ghi thành một phân tích riêng.

## VisDrone toolkit

Nguồn khóa tại `005445782213e20cb91bc50a597db3dd949e749a`:
`dropObjectsInIgr.m`, `evalRes.m`, `compOas.m`, `VOCap.m`, `calcAccuracy.m`.

Python port bảo toàn các chi tiết của mã nguồn này:

1. Ignore regions category=0 tạo một union mask raster; lọc annotations/detections
   có tỷ lệ phủ >=0.5 bằng integral image với quy ước chỉ số của MATLAB.
2. Tọa độ khi tính mask sử dụng round ties-away-from-zero, khác numpy.rint.
3. Các GT score=0 trở thành ignored GT. Matching ưu tiên GT bình thường; ignored GT
   dùng intersection/detection-area và có thể nhận nhiều detection.
4. Chỉ chấm 10 lớp; category 11 không là lớp mục tiêu. Không tự thêm một quy tắc
   xóa tất cả predictions của lớp mục tiêu chồng lên `others` mà code gốc không có.
5. Giới hạn 1/10/100/500 áp theo ảnh trước khi lọc lớp; detections được xuất giảm
   dần theo confidence. AP dùng VOC precision-envelope integral, không COCO 101-point.
6. Bản `calcAccuracy.m` đã khóa đưa class index vào `evalClass` một lần trên mỗi
   ảnh có lớp đó. Tổng hợp cuối do đó giữ các class index lặp lại. Python port giữ
   nguyên hành vi này để đối chiếu, không tự thay thành macro-mean các lớp duy nhất.
7. Denominator recall trong bản script này là `numel(gtMatch)`, bao gồm cả ignored
   GT còn lại. Python port cũng giữ nguyên thay vì âm thầm sửa semantics.

Hai mục cuối là đặc điểm của snapshot mã nguồn, không phải khẳng định rằng mọi
leaderboard VisDrone cùng phiên bản đều dùng cách tổng hợp này. Công bố commit và
giao thức khi so sánh paper; không đổi tên số liệu này thành COCO AP.

`sgc official` chạy các hàm MATLAB gốc; driver chỉ đọc file, sắp score, chuyển
score→ignore flag, hỗ trợ file rỗng, và xuất JSON. Hàm `mean2(A)=mean(A(:))` được
cung cấp tại runtime để không bắt buộc Image Processing Toolbox chỉ cho phép mean.
MATLAB/Octave là runtime tùy chọn, không được coi là đã có trên mọi máy.

## Đối chiếu trước khi báo cáo

- Dùng ít nhất 20 ảnh có ignored regions, score=0 và others.
- Cùng predictions, ảnh, nhãn gốc, caps và toolkit commit.
- So từng ảnh: số GT/detections sau ignore; TP/FP/ignored ở IoU .5 và .75.
- So cuối: AP/AP50/AP75/AR1/10/100/500 của Python và MATLAB.
- Lưu raw TXT, official JSON, Python JSON và stdout của engine.
- Nếu có khác biệt, chưa gọi Python là đã đạt parity; phân tích rounding/tie/
  empty-file/annotation case rồi thêm regression test.

## Chọn checkpoint và test

Mọi run chọn theo AP_small validation; trong tolerance 0.01 điểm, ưu tiên AP tổng
cao hơn, tiếp đó giữ checkpoint cũ. G0–G3 cần AP >= B0_AP − max_map_drop. Các ngưỡng
được chốt trước tuning. Selected weights chính là EMA/base weights đã được chấm.

Test-dev yêu cầu manifest freeze của cặp B0/G3 theo seed, hash weights/config/data
khớp. Pilot không được freeze. Đánh giá test là giai đoạn cuối cho các lựa chọn đã
khóa; không dùng test để thay lambda, threshold, epoch, seed hoặc postprocessing.

## Latency

Torch eager, một ảnh, cùng precision và GPU; 50 warm-up + 300 measurement lần;
CUDA synchronize trước/sau mỗi lần. Median, p90, FPS=1000/median_ms và peak memory
allocation của process. Forward-only không phải latency camera-to-result. Chỉ so
hai run khi resolution, query count, output shape, backend và precision trùng nhau.
