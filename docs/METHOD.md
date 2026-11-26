# Đặc tả phương pháp và các quyết định triển khai

## Mục tiêu

H1: bất đồng cross-group ở vật thể nhỏ liên hệ với lỗi định vị. H2: regularization
có scale/reliability cải thiện AP_small ở cùng input/inference. Không đồng nhất
hai giả thuyết; giảm disagreement chưa chứng minh tăng chất lượng phát hiện.

## Mapping và tensor

Final decoder trả `pred_boxes[B,G*Q,4]` ở normalized cxcywh và
`pred_logits[B,G*Q,C+1]`. Matcher upstream trả các cặp source/target cho từng ảnh.
`group=source//Q`; gom theo `(batch_image, actual_gt_index, group)`, giữ `source`
để truy vết. Không dùng local query index để nối vật thể giữa nhóm.

`AlignedMatches` chứa `[M,G,4]`, xác suất lớp GT `[M,G]`, mask matching và GT gốc
trong target sau transform. Padding, bbox không finite/không có diện tích và missing
groups bị loại khỏi consistency. Duplicate source hoặc duplicate `(GT,group)` báo
lỗi ngay. Ảnh nhiều GT hơn Q được hỗ trợ bằng mask; coverage luôn phải báo cáo.

## SGC

1. `rho = detach(sigmoid(logit_gt) * IoU(pred, gt))`.
2. Khi reliability bật: `r = rho * (rho >= threshold) * valid`; khi tắt: `r=valid`.
3. Chỉ giữ object có ít nhất hai nhóm với `r>0`.
4. `consensus = detach(sum_g(r * pred) / clamp_min(sum_g(r), eps))`.
5. `w = small_weight` nếu `gt_width_norm*gt_height_norm*H_transformed*W_transformed < small_area`,
   ngược lại 1. G1 dùng toàn bộ w=1.
6. `raw = sum_i,g(w_i*r_ig*sum_coords(abs(pred-consensus))) / clamp_min(sum_i,g(w_i*r_ig),eps)`.
7. `loss_sgc = lambda(progress) * raw`; criterion weight của key này luôn 1.

Loss dùng float32 cho geometry/reduction dù forward chạy mixed precision. Nếu không
có cặp đủ điều kiện thì trả differentiable zero. Lambda=0 bypass toàn bộ extension,
không thêm key vào losses và không dùng RNG. Unit/integration tests so loss và gradient
với baseline trong cả hai nhánh criterion.

`progress = epoch + batch_index / batches_in_epoch`. Lambda=0 đến hết 5 epoch đầu,
ramp tuyến tính từ progress 5 đến 10, sau đó bằng lambda_max. Resume dùng epoch/batch
của Lightning. Không thay lịch theo số microbatch đã gọi criterion hoặc validation.

Consensus và reliability không nhận gradient. Loss mới không trực tiếp tối ưu logits
phân loại; ảnh hưởng đến đặc trưng chung thông qua nhánh bbox. Prediction chất lượng
thấp bị gate bỏ khỏi cả donor và recipient của consistency nhưng vẫn học từ GT.

Nếu phần lớn vật thể đều nhỏ sau resize, w gần như hằng số và triệt tiêu qua phép
chuẩn hóa. QA phải kiểm tra điều này; thử threshold từ phân vị train theo một cấu hình
riêng, không đổi ngầm sau khi nhìn test. Gate có thể loại vật thể nhỏ khó; log eligible
small/total small là bắt buộc khi diễn giải kết quả.

## G0

G0 chỉ thay final decoder L1/GIoU. Với n matched pairs, trọng số s và normalizer N
của upstream, normalizer mới là `N * sum(s)/n`. Khi s=1, lấy đúng loss gốc (kể cả
chuẩn hóa theo group của upstream). Classification, matcher và auxiliary/encoder
losses giữ nguyên. Đây là đối chứng scale-aware supervision cụ thể của dự án.

## Tích hợp

Patch upstream thêm đúng một optional `research_extension` trong SetCriterion và
merge kết quả sau tính loss ở cả batched path và fallback. Extension dùng
`all_indices[0]`; không chạy Hungarian lần thứ hai. Validation/inference không gọi
extension. Không thêm nn.Parameter, teacher, convolution hoặc attention layer.

`ResearchModule` dùng optimizer/scheduler/train_step upstream. Lịch LR giữ preset
step của RF-DETR, giảm 10 lần tại 80% số epoch, nhất quán cho mọi run. Các giá trị
được xuất đầy đủ vào `upstream_config.json`; các mặc định LR decay theo layer vẫn
thuộc upstream và giống nhau giữa B0/G0–G3.

Chỉ hỗ trợ single-device training ở bản đồ án này. Không tuyên bố DDP tương đương:
distributed normalization của SGC cần được đặc tả và kiểm thử riêng trước khi mở rộng.

## H1

Đo trên selected checkpoint (EMA nếu train dùng EMA), với tập ảnh cố định có phân
tầng mật độ và tỷ lệ nhỏ. Nhánh model/transformer bật group routing; backbone,
dropout/BatchNorm/DropPath được giữ deterministic. Không optimizer, không backward;
buffer không được thay đổi. Batch đầu chạy hai lần để kiểm tra tính lặp lại.

Lưu absolute L1, relative L1 (chia w/h GT), pairwise 1−IoU, IoU so GT, consensus
IoU, reliability coverage; mean/median/p90 và Spearman được phân tầng. Bin original
và bin training là hai trường riêng. Không lấy L1 tuyệt đối đơn độc để kết luận H1.

## Giới hạn có chủ ý

- Dataset training chỉ giữ positives; không triển khai ignore-mask cho negative
  classification queries. Chính sách giống nhau cho mọi run và cần ghi trong báo cáo.
- Scale-aware loss không phục hồi thông tin ảnh đã mất do resize. Tiling/resolution
  cao là nghiên cứu khác và làm đổi chi phí inference.
- Chưa chứng minh novelty hay mức cải thiện trước thực nghiệm. Phải đối chiếu
  related work về query consistency, self-distillation và scale-aware detection.
- Model params được chia sẻ giữa nhóm; consensus không cung cấp nguồn nhãn độc lập.
