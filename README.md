<div align="center">

# SGC-RFDETR

**Scale-Guided Cross-Group Consistency Learning for Small Object Detection**

Đồ án thị giác máy tính · RF-DETR Small · VisDrone2019-DET

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![VisDrone](https://img.shields.io/badge/Dataset-VisDrone2019--DET-C00000)](https://github.com/VisDrone/VisDrone-Dataset)
[![Release](https://img.shields.io/github/v/release/khanhduy2311/SGC-RFDETR?logo=github)](https://github.com/khanhduy2311/SGC-RFDETR/releases)

[📑 Đề cương chi tiết](presentation/De_cuong_SGC-RFDETR_Chi_tiet.docx) · [📄 Báo cáo cuối kỳ](presentation/Bao_cao_SGC-RFDETR.docx) · [🎞️ Slide báo cáo · PDF 12 trang](presentation/SGC-RFDETR_CS431.pdf) · [📊 Số liệu](results/) · [📦 Checkpoint và dataset](https://github.com/khanhduy2311/SGC-RFDETR/releases)

</div>

## 🎯 Bài toán

Đồ án nhắm tới **định vị chính xác vật thể nhỏ khi độ phân giải đầu vào bị giới hạn**. Khi thu ảnh drone về 512 × 512, người đi bộ và xe ở xa có thể chỉ rộng vài pixel. Với hai hộp rộng 3 pixel, cùng kích thước và cùng tọa độ dọc, lệch ngang 1 pixel làm IoU giảm từ 1,00 xuống 0,50. Đồ án kiểm tra độ bất đồng định vị của các nhóm query trong **RF-DETR Small** và bổ sung loss SGC để ưu tiên các vật thể nhỏ. Thí nghiệm mở rộng kiểm tra suy luận chia vùng để tăng chi tiết đầu vào.

### 🔎 Các nhóm query định vị vật thể nhỏ kém nhất quán

Trong RF-DETR, nhiều nhóm query có thể dự đoán hộp cho cùng một vật thể khi huấn luyện. Nhóm đo mức lệch giữa từng cặp hộp đã ghép với cùng nhãn thật bằng **1 − IoU**. Giá trị càng cao, hai hộp càng ít chồng lên nhau.

![Mức bất đồng trung bình giữa các nhóm query trên 200 ảnh validation: vật thể nhỏ 0,260, vừa 0,059 và lớn 0,011](examples/h1.png)

Trên **200 ảnh VisDrone validation**, baseline B0 có độ bất đồng trung bình **0,260** với vật thể nhỏ, **0,059** với vật thể vừa và **0,011** với vật thể lớn. Bất đồng cao đi cùng sai số định vị lớn hơn (Spearman **0,846**). Đây là quan sát của **đồ án trên B0**. Từ quan sát đó, nhóm thiết kế loss SGC để kéo các hộp của cùng vật thể về một vị trí đồng thuận, ưu tiên vật thể nhỏ.

## 🧩 Phương pháp

| Giai đoạn | Thao tác |
|---|---|
| **Huấn luyện SGC** | Ghép dự đoán theo cùng ground truth → lọc theo xác suất lớp thật × IoU → tạo hộp đồng thuận → thêm L1 có trọng số vào loss gốc. |
| **Suy luận chia vùng** | Cắt cửa sổ 512 px chồng lấn 20% → chạy G3 trên từng vùng và toàn ảnh → chuyển hộp về ảnh gốc → gộp bằng NMS theo lớp. |

Sơ đồ, công thức loss và lịch λ(t) có trong [slide](presentation/SGC-RFDETR_3_phut.html). Tải HTML về rồi mở trong trình duyệt. Dùng **←/→** để chuyển, **N** để xem lời thoại, **F** để bật toàn màn hình.

## 📈 Kết quả

**B0** là RF-DETR Small chính thức được fine-tune trên VisDrone. **G3** dùng cùng kiến trúc và bổ sung loss SGC.

### Suy luận toàn ảnh trên VisDrone validation

| Mô hình | AP nhỏ | AP tổng |
|---|---:|---:|
| B0 | 10,480 | 20,299 |
| G3 | 10,522 | 20,251 |
| G3 − B0 | **+0,042** | **−0,048** |

Cả ba cặp seed đều tăng AP nhỏ. Trung bình, G3 tăng **0,042 điểm AP nhỏ**, còn AP tổng giảm **0,048 điểm**. [Kết quả validation theo seed](results/sgc-validation.json)

### Suy luận toàn ảnh trên VisDrone test-dev

| Mô hình và lượt đánh giá | AP nhỏ | AP tổng |
|---|---:|---:|
| B0 · trung bình ba seed của đợt chính | 7,140 | 16,618 |
| G3 · lượt đánh giá bổ sung | **7,153** | **16,677** |
| Chênh lệch so với B0 | **+0,013** | **+0,059** |

Khi suy luận toàn ảnh, G3 ở lượt bổ sung cao hơn trung bình B0 của đợt chính **0,013 điểm AP nhỏ** và **0,059 điểm AP tổng**. Mức tăng nhỏ này được ghi nhận ở lượt bổ sung. Ở đợt chính, so sánh B0 và G3 trên cùng ba seed cho chênh lệch trung bình −0,017 điểm AP nhỏ. [Lượt bổ sung](results/sgc-test-dev-supplement.json) · [Đợt chính theo seed](results/sgc-test-dev.json)

### So sánh suy luận toàn ảnh và chia vùng trên VisDrone test-dev

| Cấu hình | Nguồn của điểm AP | AP nhỏ | AP tổng | Giây/ảnh (đối chứng FP32) |
|---|---|---:|---:|---:|
| B0 toàn ảnh | Đợt chính, trung bình 3 seed | 7,140 | 16,618 | 0,101 |
| G3 toàn ảnh | Lượt bổ sung | 7,153 | 16,677 | 0,099 |
| B0 chia vùng | Đối chứng FP32, trung bình 3 seed | 12,380 | 21,374 | 0,674 |
| **G3 chia vùng** | **Đối chứng FP32, trung bình 3 seed** | **12,401** | **21,458** | **0,686** |

Cột thời gian dùng cùng lượt đối chứng FP32 cho cả bốn cấu hình. Riêng B0, chia vùng nâng AP nhỏ từ 7,140 lên 12,380 theo hai hàng trong bảng, chênh **5,24 điểm** khi làm tròn. [Thời gian và AP của từng lượt đối chứng](results/refinement.json)

G3 chia vùng đạt kết quả cao nhất trong bốn cấu hình, với **12,401 AP nhỏ** và **21,458 AP tổng**. So với B0 toàn ảnh của đợt chính, chênh lệch giữa hai lượt đánh giá là **+5,261 điểm AP nhỏ** và **+4,840 điểm AP tổng**.

Để tách phần đóng góp của SGC, có thể so hai dòng cuối vì cả hai mô hình đều dùng chia vùng và được đánh giá bằng FP32 trên cùng ba seed. G3 cao hơn B0 **0,021 điểm AP nhỏ** và **0,084 điểm AP tổng**. Đối chứng FP32 cho thấy phần lớn mức tăng đến từ chia vùng, còn SGC đóng góp thêm một mức nhỏ khi đã chia vùng. [Đối chứng FP32 theo seed](results/refinement.json)

### Vì sao thử thêm suy luận chia vùng?

Paper RF-DETR ghi nhận sự đánh đổi giữa độ phân giải, khả năng phát hiện vật thể nhỏ và thời gian suy luận. Trong ảnh VisDrone số 6472, khi thu toàn ảnh về đầu vào 512 × 512, chiều rộng của người đi bộ giảm từ 11 pixel xuống còn khoảng 3 pixel. Hai hình phóng cùng một vùng để minh họa lượng chi tiết còn lại. Khung màu đánh dấu nhãn thật. [RF-DETR, mục Image Resolution](https://arxiv.org/html/2511.09554v1#S3)

| Ảnh gốc · 1.920 × 1.080 | Sau khi thu toàn ảnh về 512 × 512 |
|:---:|:---:|
| ![Người đi bộ trong khung xanh trên ảnh gốc](examples/resolution-original.jpg) | ![Cùng người đi bộ trong khung vàng sau khi thu nhỏ toàn ảnh](examples/resolution-512.jpg) |
| Hộp nhãn rộng **11 px**, cao **30 px** | Hộp nhãn chỉ còn khoảng **3 × 14 px** |

### 🔍 Inference trên cùng một người đi bộ

| Toàn ảnh · bỏ sót | Chia vùng · phát hiện |
|:---:|:---:|
| ![Nhãn thật được đánh dấu vàng, toàn ảnh bỏ sót người đi bộ](examples/g3_detail_0.jpg) | ![Hộp xanh phát hiện người đi bộ khi suy luận chia vùng](examples/g3_detail_512.jpg) |

Cùng checkpoint G3 seed 42 và ảnh validation ID 6472. Sau chia vùng, dự đoán có **score 0,806** và **IoU 0,910** với nhãn. Xem thêm [ví dụ G3 tăng số hộp khớp](examples/largest_TP_gain.jpg), [giảm số hộp khớp](examples/largest_TP_loss.jpg) và [cả hai cùng bỏ sót nhiều](examples/both_miss_many.jpg). Ảnh từ AISKYEYE, Tianjin University. Điều khoản và ghi công ở [datasets](datasets/README.md).

## 🖥️ Web demo

Chọn ảnh VisDrone mẫu hoặc tải ảnh của bạn để đối chiếu **B0 toàn ảnh** và **SGC + chia vùng**. Hai khung dùng chung mức phóng, ngưỡng tin cậy và bộ lọc lớp. Ảnh mẫu 6472 có nút soi một người đi bộ và đối chiếu hộp dự đoán với nhãn thật. [Hướng dẫn chạy web demo](web_demo/README.md)

## 🚀 Chạy lại

Chạy từ thư mục gốc trên Linux x86_64 với Bash, Git, Python 3.10+, uv, curl và GPU NVIDIA tương thích CUDA 12.4. Các lệnh dưới đây tái lập đối chứng FP32 trên **VisDrone test-dev** cho B0 và G3, với hai cách suy luận và ba seed. Số COCO của paper được trích từ bài báo.

### 1. Cài đúng phiên bản và chuẩn bị dữ liệu

```bash
git clone https://github.com/khanhduy2311/SGC-RFDETR.git
cd SGC-RFDETR
bash scripts/setup.sh
source scripts/activate.sh
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'
python -m pytest -q
mkdir -p data/downloads
release=https://github.com/khanhduy2311/SGC-RFDETR/releases/download
for split in train val test-dev; do
  file="VisDrone2019-DET-$split.zip"
  curl -fL --retry 3 -C - "$release/visdrone2019-det/$file" -o "data/downloads/$file" || exit 1
done
python scripts/extract_visdrone.py
sgc prepare --raw data/raw --output data/visdrone_coco --mode hardlink
```

### 2A. Chấm lại sáu checkpoint công bố

```bash
release=https://github.com/khanhduy2311/SGC-RFDETR/releases/download
for seed in 42 123 2026; do
  for model in B0 G3; do
    run="${model}_seed${seed}"
    mkdir -p "runs/published/$run"
    cp "models/$run/config.json" "runs/published/$run/config.json"
    curl -fL --retry 3 -C - "$release/v1.0.0/$run.pt" -o "runs/published/$run/best.pt" || exit 1
  done
done
CUDA_VISIBLE_DEVICES=0 python scripts/reproduce_table.py --runs runs/published
```

Đọc `outputs/reproduced-table/table.json` để xem từng seed và bốn dòng trung bình. Script kiểm tra SHA-256 checkpoint và nhãn test-dev, rồi chạy 12 lượt đánh giá FP32. Đối chiếu cả bốn dòng với các mục test-dev tương ứng trong [số liệu đối chứng FP32](results/refinement.json). Hai dòng toàn ảnh trong bảng tổng hợp của README dùng đợt chính và lượt bổ sung ghi ở cột “Lượt đánh giá”.

### 2B. Tự huấn luyện từ trọng số RF-DETR Small

Sau bước 1, chạy các lệnh sau nếu muốn tạo checkpoint mới. Baseline và G3 phải có cùng seed. Mỗi lần train chạy 40 epoch.

```bash
mkdir -p .cache/weights
curl -fL --retry 3 https://repo.roboflow.com/rfdetr/small_coco/checkpoint_best_regular.pth -o .cache/weights/rf-detr-small.pth
echo 'd81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33  .cache/weights/rf-detr-small.pth' | sha256sum -c - || exit 1
pairs=()
for seed in 42 123 2026; do
  b="runs/retrained/B0_seed$seed"
  g="runs/retrained/G3_seed$seed"
  sgc train --config configs/B0.yaml --seed "$seed" --output "$b" || exit 1
  sgc train --config configs/G3.yaml --seed "$seed" --output "$g" --baseline-run "$b" || exit 1
  pairs+=("$b" "$g")
done
sgc freeze --runs "${pairs[@]}" --output runs/retrained/freeze.json
CUDA_VISIBLE_DEVICES=0 python scripts/reproduce_table.py --runs runs/retrained --freeze runs/retrained/freeze.json --output outputs/retrained-table
```

Để tạo bảng B0/G3 **toàn ảnh theo giao thức huấn luyện ban đầu** (slide baseline và so sánh loss SGC), dùng cùng sáu thư mục trong biến Bash `pairs` của bước 2B:

```bash
for run in "${pairs[@]}"; do
  sgc evaluate --run "$run" --split valid || exit 1
  sgc evaluate --run "$run" --split test --freeze runs/retrained/freeze.json || exit 1
done
sgc report --runs "${pairs[@]}" --split valid --output outputs/retrained-valid
sgc report --runs "${pairs[@]}" --split test --output outputs/retrained-test
```

Checkpoint tự huấn luyện có thể cho sai khác do môi trường phần cứng và phần mềm. Để chạy chẩn đoán H1, dùng `sgc diagnose --run runs/retrained/B0_seed42 --output outputs/H1 --max-images 200`; đối chiếu split và tham số với [giao thức](docs/EVALUATION.md). Các thí nghiệm crop A/B/C có [kết quả riêng](results/crop-guidance.json).

- **Mã gốc:** [RF-DETR upstream](https://github.com/roboflow/rf-detr/tree/091ab7f1e6c2d8f44447fc02f78d162ac84226d4) và bản ZIP trong release. `scripts/vendor.py` tải đúng commit và áp dụng [patch](patches/rfdetr-sgc.patch).
- **Mã cải tiến:** [loss SGC](src/sgc_rfdetr/loss.py), [huấn luyện](src/sgc_rfdetr/training.py), [chia vùng và gộp hộp](src/sgc_rfdetr/refinement.py) và [thực nghiệm crop](scripts/crop_student.py).
- **Tái lập:** [hướng dẫn checkpoint](models/README.md), [giao thức đánh giá](docs/EVALUATION.md) và [ma trận thí nghiệm](docs/EXPERIMENTS.md).

## 📚 Tham khảo

[RF-DETR — Robinson et al.](https://arxiv.org/abs/2511.09554) · [VisDrone — Zhu et al.](https://arxiv.org/abs/2001.06303) · [SAHI — Akyon et al.](https://arxiv.org/abs/2202.06934)
