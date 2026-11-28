# Demo đối chiếu RF-DETR trên ảnh drone

Chọn một trong ba ảnh VisDrone validation hoặc tải một ảnh JPG, PNG, WebP. Máy chủ đọc ảnh trong RAM và chạy hai checkpoint **seed 42** trên cùng ảnh đã chuẩn hóa hướng EXIF. B0 là RF-DETR Small fine-tune trên VisDrone, suy luận toàn ảnh. G3 được huấn luyện với loss SGC và suy luận toàn ảnh kết hợp các cửa sổ 512 px chồng lấn 20%, gộp bằng NMS theo lớp ở IoU 0,5. Hai nhánh đều dùng FP32.

![Hai nhánh suy luận trên cùng một ảnh VisDrone](preview.webp)

### Khởi chạy từ bản phát hành GitHub

Từ gốc repository, chạy một lần:

```bash
bash scripts/setup.sh
source scripts/activate.sh
for model in B0 G3; do
  run="${model}_seed42"
  mkdir -p "runs/published/$run"
  cp "models/$run/config.json" "runs/published/$run/config.json"
  curl -fL --retry 3 -C - "https://github.com/khanhduy2311/SGC-RFDETR/releases/download/v1.0.0/$run.pt" -o "runs/published/$run/best.pt" || exit 1
done
```

Đối chiếu SHA-256 với [manifest checkpoint](../models/manifest.json). Ba ảnh mẫu đã đi kèm demo. Chạy từ gốc repo trong terminal có môi trường dự án:

```bash
source scripts/activate.sh
env/bin/python web_demo/app.py --device cuda:0 --port 7861
```

Mở [demo cục bộ](http://127.0.0.1:7861/). Dùng `--host` để chọn địa chỉ mạng LAN hoặc `--device cpu` để chạy CPU. Khi dùng các run huấn luyện có sẵn, truyền `--baseline /path/to/B0_run --sgc /path/to/G3_run`. Mỗi thư mục chứa cặp `config.json` và `best.pt` tương ứng.

### Trình bày trên lớp

1. Mở **Phố đi bộ · 6472** ở ngưỡng 0,30, rồi chọn **Soi người đi bộ 11 × 30 px**. Hai khung cùng phóng 8× vào nhãn VisDrone số 343255. Nét đứt trắng là hộp nhãn thật. Dòng dưới ảnh tính IoU từ các dự đoán đang hiển thị, chỉ nhận hộp đúng lớp có IoU ≥ 0,5.
2. Tải một ảnh khác để chạy cả hai mô hình. Nhấn vào vị trí muốn soi ở bất kỳ khung nào. Ngưỡng và bộ lọc lớp áp dụng đồng thời. Thời gian từng nhánh gồm tiền xử lý, các lượt forward và hậu xử lý, tùy tải máy. Số hộp hiển thị là số dự đoán qua bộ lọc. Độ chính xác trên tập test-dev nằm ở phần **Phương pháp và kết quả thực nghiệm**.

Ảnh tải lên được xử lý trong bộ nhớ, tối đa 12 MiB, 12 megapixel và 4.096 px mỗi cạnh. Mỗi tiến trình xử lý một ảnh tại một thời điểm.

Ảnh mẫu validation 6472, 6622 và 6882 của AISKYEYE, Tianjin University, chia sẻ theo [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Font Be Vietnam Pro đi kèm [giấy phép SIL Open Font License](static/fonts/OFL.txt).
