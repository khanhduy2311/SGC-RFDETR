# VisDrone2019-DET

AISKYEYE team, Lab of Machine Learning and Data Mining, Tianjin University. Nguồn: [VisDrone Dataset](https://github.com/VisDrone/VisDrone-Dataset) và [bài báo](https://arxiv.org/abs/2001.06303). Các ảnh ví dụ trong báo cáo và slide được cắt, phóng to hoặc vẽ thêm hộp dự đoán từ ảnh VisDrone. Theo [dataset card, mục Copyright Information](https://huggingface.co/datasets/Voxel51/VisDrone2019-DET#copyright-information), dữ liệu và các ảnh minh họa sửa đổi được chia sẻ theo [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).

Lấy train, validation và test-dev qua [GitHub Release](https://github.com/khanhduy2311/SGC-RFDETR/releases) hoặc qua URL chính thức trong [manifest](manifest.json). Manifest chứa tên file, số byte, SHA-256 và số ảnh đã kiểm tra. Đặt đúng tên ZIP trong `data/downloads/`.

```bash
mkdir -p data/downloads
gh release download visdrone2019-det -p 'VisDrone2019-DET-*.zip' -D data/downloads
python scripts/extract_visdrone.py
sgc prepare --raw data/raw --output data/visdrone_coco --mode hardlink
```

| Split | Ảnh | Dùng cho |
|---|---:|---|
| Train | 6.471 | Fine-tune |
| Validation | 548 | Chọn cấu hình và checkpoint |
| Test-dev | 1.610 | Đánh giá |
