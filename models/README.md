# Checkpoint

Xem [manifest](manifest.json) và [release v1.0.0](https://github.com/khanhduy2311/SGC-RFDETR/releases/tag/v1.0.0). Các checkpoint chọn lọc chứa trọng số mô hình để đánh giá và demo.

```bash
for run in B0_seed42 G3_seed42; do
  mkdir -p "runs/$run"
  cp "models/$run/config.json" "runs/$run/config.json"
  gh release download v1.0.0 -p "$run.pt" -O "runs/$run/best.pt"
done

sgc demo --b0 runs/B0_seed42 --g3 runs/G3_seed42 \
  --image data/visdrone_coco/valid/0000001_02999_d_0000005.jpg \
  --output outputs/demo.jpg --device cuda:0
```

Các file JSON trong `results/` phản ánh checkpoint và thư mục của lượt chạy thực nghiệm. Bản phát hành giữ nguyên tensor và cấu hình mô hình, với đường dẫn lưu trữ được chuyển sang dạng tương đối để tái sử dụng trong một checkout khác.
