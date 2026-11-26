"""Build auditable Vietnamese reports and defense slides from completed artifacts only."""
from __future__ import annotations

import argparse
import collections
import html
import json
import os
from pathlib import Path
import re
import statistics
import sys
import time
import zipfile

from nas_storage import job_environment, runtime_lock


def read(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


def display_text(value):
    text=str(value)
    for source,target in {'slicing_vs_full_same_model':'Chia vùng − toàn ảnh',
        'model_vs_B0_same_tile':'Model − B0 (cùng tile)', 'model_vs_B0_full':'Model − B0 (toàn ảnh)'}.items():
        text=text.replace(source,target)
    text=re.sub(r'(\d)(seed|epochs?|steps?|lần|ngày|donor|lượt|điểm|nhóm)\b',r'\1 \2',text)
    text=re.sub(r'\b(seed|epoch|batch|tile|warmup|beta|IoU|maxDets|giai đoạn)(?=\d)',r'\1 ',text)
    return re.sub(r'\b(cả|đủ)(?=\d)',r'\1 ',text)


def build(root, campaign):
    from docx import Document
    from docx.shared import Inches, Pt
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.util import Inches as PInches, Pt as PPt
    from sgc_rfdetr.io import sha256, write_json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination = campaign / "deliverables"
    destination.mkdir(parents=True, exist_ok=True)
    old = root / ".remote-runs/visdrone_final_nas_20261116"
    plan = read(campaign / "plan.json")
    train_state = read(campaign / "training_status.json", {"status": "pending"})
    slice_state = read(campaign / "slicing_status.json", {"status": "pending"})
    training = []
    for folder in sorted((campaign / "runs").glob("*")):
        summary = read(folder / "training_summary.json", {})
        metric = read(folder / "best_metrics.json", {})
        if summary.get("status") == "completed" and summary.get("global_step") == 16200 and metric:
            config = read(folder / "config.json")
            training.append({"name": config["name"], "seed": config["seed"], "run": str(folder.relative_to(root)),
                             "epochs": summary["epochs_completed"], **metric["metrics"]})
    inference, provenance, tasks, official_rows, class_tables = [], [], [], [], []
    for task in sorted((campaign / "tasks").glob("*")):
        state = read(task / "status.json", {})
        tasks.append({"task": task.name, **state})
        result = read(task / "result/summary.json")
        if not result or result["spec"].get("pilot") or state.get("status") != "completed":
            continue
        spec = result["spec"]
        config = read(root / spec["run"] / "config.json")
        inference.append({"task": task.name, "name": config["name"], "seed": config["seed"],
            "split": spec["split"], "precision": spec["precision"], "tile": spec["tile"],
            "full_nms": spec["full_nms"], "seconds": result["median_end_to_end_seconds"],
            "passes": result["mean_passes"], **result["coco"]["metrics"]})
        official=result.get('visdrone_python')
        if official:
            official_rows.append([config['name'],config['seed'],spec['split'],spec['precision'],spec['tile'],
                                  *[f"{official['metrics'][key]:.4f}" for key in ('AP','AP50','AP75','AR_100')]])
        selected=read(campaign/'slicing_selection.json',{}).get('selected')
        if config['seed']==42 and not spec['full_nms'] and (
            (selected and spec['split']=='valid' and spec['tile'] in (0,selected['tile']))
            or (spec['split']=='test' and config['name'] not in ('B0','G3'))):
            class_tables.append((f"{config['name']} seed42 {spec['split']} {spec['precision']} tile{spec['tile']}",
                [[name, f"{data['AP']:.4f}", f"{data['AP50']:.4f}",f"{data['AR']:.4f}"]
                 for name,data in result['coco']['per_class'].items()]))
        provenance.append({"summary": str((task / "result/summary.json").relative_to(root)),
                           "sha256": sha256(task / "result/summary.json"),
                           "checkpoint_sha256": spec["checkpoint_sha256"]})
    grouped = collections.defaultdict(list)
    for row in inference:
        grouped[(row["name"], row["split"], row["precision"], row["tile"], row["full_nms"])].append(row)
    aggregates = []
    for key, rows in sorted(grouped.items()):
        result = dict(zip(("name", "split", "precision", "tile", "full_nms"), key))
        result["seeds"] = [r["seed"] for r in rows]
        result["n"] = len(rows)
        for metric in ("AP", "AP_small", "seconds"):
            values = [r[metric] for r in rows]
            result[metric + "_mean"] = statistics.mean(values)
            result[metric + "_std"] = statistics.stdev(values) if len(values) > 1 else None
        aggregates.append(result)
    pairs = []
    for row in inference:
        if row["full_nms"] and not row["tile"]:
            continue
        if row["tile"] and row["name"] != "B0":
            matched = next((x for x in inference if x["name"] == "B0" and x["seed"] == row["seed"]
                and x["split"] == row["split"] and x["precision"] == row["precision"]
                and x["tile"] == row["tile"] and x["full_nms"] == row["full_nms"]), None)
            if matched:
                pairs.append({"comparison":"model_vs_B0_same_tile", "name":row["name"], "seed":row["seed"],
                    "split":row["split"],"precision":row["precision"],"tile":row["tile"],
                    "delta_AP":row["AP"]-matched["AP"], "delta_AP_small":row["AP_small"]-matched["AP_small"]})
        if row["tile"]:
            base = next((x for x in inference if x["name"] == row["name"] and x["seed"] == row["seed"]
                and x["split"] == row["split"] and x["precision"] == row["precision"]
                and x["tile"] == 0 and not x["full_nms"]), None)
            kind = "slicing_vs_full_same_model"
        elif row["name"] != "B0":
            base = next((x for x in inference if x["name"] == "B0" and x["seed"] == row["seed"]
                and x["split"] == row["split"] and x["precision"] == row["precision"]
                and x["tile"] == 0 and not x["full_nms"]), None)
            kind = "model_vs_B0_full"
        else:
            base = None
        if base:
            pairs.append({"comparison": kind, "name": row["name"], "seed": row["seed"], "split": row["split"],
                          "precision": row["precision"], "tile": row["tile"],
                          "delta_AP": row["AP"] - base["AP"], "delta_AP_small": row["AP_small"] - base["AP_small"]})
    old_test = read(old / "test_report/results.json")
    old_valid = read(old / "validation_report/results.json")
    blocks = []
    def heading(s): blocks.append(("h", s))
    def paragraph(s): blocks.append(("p", s))
    def table(headers, rows): blocks.append(("table", (headers, rows)))
    def fmt(value): return "—" if value is None else f"{value:.4f}"
    heading("SGC-RFDETR: phát hiện vật thể nhỏ trong ảnh drone")
    paragraph("Báo cáo cập nhật từ artifact thực nghiệm. Giai đoạn 1 đã hoàn tất đo lường; giai đoạn 2 là phát triển thăm dò sau khi đã xem test-dev. Chỉ số chưa có được để trống, không dự đoán hoặc thay bằng mục tiêu. Thời điểm UTC: " + time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
    paragraph(f"Trạng thái chạy: huấn luyện={train_state['status']}; chia vùng ảnh={slice_state['status']}. Báo cáo tự sinh cần duyệt khoa học và hình thức trước khi nộp.")
    heading("1. Bài toán")
    paragraph("Đầu vào là ảnh drone nhiều vật thể nhỏ và dày đặc. Đầu ra là các bounding box trong tọa độ ảnh gốc, nhãn thuộc 10 lớp VisDrone và độ tin cậy. Mục tiêu nghiên cứu là cải thiện AP_small của RF-DETR Small trong khi kiểm soát AP tổng, chi phí huấn luyện và tốc độ suy luận. B0 là implementation RF-DETR chính thức được fine-tune theo protocol đồ án; không phải sao chép số liệu paper hay tái lập toàn bộ quá trình tìm kiến trúc NAS của paper.")
    heading("2. Tại sao làm bài toán — motivation")
    paragraph("Resize ảnh drone về 512×512 làm mất chi tiết: trong 343.204 annotation train hợp lệ, 311.863 đối tượng (khoảng 90,87%) có diện tích dưới 32² pixel sau resize. Vật thể nhỏ dễ bị bỏ sót, định vị sai và chịu ảnh hưởng che khuất. RF-DETR dùng nhiều nhóm query trong train nhưng chỉ một nhóm ở inference; đây là tín hiệu sẵn có để nghiên cứu đồng thuận mà không thêm nhánh suy luận.")
    paragraph("H1 khảo sát bất đồng định vị giữa các nhóm theo kích thước đối tượng. H2 hỏi liệu regularization đồng thuận có cải thiện AP_small hay không. H1 quan sát được không chứng minh H2. Kết quả giai đoạn 1 không cho thấy G3 cải thiện trên test-dev, vì vậy giai đoạn 2 kiểm tra lại độ lớn loss, tính tương đối theo kích thước và chất lượng của đồng thuận; đồng thời khảo sát chia vùng ảnh như một hướng tăng độ chính xác có đánh đổi tính toán.")
    heading("3. Method")
    paragraph("Paper nền: Robinson và cộng sự, RF-DETR: Neural Architecture Search for Real-Time Detection Transformers (arXiv:2511.09554, ICLR 2026). Trong đồ án, 13 nhóm query được ghép theo cùng ground truth thông qua Hungarian matching riêng của nhóm; không ghép theo số thứ tự query. Chỉ dùng output decoder cuối cho loss bổ sung. Chất lượng dự đoán ρ = stop_gradient(p_lớp_GT × IoU(box, GT)); chỉ donor có ρ ≥ 0,2 tham gia tạo đồng thuận. Đồng thuận là trung bình box có trọng số ρ, được detach khỏi đồ thị gradient.")
    paragraph("Giai đoạn 1: B0 dùng loss gốc; G0 tăng trọng số supervised localization theo scale; G1 consistency đều; G2 thêm scale; G3 thêm reliability. L_SGC là L1 chuẩn hóa tọa độ, chuẩn hóa theo tổng trọng số, nhân λ(t). λ=0 trong 5 epochs đầu, tăng tuyến tính trong 5 epochs tiếp theo tới 0,1. Kết quả âm vẫn được giữ để kiểm tra giả thuyết.")
    paragraph("Giai đoạn 2 — relative consensus: e=(box−consensus)/(w_GT,h_GT,w_GT,h_GT), mẫu số không nhỏ hơn một pixel sau transform. Dùng SmoothL1(e, beta=0,1), chỉ áp dụng khi có ít nhất hai donor, IoU học viên >0,1 và IoU đồng thuận vượt IoU học viên hơn 0,02. Đồng thuận, chất lượng và mẫu số đều detach; GT chỉ dùng lúc train. Ngưỡng scale=351,6798 pixel² là phân vị 75% từ train; không lấy từ validation/test. Thử λ=0,05/0,1/0,2; thêm đối chứng L1 cũ với λ=1 và cùng ngưỡng scale. Không khẳng định đây là phương pháp đã có hiệu quả trước khi đánh giá.")
    paragraph("Hướng chia vùng lấy cảm hứng từ SAHI (Akyon và cộng sự, ICIP 2022, arXiv:2202.06934). Crop 512/768/1024 pixel trên ảnh gốc, overlap 20%; từng crop resize về input 512. Ghép thêm lượt toàn ảnh, chuyển tọa độ về ảnh gốc, NMS riêng từng lớp ở IoU=0,5, giữ tối đa 300 predictions. Có đối chứng full-only không NMS và full-only có NMS. Đây là nhiều lượt forward; tăng AP nếu có phải báo kèm chi phí, không quy thành lợi ích riêng của SGC hoặc tuyên bố không giảm FPS.")
    paragraph("Protocol train giữ 40 epochs, 16.200 optimizer updates, batch 2 × accumulation 8, BF16, EMA, AdamW LR head 1e−4/encoder 1e−5, giảm LR ở epoch32. Các candidate cùng seed khởi tạo đúng cùng model state B0; kiểm SHA-256 initialization và criterion. Trong lịch 48 giờ, ưu tiên R005 và R010. Chọn bằng validation seed 42 khi ΔAP_small > 0 và ΔAP ≥ −0,1. Kiểm tra trên test-dev rồi lặp seed 123 và 2026 theo thời gian còn lại. Trong mỗi run, checkpoint selection vẫn theo protocol gốc: AP_small, tie tolerance0,01, AP floor B0−0,5. Không chọn lại theo test-dev.")
    heading("4. Data thực nghiệm")
    table(["Split", "Số ảnh", "Vai trò"], [["Train", 6471, "Huấn luyện; thống kê scale"], ["Validation", 548, "Chọn checkpoint và cấu hình"], ["Test-dev", 1610, "Báo cáo mô tả; đã được xem ở giai đoạn1"]])
    paragraph("10 lớp: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor. Ảnh, annotation gốc, conversion COCO và ignore metadata được lưu trên NAS và fingerprint bằng SHA-256. Không dùng test-dev trong gradient. Tuy nhiên, do hướng phát triển được đề xuất sau khi xem kết quả test-dev cũ, test-dev giai đoạn2 không phải holdout độc lập chưa từng quan sát. Muốn khẳng định tổng quát hóa độc lập cần một tập dữ liệu/holdout mới chưa dùng để phát triển.")
    heading("5. Metric và thiết kế đánh giá")
    paragraph("Báo cáo COCO AP trên IoU0,50:0,05:0,95; AP50/AP75; AP_small/medium/large; AR và per-class AP. Thang 0–100, chênh lệch là điểm AP. COCO maxDets=100; không dùng ngưỡng confidence minh họa để tính AP. Small của COCO dựa trên diện tích ảnh gốc, khác scale của training loss sau resize. Ngoài COCO-positive-only, tính protocol VisDrone có ignored regions/score-zero/others; giữ riêng hai protocol, không trộn số liệu. Bộ đánh giá Python đã được kiểm parity với toolkit Octave gốc trong giai đoạn1.")
    paragraph("Các so sánh phải ghép cùng seed, precision, resolution và đường inference. Hướng loss trên L40 dùng BF16; hướng slicing trên RTX8000/P40 dùng FP32 cho cả model và đối chứng, không so trực tiếp chênh lệch với bảng BF16 rồi quy hết cho method. Báo mean±sample std khi đủ3seed, cùng paired delta từngseed. Ba seed chưa đủ cho kết luận thống kê mạnh. Thời gian slicing bao gồm decode, preprocess, transfer, forward, postprocess và merge trên GPU dùng chung; không phải benchmark FPS kiểm soát tải.")
    paragraph("Seed được cố định; torch deterministic chạy ở chế độ warn-only vì grid_sampler_2d_backward_cuda chưa có implementation deterministic. Do đó cùng seed không được hiểu là bảo đảm bitwise identical trên mọi GPU/lần chạy.")
    heading("6. Result")
    paragraph("Giai đoạn1: AP_small validation trung bình B0=10,4802; G3=10,5223. Test-dev B0=7,1398; G3=7,1229, ΔAP_small=−0,0169 điểm và cả3seed đều âm. G3 gốc chưa cải thiện AP_small trung bình trên test-dev. Không dùng một seed thuận lợi để thay kết luận trung bình.")
    table(["Giai đoạn1/test-dev", "Seed", "AP", "AP_small"], [[r["name"],r["seed"],fmt(r["AP"]),fmt(r["AP_small"])] for r in old_test["rows"]])
    heading("6.1. Search loss mới — validation")
    table(["Candidate", "Seed", "Epochs", "AP", "AP_small"], [[r["name"],r["seed"],r["epochs"],fmt(r["AP"]),fmt(r["AP_small"])] for r in training])
    paragraph("Chưa có dòng kết quả nghĩa là run chưa hoàn tất/không có checkpoint hợp lệ; pilot100steps không phải kết quả nghiên cứu. Selection: " + json.dumps(read(campaign / "training_selection.json", {}).get("selected"), ensure_ascii=False))
    heading("6.2. Đánh giá đầy đủ giai đoạn2")
    table(["Model", "Seed", "Split", "Dtype", "Tile/NMS", "AP", "AP_small", "s/ảnh"],
          [[r["name"],r["seed"],r["split"],r["precision"],str(r["tile"])+("/NMS" if r["full_nms"] else ""),fmt(r["AP"]),fmt(r["AP_small"]),fmt(r["seconds"])] for r in inference])
    paragraph("Protocol VisDrone ignore-aware — bảng riêng, không so trực tiếp với COCO-positive-only:")
    table(['Model','Seed','Split','Dtype','Tile','AP','AP50','AP75','AR100'],official_rows)
    for label,rows in class_tables:
        paragraph('Per-class COCO: '+label)
        table(['Lớp','AP','AP50','AR'],rows)
    heading("6.3. Ghép cặp và độ ổn định")
    table(["So sánh", "Model", "Seed", "Split/dtype", "Tile", "ΔAP", "ΔAP_small"],
          [[r["comparison"],r["name"],r["seed"],r["split"]+"/"+r["precision"],r["tile"],fmt(r["delta_AP"]),fmt(r["delta_AP_small"])] for r in pairs])
    table(["Model/split/dtype/tile", "n", "AP mean±std", "AP_small mean±std"],
          [[f'{r["name"]}/{r["split"]}/{r["precision"]}/{r["tile"]}'+("/NMS" if r["full_nms"] else ""),r["n"],
            fmt(r["AP_mean"])+" ± "+fmt(r["AP_std"]),fmt(r["AP_small_mean"])+" ± "+fmt(r["AP_small_std"])] for r in aggregates])
    conclusions=collections.defaultdict(list)
    for row in pairs:
        if row['split']=='test':
            conclusions[(row['comparison'],row['name'],row['precision'],row['tile'])].append(row)
    complete_conclusions=[]
    for key,rows in sorted(conclusions.items()):
        if {r['seed'] for r in rows}!={42,123,2026}:continue
        mean=statistics.mean(r['delta_AP_small'] for r in rows)
        mean_ap=statistics.mean(r['delta_AP'] for r in rows)
        positive=sum(r['delta_AP_small']>0 for r in rows)
        if positive==3 and all(r['delta_AP']>=-.5 for r in rows):
            verdict='cải thiện quan sát được ở cả ba seed'
        elif mean>0:
            verdict='trung bình tăng nhưng chưa cải thiện nhất quán/đạt điều kiện AP tổng ở cả ba seed'
        else:
            verdict='chưa tốt hơn đối chứng về AP_small trung bình'
        complete_conclusions.append(f'{key[0]} / {key[1]} / {key[2]} / tile{key[3]}: {verdict}. '
            f'ΔAP_small={mean:.4f}; ΔAP={mean_ap:.4f}; {positive}/3 seed tăng AP_small. '
            'Đây là quan sát trên test-dev đã được sử dụng trước đó, không phải kiểm chứng độc lập.')
    amendment=read(campaign/'amendment_48h.json',{})
    if amendment:
        selection=read(campaign/'training_selection.json',{}).get('selected')
        verified=[r for r in pairs if selection and r['name']==selection['name']
                  and r['comparison']=='model_vs_B0_full' and r['split']=='test' and r['precision']=='bf16']
        paragraph('Đánh giá SGC theo lịch 48 giờ. Hạn 22 giờ 42 ngày 21/11/2026 theo giờ Việt Nam.')
        if verified:
            mean_delta=statistics.mean(r['delta_AP_small'] for r in verified)
            paragraph(f"Đã hoàn thành {len(verified)}/3 cặp seed cho {selection['name']}. "
                      f"AP_small chênh lệch trung bình {mean_delta:+.5f} điểm trên test-dev. "
                      f"Số seed tăng là {sum(r['delta_AP_small']>0 for r in verified)}/{len(verified)}. "
                      f"AP tổng chênh lệch {statistics.mean(r['delta_AP'] for r in verified):+.5f} điểm.")
        elif time.time()>=amendment['cutoff']:
            paragraph('Đã hết 48 giờ và chưa có cặp test-dev hoàn tất cho loss mới được chọn. Bằng chứng còn thiếu để kết luận về hiệu quả của loss.')
        else:
            paragraph('Đang chờ cặp test-dev của loss mới và B0. Các dòng validation bên trên dùng để chọn cấu hình.')
    for conclusion in complete_conclusions:paragraph(conclusion)
    if not complete_conclusions:paragraph('Chưa có đủ ba seed đánh giá test-dev trong đợt mới để chốt kết luận ghép cặp. Kết quả validation hiện tại chỉ dùng sàng lọc cấu hình.')
    paragraph("Chỉ gọi là cải thiện quan sát được nếu có paired delta dương trên protocol tương ứng; chỉ gọi ổn định trong3seed nếu cả3đều dương và báo rõ độ lớn. Cải thiện do slicing không chứng minh loss SGC tốt hơn; phải so G3/B0 với cùng slicing để tách tác động. Search không đạt ngưỡng sẽ dừng nhánh đó và báo kết quả âm, không hạ tiêu chuẩn sau khi xem test.")
    heading("6.4. Phân tích maxDets300 riêng và ví dụ cố định")
    secondary=[]
    for path in sorted((campaign/'analysis').glob('*_maxdets300.json')):
        item=read(path);secondary.append([path.name.removesuffix('_maxdets300.json'),
            fmt(item['coco']['metrics']['AP']),fmt(item['coco']['metrics']['AP_small'])])
    paragraph("Đây là phân tích phụ trên cùng predictions, tăng maxDets từ100 lên300. Không nhập các giá trị này vào bảng chính hoặc dùng chúng để chọn cấu hình thay cho tiêu chí đã khóa.")
    table(['Task — maxDets300','AP','AP_small'],secondary)
    selected_slice=read(campaign/'slicing_selection.json',{}).get('selected')
    demo_images=[]
    if selected_slice:
        demo_images=sorted((campaign/'analysis'/(selected_slice['task']+'_demo')).glob('*.jpg'))
        paragraph("Minh họa ba ảnh validation có image ID đầu tiên, chọn cố định không theo kết quả tốt/xấu. Trái: toàn ảnh; phải: toàn ảnh kết hợp vùng. Confidence0,3 chỉ để hiển thị, không áp dụng khi tính AP.")
        for path in demo_images:blocks.append(('image',path))
    heading("6.5. Đo tốc độ bổ sung")
    benchmark_state=read(campaign/'benchmark_status.json',{'status':'pending'})
    paragraph("Trạng thái: "+benchmark_state['status']+". Đo alternating B0/G3/B0/G3/B0, batch1, BF16, warmup50, đo300lượt, CUDA synchronize. Chọn lúc GPU ít tải quan sát được, không có quyền đặt GPU độc quyền; báo drift đối chứng và không tuyên bố benchmark độc quyền.")
    benchmark_rows=[]
    for path in sorted(campaign.glob('benchmark_attempt*/summary.json')):
        item=read(path)
        for row in item['measurements']:
            benchmark_rows.append([path.parent.name,row['label'],fmt(row['median_ms']),fmt(row['p90_ms']),fmt(row['fps']),fmt(item['baseline_drift_percent'])])
    table(['Attempt','Model','median ms','p90 ms','FPS','B0 drift %'],benchmark_rows)
    heading("7. Tái lập, giới hạn và trạng thái còn lại")
    paragraph("Source manifest, dataset/checkpoint SHA-256, spec từng task, log, ngân sách VRAM, server/GPU UUID, config và trạng thái được lưu trong thư mục campaign. Runtime dùng env/bin/python; toàn bộ cache/tmp/output trên NAS CS431, không tạo Docker hoặc đổi HOME. Retry tối đa3lần với lỗi tài nguyên/storage đã nhận diện; checkpoint full optimizer/EMA giữ nguyên cấu hình. Lỗi khác được ghi rõ, không biến run lỗi thành kết quả hoàn tất.")
    table(["Task", "Trạng thái", "Server", "GPU"], [[r["task"],r.get("status"),r.get("server",""),r.get("gpu",{}).get("index","")] for r in tasks])
    paragraph("Theo yêu cầu cập nhật, hạn đợt thực nghiệm là 22 giờ 42 ngày 21/11/2026 (giờ Việt Nam). Tiêu chí là chênh lệch AP_small dương. Báo mức tăng, số seed hoàn tất và chênh lệch AP tổng. Thời gian thực phụ thuộc tải GPU dùng chung; không đảm bảo một method sẽ tốt hơn chỉ bằng cách kéo dài search. Các đo tốc độ giai đoạn1 có drift≈50,73%, nên không dùng để tuyên bố FPS tương đương. Báo cáo tự sinh không thay việc duyệt khoa học cuối cùng và không tự xác nhận novelty.")
    heading("Tài liệu tham khảo")
    paragraph("[1] Robinson et al. RF-DETR: Neural Architecture Search for Real-Time Detection Transformers. ICLR2026. https://arxiv.org/abs/2511.09554")
    paragraph("[2] Akyon, Altinuc, Temizel. Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection. ICIP2022. https://arxiv.org/abs/2202.06934")
    paragraph("[3] VisDrone Dataset và evaluation toolkit: https://github.com/VisDrone/VisDrone-Dataset. Phiên bản code và hash được ghi trong third_party.lock.json và manifest của nghiên cứu.")

    # A real-data chart, including the negative original result, never a target as a measured value.
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for name, offset, color in [("B0", -.17, "#1A1A1A"), ("G3", .17, "#0F4C5C")]:
        rows = sorted([r for r in old_test["rows"] if r["name"] == name], key=lambda r:r["seed"])
        ax.bar([i+offset for i in range(len(rows))], [r["AP_small"] for r in rows], width=.32, label=name, color=color)
    ax.set_xticks(range(3), [str(s) for s in sorted([42,123,2026])]); ax.set_xlabel("Seed")
    ax.set_ylabel("Test-dev AP_small (points)"); ax.set_ylim(0,8); ax.legend(frameon=False)
    ax.spines[["top","right"]].set_visible(False); fig.tight_layout()
    fig.savefig(destination / ".original_test.part.png", dpi=180); plt.close(fig)
    os.replace(destination/'.original_test.part.png',destination/'original_test.png')

    # Detailed Word document, real tables, graphics and the complete original-study narrative appendix.
    document = Document()
    document.styles["Normal"].font.name = "Times New Roman"
    document.styles["Normal"].font.size = Pt(11)
    chunks = []
    for kind, value in blocks:
        if kind in ('h','p'):value=display_text(value)
        if kind == "h":
            document.add_heading(value, level=1)
            chunks.append("<h2>"+html.escape(value)+"</h2>")
        elif kind == "p":
            document.add_paragraph(value)
            chunks.append("<p>"+html.escape(value)+"</p>")
        elif kind == 'image':
            document.add_picture(str(value),width=Inches(6))
            chunks.append('<img src="../analysis/'+html.escape(str(value.relative_to(campaign/'analysis')))+'" alt="Fixed validation full image versus tiled inference">')
        else:
            headers, rows = value
            rows=[[display_text(x) for x in row] for row in rows]
            table_doc = document.add_table(rows=1, cols=len(headers)); table_doc.style = "Light Shading Accent 1"
            for cell, text in zip(table_doc.rows[0].cells, headers): cell.text = str(text)
            for row in rows:
                for cell, text in zip(table_doc.add_row().cells, row): cell.text = str(text)
            for row in table_doc.rows:
                for cell in row.cells:
                    for para in cell.paragraphs:
                        for run in para.runs:run.font.size=Pt(8 if len(headers)>6 else 9)
            chunks.append("<table><tr>"+"".join("<th>"+html.escape(str(x))+"</th>" for x in headers)+"</tr>"+
                          "".join("<tr>"+"".join("<td>"+html.escape(str(x))+"</td>" for x in row)+"</tr>" for row in rows)+"</table>")
    document.add_picture(str(destination / "original_test.png"), width=Inches(6))
    document.add_heading("Phụ lục: báo cáo đầy đủ giai đoạn 1", level=1)
    for paragraph_old in Document(old / "report.docx").paragraphs:
        if paragraph_old.text: document.add_paragraph(paragraph_old.text)
    if (old / "research_curves.png").exists(): document.add_picture(str(old / "research_curves.png"), width=Inches(6))
    document.save(destination / ".report.docx.part")
    os.replace(destination/'.report.docx.part',destination/'report.docx')
    style = "body{max-width:1240px;margin:40px auto;padding:24px;font:18px/1.65 Georgia,serif;color:#1a1a1a;background:#f5f1e8}h2{color:#0f4c5c;margin-top:48px}table{border-collapse:collapse;width:100%;font:14px/1.5 Arial,sans-serif}td,th{text-align:left;border-bottom:1px solid #bbb;padding:8px}img{max-width:100%}"
    (destination / ".report.html.part").write_text('<!doctype html><html lang="vi"><meta charset="utf-8"><title>SGC-RFDETR report</title><style>'+style+'</style>'+"".join(chunks)+'<img src="original_test.png" alt="Original paired seed test results"></html>')
    os.replace(destination/'.report.html.part',destination/'report.html')

    # Defense deck: one finding per slide, academic colors, readable 24pt body and source footnotes.
    slides = [
        ("SGC-RFDETR", "Phát hiện vật thể nhỏ trong ảnh drone", ["Nghiên cứu đồng thuận giữa các nhóm query", "B0: RF-DETR Small fine-tune trên VisDrone", "Giai đoạn2: thăm dò sau khi đã quan sát test-dev"]),
        ("Bài toán & motivation", "Giữ chi tiết của vật thể nhỏ", ["6471 ảnh train; 343204 annotation hợp lệ", "90,87% vật thể nhỏ hơn32² sau resize512", "H1: bất đồng giữa nhóm; H2: lợi ích của consistency"]),
        ("Paper nền & vị trí đóng góp", "RF-DETR — Robinson et al., ICLR2026 [1]", ["B0 dùng implementation chính thức với protocol đồ án", "SGC thêm loss huấn luyện, không thêm nhánh inference", "Chia vùng theo hướng SAHI [2] là mở rộng có chi phí"]),
        ("SGC giai đoạn1", "Ghép cùng GT → đánh giá chất lượng → đồng thuận", ["13 nhóm, Hungarian matching theo từng nhóm", "ρ=stopgrad(p_GT × IoU); gate0,2; ≥2donor", "L1(box, stopgrad(consensus)); warmup5+ramp5"]),
        ("Điều chỉnh loss", "Chuẩn hóa sai lệch theo kích thước vật thể", ["SmoothL1((box−consensus)/(w,h,w,h)), beta0,1", "Chỉ dạy khi IoU đồng thuận > IoU học viên +0,02", "λ=0,05/0,1/0,2; đối chứng L1 λ=1"]),
        ("Chia vùng ảnh", "Crop → resize512 → predict → ghép tọa độ → NMS", ["Tile512/768/1024; overlap20%; thêm full-image pass", "NMS0,5 theo lớp; giữ300; COCO maxDets100", "Đo cả AP và chi phí; không gọi là tăng FPS miễn phí"]),
        ("Thiết kế thực nghiệm", "Giữ đối chứng và kiểm soát selection", ["Train6471 / validation548 / test-dev1610", "40epochs; batch2×accumulation8; paired3seeds", "Validation chọn phương án; test-dev đã được xem"]),
        ("Metric", "AP và AP_small theo protocol được ghi rõ", ["COCO AP50:95; AP50/AP75; AR; per-class", "VisDrone ignore-aware được báo riêng", "FP32 slicing / BF16 loss: không trộn precision"]),
        ("Kết quả giai đoạn1", "G3 chưa cải thiện trên test-dev", ["B0 AP_small=7,1398; G3=7,1229", "ΔAP_small=−0,0169; cả3seed đều âm", "H1 không tự chứng minh H2; giữ kết quả âm"]),
        ("Tiến độ giai đoạn2", "Chỉ trình bày số liệu đã đo", [f"Huấn luyện: {train_state['status']}", f"Chia vùng: {slice_state['status']}", f"{len(training)} run train hoàn tất; {len(inference)} lượt đánh giá đủ split"]),
    ]
    for offset in range(0, len(aggregates), 4):
        rows = aggregates[offset:offset+4]
        slides.append(("Kết quả giai đoạn2", "AP_small mean±sample std; n được ghi riêng", [
            f"{r['name']} {r['split']} {r['precision']} tile{r['tile']}: {fmt(r['AP_small_mean'])} ± {fmt(r['AP_small_std'])} (n={r['n']})" for r in rows]))
    slides.extend([
        ("Giới hạn & diễn giải", "Không đồng nhất cải thiện engineering với chứng minh H2", ["Test-dev tái sử dụng: chưa là kiểm chứng độc lập", "3seed; một dataset; shared-GPU timing", "Báo cả thất bại, trade-off và đối chứng NMS"]),
        ("Tái lập & tài liệu", "Artifact thật, protocol rõ, kết luận theo số liệu", ["Config, hash, log, checkpoints và code trên NAS CS431", "[1] arxiv.org/abs/2511.09554", "[2] arxiv.org/abs/2202.06934"]),
    ])
    presentation = Presentation(); presentation.slide_width=PInches(13.333); presentation.slide_height=PInches(7.5)
    slide_html=[]
    for index,(title,subtitle,lines) in enumerate(slides):
        original_title=title
        title,subtitle=display_text(title),display_text(subtitle)
        lines=[display_text(line) for line in lines]
        slide=presentation.slides.add_slide(presentation.slide_layouts[6]); slide.background.fill.solid()
        slide.background.fill.fore_color.rgb=RGBColor.from_string("F5F1E8")
        def textbox(x,y,w,h,text,size,color="1A1A1A"):
            box=slide.shapes.add_textbox(PInches(x),PInches(y),PInches(w),PInches(h)); frame=box.text_frame; frame.word_wrap=True
            for i,line in enumerate(text.split("\n")):
                paragraph=frame.paragraphs[0] if i==0 else frame.add_paragraph(); paragraph.text=line
                paragraph.font.name="Georgia";paragraph.font.size=PPt(size);paragraph.font.color.rgb=RGBColor.from_string(color)
                paragraph.space_after=PPt(22)
        textbox(.7,.5,12, .7,title,34,"0F4C5C"); textbox(.7,1.4,12,1,subtitle,25)
        if original_title=='Kết quả giai đoạn1':
            textbox(.85,2.7,4.2,3.8,"\n".join(lines),22)
            slide.shapes.add_picture(str(destination/'original_test.png'),PInches(5.3),PInches(2.6),width=PInches(7.3))
        else:
            textbox(.85,2.7,11.7,3.8,"\n".join(lines),24)
        textbox(.7,7,12,.3,f"{index+1:02d} | SGC-RFDETR • Exploratory follow-up • Source: campaign artifacts / [1], [2]",10)
        chart='<img style="float:right;width:650px;margin-top:35px" src="original_test.png" alt="Actual original test results">' if original_title=='Kết quả giai đoạn1' else ''
        list_style=' style="width:410px;font-size:24px"' if chart else ''
        slide_html.append('<section><h1>'+html.escape(title)+'</h1><h2>'+html.escape(subtitle)+'</h2>'+chart+'<ul'+list_style+'>'+"".join('<li>'+html.escape(line)+'</li>' for line in lines)+f'</ul><footer>{index+1:02d} | SGC-RFDETR • campaign artifacts / [1], [2]</footer></section>')
    presentation.save(destination / ".defense.pptx.part")
    os.replace(destination/'.defense.pptx.part',destination/'defense.pptx')
    (destination / ".defense.html.part").write_text('<!doctype html><html lang="vi"><meta charset="utf-8"><title>SGC-RFDETR defense</title><style>body{margin:0;background:#ddd;font-family:Georgia,serif;color:#1a1a1a}section{box-sizing:border-box;width:1280px;height:720px;margin:24px auto;padding:48px 64px;background:#f5f1e8;position:relative;page-break-after:always}h1{font-size:44px;color:#0f4c5c;border-bottom:3px double #1a1a1a;padding-bottom:18px}h2{font-size:28px;font-weight:normal}ul{font-size:28px;line-height:1.6;margin-top:54px}li{margin:22px 0}footer{position:absolute;bottom:32px;font-size:14px}@media print{section{margin:0}}</style>'+"".join(slide_html)+'</html>')
    os.replace(destination/'.defense.html.part',destination/'defense.html')
    payload={"training_status":train_state,"slicing_status":slice_state,"training":training,
             "inference":inference,"aggregates":aggregates,"paired":pairs,"provenance":provenance,
             "conclusions":complete_conclusions,"updated":time.time(),"post_test_exploratory":True,"review_status":"requires_final_scientific_and_visual_review"}
    write_json(destination / "results.json",payload)
    write_json(destination / "artifact_checks.json", {"docx_zip_ok":zipfile.ZipFile(destination/'report.docx').testzip() is None,
        "pptx_zip_ok":zipfile.ZipFile(destination/'defense.pptx').testzip() is None,"slides":len(slides),
        "plan_sha256":sha256(campaign/'plan.json'),"report_source_sha256":sha256(Path(__file__)),
        "packages":read(campaign/'report_build/package_install.json',{}).get('install',[]),
        "pillow_override":read(campaign/'report_build/pillow_install.json',{}).get('install',[])})
    with zipfile.ZipFile(destination/'.source_and_report.zip.part','w',zipfile.ZIP_DEFLATED) as bundle:
        paths=set()
        for pattern in ('src/**/*.py','scripts/*.py','tests/*.py','configs/**/*','docs/**/*',
                        'README*','pyproject.toml','requirements*','third_party.lock.json','patches/**/*'):
            paths.update(p for p in root.glob(pattern) if p.is_file())
        for p in sorted(paths):bundle.write(p,p.relative_to(root))
        bundle.write(campaign/'plan.json','campaign/plan.json')
        for filename in ('report.docx','report.html','defense.pptx','defense.html','original_test.png','results.json'):
            bundle.write(destination/filename,'deliverables/'+filename)
        for pattern in ('tasks/*/spec.json','tasks/*/status.json','runs/*/config.json','runs/*/method.json',
                        'runs/*/training_summary.json','runs/*/best_metrics.json','runs/*/initialization.json',
                        'runs/*/baseline_reference.json','*selection.json','*freeze.json','storage_audit_live.json',
                        'supplementary_sources.json','amendment_48h.json'):
            for p in campaign.glob(pattern):bundle.write(p,'campaign/'+str(p.relative_to(campaign)))
        for label,paths in (('B0',plan['baselines']),('G3',plan['original_g3'])):
            for seed,run in paths.items():
                for filename in ('config.json','best_metrics.json','training_summary.json','initialization.json'):
                    p=root/run/filename
                    if p.exists():bundle.write(p,f'original_runs/{label}_{seed}/{filename}')
        for p in demo_images:bundle.write(p,'analysis/'+str(p.relative_to(campaign/'analysis')))
    os.replace(destination/'.source_and_report.zip.part',destination/'source_and_report.zip')
    write_json(destination/'completion.json',{
        'training_controller':train_state.get('status'),'slicing_controller':slice_state.get('status'),
        'measured_tasks_complete':all(s.get('status')=='finished' and s.get('search_completed',False)
            and s.get('evaluation_completed',True) for s in (train_state,slice_state)),
        'final_scientific_visual_review_complete':False,'updated':time.time()})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--campaign',required=True);parser.add_argument('--watch',action='store_true');args=parser.parse_args()
    root=Path.cwd().resolve();campaign=root/args.campaign
    os.environ.update(job_environment(root,campaign/f'report_runtime_{os.getuid()}'))
    sys.path.insert(0,str(root/'src'));sys.path.insert(0,str(root/'.tools/report_packages'))
    with runtime_lock('refinement_report:'+str(campaign)):
        while True:
            build(root,campaign)
            states=[read(campaign/(role+'_status.json'),{}).get('status') for role in ('training','slicing')]
            terminal={'finished','pilot_failed','pilot_no_active_pairs','controller_failed'}
            analysis_finished=read(campaign/'analysis_status.json',{}).get('status')=='finished'
            benchmark_finished=read(campaign/'benchmark_status.json',{}).get('status') in {'finished','finished_unstable_or_failed','deadline_no_stable_measurement'}
            if not args.watch or (all(s in terminal for s in states) and analysis_finished and benchmark_finished) or time.time()>=read(campaign/'amendment_48h.json',{'cutoff':read(campaign/'plan.json')['report_deadline']})['cutoff']+60:
                break
            time.sleep(60)


if __name__=='__main__':main()
