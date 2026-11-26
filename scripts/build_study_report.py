"""Build an evidence-linked Vietnamese research report from completed frozen experiments."""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sgc_rfdetr.config import CLASSES
from sgc_rfdetr.io import read_json, sha256, write_json
from sgc_rfdetr.protocol import verify_frozen


def number(value):
    return "—" if value is None else f"{value:.4f}"


def build(job):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plan = read_json(job / "plan.json")
    validation = read_json(job / "validation_report/results.json")
    test = read_json(job / "test_report/results.json")
    if not test["fair_comparison"] or len(test["rows"]) != 6:
        raise ValueError("Final report needs all six fair, frozen test evaluations")
    for run in plan["final_runs"]:
        verify_frozen(run, job / "freeze.json")
    sections, text_paragraphs = [], []

    def paragraph(text):
        sections.append("<p>" + html.escape(text) + "</p>")
        text_paragraphs.append(text)

    def heading(text):
        sections.append("<h2>" + html.escape(text) + "</h2>")
        text_paragraphs.append(text)

    def table(headers, rows):
        sections.append(
            "<table><thead><tr>"
            + "".join("<th>" + html.escape(str(v)) + "</th>" for v in headers)
            + "</tr></thead><tbody>"
        )
        text_paragraphs.append(" | ".join(headers))
        for row in rows:
            sections.append("<tr>" + "".join("<td>" + html.escape(str(v)) + "</td>" for v in row) + "</tr>")
            text_paragraphs.append(" | ".join(map(str, row)))
        sections.append("</tbody></table>")

    def link(path, label):
        relative = os.path.relpath(Path(path).resolve(), job.resolve())
        sections.append(f'<p><a href="{html.escape(relative)}">{html.escape(label)}</a></p>')

    heading("1. Bài toán đang làm gì?")
    paragraph(
        "Đồ án SGC-RFDETR nghiên cứu phát hiện vật thể nhỏ trong ảnh chụp từ UAV. Đầu vào là một ảnh RGB; đầu ra là tập bounding box, nhãn lớp và độ tin cậy. Bộ dữ liệu VisDrone2019-DET có 10 lớp mục tiêu. Bài toán khó ở những vật thể chỉ chiếm rất ít pixel, thường xuất hiện dày đặc và bị che khuất."
    )
    paragraph(
        "Mô hình nền là RF-DETR Small, dựa trên paper RF-DETR: Neural Architecture Search for Real-Time Detection Transformers (Robinson và cộng sự, ICLR 2026). B0 là bản fine-tune trên VisDrone theo giao thức đồ án; số liệu B0 được đo lại, không sao chép từ bảng kết quả paper. Đồ án tập trung vào phương pháp huấn luyện bổ sung, không tiến hành lại toàn bộ neural architecture search của paper."
    )
    heading("2. Motivation — Tại sao làm bài toán?")
    paragraph(
        "Phát hiện người và phương tiện từ UAV hữu ích cho quan sát giao thông và phân tích cảnh. Khi vật thể nhỏ, sai lệch vài pixel có thể làm IoU giảm mạnh. RF-DETR huấn luyện với nhiều nhóm truy vấn; các nhóm có thể cung cấp những dự đoán khác nhau cho cùng một vật thể đã được gán nhãn. Đề tài kiểm tra khả năng khai thác các dự đoán này như tín hiệu huấn luyện bổ sung mà không thêm teacher riêng."
    )
    paragraph(
        "H1: vật thể nhỏ có bất đồng giữa các nhóm cao hơn và bất đồng liên hệ với sai số định vị. H2: loss nhất quán có xét kích thước và độ tin cậy cải thiện AP_small ở cùng độ phân giải và đường suy luận. H1 là quan sát; H1 được ủng hộ không tự chứng minh H2. Các nhóm cũng có thể đồng thuận vào một hộp sai, vì vậy cần kiểm tra chất lượng và báo cáo kết quả âm."
    )
    heading("3. Method — Phương pháp")
    paragraph(
        "Với mỗi ảnh, Hungarian matching chạy riêng cho từng nhóm query. Các dự đoán được căn chỉnh theo cùng chỉ số ground-truth trong cùng ảnh; không ghép theo vị trí query. SGC chỉ dùng đầu ra decoder cuối và các chỉ số matching đã có, không chạy thêm một lượt Hungarian. Backbone, decoder và đường inference được giữ nguyên."
    )
    paragraph(
        "Gọi b_ig là hộp dự đoán của nhóm g cho vật thể i; p_ig là xác suất lớp ground-truth; y_i là hộp ground-truth. Chất lượng ρ_ig = stopgrad(p_ig × IoU(b_ig,y_i)). Với G3, r_ig = ρ_ig × 1[ρ_ig ≥ 0.2] × valid_ig. Chỉ vật thể còn ít nhất hai nhóm hợp lệ mới tham gia. Hộp đồng thuận c_i = stopgrad(Σ_g r_ig b_ig / max(Σ_g r_ig, ε))."
    )
    paragraph(
        "Trọng số w_i = 2 nếu diện tích ground-truth sau transform nhỏ hơn 1024 pixel², ngược lại bằng 1. L_SGC = λ(t) × Σ_i,g w_i r_ig ||b_ig − c_i||₁ / max(Σ_i,g w_i r_ig, ε). Loss tổng bằng loss RF-DETR gốc cộng L_SGC. Reliability và consensus được detach; geometry và reduction dùng float32. Không có cặp hợp lệ thì trả zero có thể backpropagate."
    )
    paragraph(
        "λ = 0 trong 5 epoch đầu; tăng tuyến tính đến 0.1 từ epoch 5 đến epoch 10, rồi giữ nguyên. Gate loại dự đoán chất lượng thấp khỏi cả việc tạo và nhận tín hiệu đồng thuận, nhưng các dự đoán đó vẫn học từ nhãn thật. SGC không thêm tham số hoặc nhóm query vào inference."
    )
    table(
        ["Biến thể", "Thay đổi"],
        [
            ["B0", "RF-DETR Small, loss gốc, không SGC"],
            ["G0", "Đối chứng scale weighting cho supervised L1/GIoU ở decoder cuối"],
            ["G1", "Consistency với trọng số đồng đều"],
            ["G2", "G1 + trọng số theo kích thước"],
            ["G3", "G2 + reliability và quality gate"],
        ],
    )
    paragraph(
        "Cấu hình chính: 512×512, 40 epoch, 16200 optimizer updates, batch vật lý 2, accumulation 8, effective batch 16; BF16; EMA; 13 nhóm, 300 query/nhóm khi train. AdamW với LR head 1e−4, LR encoder 1e−5, weight decay 1e−4, clip norm 0.1; LR giảm tại epoch 32. Tất cả biến thể cùng seed dùng cùng trạng thái khởi tạo pretrained, dữ liệu, augmentation và protocol. B0/G3 được chạy ghép cặp trên seed 42, 123, 2026."
    )
    paragraph(
        "Checkpoint chọn bằng AP_small validation. Trong tolerance 0.01 điểm, ưu tiên AP tổng cao hơn. G3 phải có AP ≥ B0 cùng seed − 0.5 điểm. Cấu hình và checkpoint được khóa bằng SHA-256 trước khi đọc kết quả test-dev; không chọn lại seed, checkpoint hoặc threshold từ test."
    )
    link("docs/METHOD.md", "Đặc tả phương pháp và các giới hạn triển khai")
    heading("4. Data thực nghiệm")
    table(
        ["Split chính thức", "Số ảnh", "Vai trò"],
        [
            ["Train", 6471, "Học tham số, thống kê dữ liệu"],
            ["Validation", 548, "Chọn checkpoint, ablation, H1"],
            ["Test-dev", 1610, "Đánh giá cuối sau khi khóa lựa chọn"],
        ],
    )
    paragraph(
        "Giữ nguyên split chính thức; tổng cộng 8629 ảnh. Các lớp: "
        + ", ".join(CLASSES)
        + ". COCO-positive-only giữ nhãn dương score=1 thuộc lớp 1–10 và clip hộp theo ảnh gốc. Metadata và TXT gốc được giữ lại để chấm VisDrone có ignore; không giả lập ignored regions bằng COCO iscrowd. Nhãn others không được chuyển thành một lớp mục tiêu."
    )
    paragraph(
        "Kích thước “small” trong loss được tính sau transform về 512×512; AP_small trong đánh giá COCO dùng diện tích ở ảnh gốc. Hai khái niệm này không đồng nhất. Resize có thể làm phần lớn đối tượng nhận cùng trọng số 2, khiến scale weighting gần như triệt tiêu qua phép chuẩn hóa."
    )
    for path in (
        "outputs/qa_visdrone_train/qa_train.json",
        "outputs/qa_visdrone_valid/qa_valid.json",
        "data/visdrone_coco/meta/manifest.json",
        "env/locks/versions.json",
    ):
        link(path, path)
    heading("5. Metric — Chỉ số đánh giá")
    paragraph(
        "COCO AP lấy trung bình trên IoU 0.50:0.05:0.95 và 101 mức recall; báo cáo AP, AP50, AP75, AP_small/medium/large, AR và per-class AP. Thang số trong báo cáo là điểm 0–100; chênh lệch là điểm AP, không phải phần trăm tương đối. Inference giữ top-k num_select=300 và COCO maxDets=100, không thêm NMS hoặc dùng confidence threshold của demo để tính AP."
    )
    paragraph(
        "VisDrone được báo cáo riêng bằng toolkit commit 005445782213e20cb91bc50a597db3dd949e749a, chạy các hàm MATLAB gốc bằng Octave. Toolkit có ignore-region rasterization, ignored GT, caps 1/10/100/500 và VOC precision-envelope AP; không đổi tên các số này thành COCO AP. Phiên bản khóa còn giữ cách tổng hợp lặp evalClass và mẫu số recall bao gồm ignored GT còn lại."
    )
    paragraph(
        "Độ ổn định dùng mean ± sample standard deviation (ddof=1) trên ba seed và chênh lệch ghép cặp G3−B0. Ba seed không đủ để tự khẳng định ý nghĩa thống kê mạnh. H1 dùng bất đồng pairwise 1−IoU và tương quan Spearman với sai số định vị; không diễn giải tương quan là nhân quả."
    )
    paragraph(
        "Benchmark: batch=1, PyTorch eager, BF16, cùng GPU và độ phân giải; 50 warm-up, 300 lượt đo, CUDA synchronize trước/sau mỗi lượt. Median latency, p90, FPS=1000/median_ms và peak allocated VRAM chỉ đo model forward, không bao gồm đọc ảnh, truyền dữ liệu và postprocess. GPU-hours ghi theo thời gian chiếm GPU của run, không phải số giờ GPU bận 100%."
    )
    heading("6. Result — Kết quả thực nghiệm")
    table(
        ["Validation", "Seed", "AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large"],
        [
            [
                r["name"],
                r["seed"],
                *[number(r[k]) for k in ("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large")],
            ]
            for r in validation["rows"]
        ],
    )
    table(
        ["Test-dev", "Seed", "AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large"],
        [
            [
                r["name"],
                r["seed"],
                *[number(r[k]) for k in ("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large")],
            ]
            for r in test["rows"]
        ],
    )
    for label, result in [("Validation", validation), ("Test-dev", test)]:
        table(
            [label + " — mean ± sample std", "AP", "AP_small"],
            [
                [
                    name,
                    *[
                        f"{number(result['aggregate'][name][k]['mean'])} ± {number(result['aggregate'][name][k]['std'])}"
                        for k in ("AP", "AP_small")
                    ],
                ]
                for name in ("B0", "G3")
            ],
        )
        table(
            [label + " — paired delta", "ΔAP", "ΔAP_small"],
            [
                [r["seed"], number(r["delta_AP"]), number(r["delta_AP_small"])]
                for r in result["paired_G3_minus_B0"]
            ],
        )
    table(
        ["Run", "Seed", "GPU-hours theo wall time", "Peak allocated train MiB"],
        [
            [
                r["name"],
                r["seed"],
                number(r.get("gpu_hours")),
                number(r["peak_train_bytes"] / 1024**2) if r.get("peak_train_bytes") is not None else "—",
            ]
            for r in validation["rows"]
        ],
    )
    gate_rows = []
    for run in plan["final_runs"]:
        cfg = read_json(Path(run) / "config.json")
        if cfg["name"] != "G3":
            continue
        eligible, total, observations = 0.0, 0.0, 0
        for log in (Path(run) / "logs").rglob("metrics.csv"):
            with log.open(newline="") as handle:
                for row in csv.DictReader(handle):
                    e, t = row.get("sgc/eligible_small_step"), row.get("sgc/small_objects_step")
                    if e and t:
                        eligible += float(e)
                        total += float(t)
                        observations += 1
        gate_rows.append([cfg["seed"], observations, number(eligible / total) if total else "—"])
    table(["G3 — seed", "Số minibatch có log gate", "Eligible small / total small trong log"], gate_rows)
    paragraph(
        "Thống kê gate chỉ tổng hợp minibatch có log; cùng vật thể có thể xuất hiện nhiều lần qua các epoch. Đây không phải tỷ lệ vật thể duy nhất của toàn dataset. Nếu không có cột log tương ứng, giá trị được để trống thay vì suy đoán."
    )
    delta = np.array([r["delta_AP_small"] for r in test["paired_G3_minus_B0"]])
    paragraph(
        f"Test-dev: ΔAP_small trung bình = {delta.mean():.4f} điểm, sample std của paired delta = {delta.std(ddof=1):.4f}; {sum(delta > 0)}/3 seed có chênh lệch dương. Mục tiêu ≥1 điểm AP_small trong đề cương là mục tiêu nghiên cứu. Kết quả chỉ được xem là đạt mục tiêu trung bình khi chênh lệch thực tế đạt ngưỡng đó; mức tăng nhỏ không được diễn giải thành cải thiện mạnh hoặc ổn định chỉ dựa vào dấu dương."
    )
    official_rows, provenance = [], {}
    for run in plan["final_runs"]:
        cfg = read_json(Path(run) / "config.json")
        label = f"{cfg['name']}_{cfg['seed']}"
        official = read_json(job / "official" / f"{label}.json")
        official_rows.append(
            [
                label,
                *[
                    number(official["metrics"][k])
                    for k in ("AP", "AP50", "AP75", "AR_1", "AR_10", "AR_100", "AR_500")
                ],
            ]
        )
        provenance[label] = {
            "run": run,
            "checkpoint_sha256": sha256(Path(run) / "best.pt"),
            "config_sha256": sha256(Path(run) / "config.json"),
        }
        link(Path(run) / "evaluation/test/coco.json", label + " — per-class AP, recall và PR arrays")
    table(["VisDrone official", "AP", "AP50", "AP75", "AR1", "AR10", "AR100", "AR500"], official_rows)
    parity = read_json(job / "parity/result.json")
    paragraph(
        f"Đối chiếu Python/Octave trên {parity['images']} ảnh validation thật: {parity['status']}. So số lượng sau lọc ignore và trạng thái TP/FP/ignored ở IoU .5/.75, caps 1/10/100/500; đồng thời so AP/AR tổng với tolerance 1e−8 điểm trên cùng TXT đã serialize. Đối chiếu subset không có nghĩa mọi phiên bản leaderboard VisDrone đều dùng cùng semantics."
    )
    link(job / "parity/result.json", "Kết quả đối chiếu evaluator và sai số từng metric")
    h1 = read_json("outputs/study_20261111/h1_review.json")
    table(
        ["H1 split", "Ảnh", "Matching coverage", "1−IoU small", "medium", "large", "Spearman"],
        [
            [
                split,
                r["images"],
                number(r["matching_coverage"]),
                *[number(r["mean_disagreement_by_original_scale"][s]) for s in ("small", "medium", "large")],
                number(r["spearman_overall"]),
            ]
            for split, r in h1["reports"].items()
        ],
    )
    paragraph(
        "H1 cho bằng chứng quan sát về bất đồng theo scale và quan hệ với lỗi định vị. Nếu H2 không đạt, những khả năng cần phân tích gồm thông tin bị mất do resize, trọng số scale gần hằng số, gate bỏ nhiều vật thể khó, λ hoặc gradient quá yếu, các nhóm tương quan cao, hoặc consensus kém hơn nhãn thật. Đây là các giả thuyết giải thích; không khẳng định nguyên nhân nếu chưa có thí nghiệm kiểm chứng."
    )
    benches = [(p.stem, read_json(p)) for p in sorted((job / "benchmark").glob("benchmark_[0-4]_*.json"))]
    if len(benches) != 5:
        raise ValueError("Need five bracketed final benchmark measurements")
    base = [r["median_ms"] for name, r in benches if name.endswith("B0")]
    drift = float((max(base) - min(base)) / np.median(base))
    shared = False
    for path in (job / "benchmark").glob("*_processes.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            shared |= any(p["pid"] != row["own_pid"] for p in row["processes"])
    table(
        ["Benchmark", "Median ms", "p90 ms", "FPS", "VRAM allocated MiB"],
        [
            [
                name,
                number(r["median_ms"]),
                number(r["p90_ms"]),
                number(r["fps"]),
                number(r["peak_allocated_bytes"] / 1024**2),
            ]
            for name, r in benches
        ],
    )
    paragraph(
        f"Độ dao động median của các lượt B0 xen kẽ: {drift * 100:.2f}%. Có tiến trình GPU khác được quan sát: {shared}. Các phép đo trên GPU dùng chung chỉ mô tả điều kiện đo thực tế; không dùng chúng để khẳng định tăng tốc hoặc latency tương đương có kiểm soát. Kiến trúc inference giống nhau được xác minh riêng bằng số query, shape và số tham số."
    )
    write_json(
        job / "benchmark/interpretation.json",
        {
            "reference_drift_fraction": drift,
            "other_gpu_processes_observed": shared,
            "controlled_speed_claim_allowed": not shared and drift <= 0.1,
        },
    )
    # Export actual learning curves and paired deltas.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name in ("B0", "G3"):
        run = next(
            r
            for r in plan["final_runs"]
            if read_json(Path(r) / "config.json")["name"] == name
            and read_json(Path(r) / "config.json")["seed"] == 42
        )
        points = [read_json(p) for p in sorted((Path(run) / "validation").glob("epoch_*.json"))]
        axes[0].plot([p["epoch"] + 1 for p in points], [p["metrics"]["AP_small"] for p in points], label=name)
    axes[0].set(xlabel="Epoch", ylabel="Validation AP_small")
    axes[0].legend()
    axes[1].bar([str(r["seed"]) for r in test["paired_G3_minus_B0"]], delta)
    axes[1].axhline(0, color="black", linewidth=0.7)
    axes[1].set(xlabel="Seed", ylabel="Test-dev paired delta AP_small")
    fig.tight_layout()
    fig.savefig(job / "research_curves.png", dpi=180)
    plt.close(fig)
    sections.append('<img src="research_curves.png" alt="Learning curves and paired AP_small deltas">')
    # Balanced qualitative cases selected by declared error criteria, not model selection.
    errors = {name: read_json(job / "errors" / name / "errors.json") for name in ("B0", "G3")}
    images = {name: {r["image_id"]: r for r in x["images"]} for name, x in errors.items()}
    ids = sorted(images["B0"])

    def difference(i):
        return images["G3"][i]["true_positive"] - images["B0"][i]["true_positive"]

    selection = {
        "largest_TP_gain": max(ids, key=difference),
        "largest_TP_loss": min(ids, key=difference),
        "both_miss_many": max(ids, key=lambda i: min(images["B0"][i]["misses"], images["G3"][i]["misses"])),
        "densest": max(ids, key=lambda i: images["B0"][i]["ground_truth"]),
    }
    preds = {}
    for name in ("B0", "G3"):
        run = next(
            r
            for r in plan["final_runs"]
            if read_json(Path(r) / "config.json")["name"] == name
            and read_json(Path(r) / "config.json")["seed"] == 42
        )
        group = defaultdict(list)
        for record in read_json(Path(run) / "evaluation/test/predictions.json"):
            group[record["image_id"]].append(record)
        preds[name] = group
    (job / "demo").mkdir(exist_ok=True)
    for label, i in selection.items():
        filename = images["B0"][i]["file_name"]
        with Image.open(Path("data/visdrone_coco/test") / filename) as source:
            picture = source.convert("RGB")
        canvas = Image.new("RGB", (picture.width * 2, picture.height + 40), "black")
        draw = ImageDraw.Draw(canvas)
        for j, name in enumerate(("B0", "G3")):
            offset = j * picture.width
            canvas.paste(picture, (offset, 40))
            draw.text((offset + 8, 12), name + " | score >=0.30", fill="white")
            for r in preds[name][i]:
                if r["score"] < 0.3:
                    continue
                x, y, w, h = r["bbox"]
                draw.rectangle((offset + x, y + 40, offset + x + w, y + h + 40), outline="lime", width=2)
                draw.text(
                    (offset + x, y + 40), f"{CLASSES[r['category_id'] - 1]} {r['score']:.2f}", fill="yellow"
                )
        canvas.save(job / "demo" / f"{label}.jpg", quality=90)
        sections.append(
            f'<h3>{html.escape(label)} — image {i}</h3><img src="demo/{label}.jpg" alt="B0 and G3">'
        )
    write_json(
        job / "demo/selection.json",
        {
            "threshold": 0.3,
            "iou": 0.5,
            "seed": 42,
            "policy": "post-test descriptive TP gain/loss, both misses, density; no tuning",
            "images": selection,
        },
    )
    paragraph(
        "Các hình dùng cùng confidence=0.3, IoU=0.5 cho phân tích TP/miss, seed 42. Có ca tăng TP nhiều nhất, giảm TP nhiều nhất, cùng bỏ sót nhiều và cảnh dày đặc nhất. Đây là ví dụ mô tả sau đánh giá; không đại diện cho trung bình toàn bộ dữ liệu, không dùng để thay cấu hình."
    )
    for name in ("B0", "G3"):
        table(
            [name + " — lỗi theo scale", "Số GT", "Recall@0.3/0.5", "Miss rate"],
            [
                [s, r["objects"], number(r["recall"]), number(r["miss_rate"])]
                for s, r in errors[name]["breakdown"]["scale"].items()
            ],
        )
        link(job / "errors" / name / "errors.json", name + " — chi tiết lỗi theo class, occlusion, density")
    paragraph(
        "Giới hạn: một bộ dữ liệu chính, một kích cỡ mô hình, ba seed, fixed 512×512, single-GPU training; chưa chứng minh novelty đầy đủ chỉ bằng việc kết hợp weighting và consistency. G4/G5 và sensitivity mở rộng là tùy chọn theo ngân sách trong đề cương, chưa thực hiện trong cohort chính. Kết quả baseline là tái huấn luyện theo đồ án, không phải tái lập toàn bộ benchmark/NAS trong paper gốc."
    )
    heading("Nguồn và tái lập")
    sections.append(
        '<p><a href="https://arxiv.org/abs/2511.09554">RF-DETR — paper nền</a> · <a href="https://github.com/roboflow/rf-detr">Mã nguồn RF-DETR</a> · <a href="https://github.com/VisDrone/VisDrone-Dataset">VisDrone Dataset</a></p>'
    )
    for p in (
        job / "freeze.json",
        job / "validation_review.json",
        job / "validation_report/results.json",
        job / "test_report/results.json",
        Path("third_party.lock.json"),
        Path("outputs/study_20261111/report_requirements.json"),
    ):
        link(p, str(p))
    write_json(
        job / "report_provenance.json",
        {
            "runs": provenance,
            "freeze_sha256": sha256(job / "freeze.json"),
            "validation_sha256": sha256(job / "validation_report/results.json"),
            "test_sha256": sha256(job / "test_report/results.json"),
            "status": "generated_needs_scientific_and_visual_review",
        },
    )
    style = "body{font-family:Arial,sans-serif;max-width:1150px;margin:48px auto;line-height:1.65;color:#172a3a;padding:0 24px}h1,h2{line-height:1.25}h2{margin-top:48px;color:#173b60}table{border-collapse:collapse;width:100%;font-size:14px;margin:24px 0}th,td{border-bottom:1px solid #ccc;text-align:left;padding:9px}th{background:#edf2f6}img{max-width:100%;margin:16px 0}a{color:#145fa0}@media print{body{margin:0;font-size:11pt}table,img{break-inside:avoid}}"
    (job / "report.html").write_text(
        '<!doctype html><html lang="vi"><meta charset="utf-8"><title>SGC-RFDETR — Báo cáo thực nghiệm</title><style>'
        + style
        + "</style><h1>SGC-RFDETR — Báo cáo thực nghiệm</h1><p>Bản sinh từ kết quả thật; cần duyệt diễn giải và hình trước khi nộp.</p>"
        + "".join(sections)
        + "</html>"
    )
    # Dependency-free Word export of the complete report text and tables; figures stay in HTML.
    from xml.sax.saxutils import escape

    body = "".join(
        '<w:p><w:r><w:t xml:space="preserve">' + escape(p) + "</w:t></w:r></w:p>" for p in text_paragraphs
    )
    with zipfile.ZipFile(job / "report.docx", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "[Content_Types].xml",
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>',
        )
        archive.writestr(
            "_rels/.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>',
        )
        archive.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
            + body
            + "</w:body></w:document>",
        )
    files = [
        p
        for base in ("src", "scripts", "configs", "patches", "docs", "tests")
        for p in Path(base).rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    ]
    files += [
        Path(p)
        for p in (
            "pyproject.toml",
            "requirements.lock.txt",
            "third_party.lock.json",
            "env/locks/requirements.native.resolved.txt",
        )
    ]
    with zipfile.ZipFile(job / "source_release.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for p in files:
            archive.write(p, str(p))
        archive.write(job / "freeze.json", "artifacts/freeze.json")
        archive.write(job / "report_provenance.json", "artifacts/report_provenance.json")
    write_json(
        job / "deliverables.json",
        {
            "status": "generated_needs_review",
            "report": "report.html",
            "word_text_tables": "report.docx",
            "figures": "research_curves.png",
            "demo": "demo",
            "source": "source_release.zip",
            "checkpoints": "freeze.json (original paths + SHA256; weights not duplicated)",
            "not_completed": ["Final narrative/figure review", "Defense slide deck"],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    build(Path(parser.parse_args().job))
