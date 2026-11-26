"""Generate the Vietnamese decision report as paired measurements arrive."""
import os
from pathlib import Path
import sys
import time

from nas_storage import job_environment,runtime_lock


def build(folder):
    import numpy as np
    from docx import Document
    from sgc_rfdetr.io import read_json,write_json
    measurements=read_json(folder/'results.json')
    plan=read_json(folder/'plan.json')
    diagnosis=measurements['diagnostic']
    report=Document()
    report.add_heading('RF-DETR Small trên VisDrone: hướng dẫn định vị từ ảnh crop',0)
    report.add_paragraph(time.strftime('Cập nhật %d/%m/%Y %H:%M UTC',time.gmtime()))
    report.add_heading('Bài toán và động lực',1)
    report.add_paragraph('Mục tiêu là tăng độ chính xác với vật thể nhỏ mà vẫn xử lý toàn ảnh trong một lượt forward ở 512 × 512. Thí nghiệm trước cho thấy chia vùng khi suy luận giúp B0 tăng 5,2382 điểm AP_small trung bình qua ba seed trên test-dev, đồng thời làm tăng thời gian xử lý. Đợt này kiểm tra khả năng truyền tín hiệu định vị giàu chi tiết vào giai đoạn huấn luyện.')
    report.add_heading('Phương pháp và đối chứng',1)
    report.add_paragraph('A nhận hai góc nhìn toàn ảnh. B nhận một toàn ảnh và một crop 512 pixel có nhãn. C nhận đúng dữ liệu như B, đồng thời học từ hộp của một RF-DETR B0 đóng băng (seed 42) chạy trên crop. Trong train, crop được đặt quanh một vật thể chọn bằng nhãn. Hộp crop được đưa về tọa độ toàn ảnh và ghép một-một theo lớp. Hộp hướng dẫn cần IoU với nhãn ≥ 0,5 và score ≥ 0,05. Với từng dự đoán của nhóm query đã ghép Hungarian, loss SmoothL1 theo kích thước vật thể hoạt động khi IoU của hộp hướng dẫn tốt hơn dự đoán trên toàn ảnh hơn 0,02. Hệ số loss là 0,10.')
    report.add_paragraph('Ở mỗi seed (42, 123, 2026), ba nhánh fine-tune bốn epoch từ cùng checkpoint B0 đã chọn trong nghiên cứu trước. Augmentation, lịch mẫu, số bước, LR và precision được ghép cặp. Dùng checkpoint cuối epoch bốn. C−B đo lợi ích riêng của loss hướng dẫn. C−A đo lợi ích tổng hợp. C−B0 kiểm tra lợi ích so với mô hình gốc trước fine-tune.')
    report.add_heading('Dữ liệu và chẩn đoán trước huấn luyện',1)
    report.add_paragraph('VisDrone gồm 6.471 ảnh train, 548 ảnh validation và 1.610 ảnh test-dev. Toàn bộ crop, ghép nhãn và tính hộp hướng dẫn chỉ dùng tập train. Cả ba nhánh dùng toàn ảnh ở inference. Hộp hướng dẫn được tạo bởi mô hình từng học tập train, vì thế chẩn đoán train chỉ đánh giá tính khả thi.')
    if diagnosis:
        report.add_paragraph(f"Trong {diagnosis['images']} ảnh train cố định có {diagnosis['small_all']} vật thể nhỏ, {diagnosis['small_inside']} vật thể nằm trọn trong cửa sổ crop. {diagnosis['usable']} hộp hướng dẫn đạt điều kiện. Với các vật thể nằm trọn trong cửa sổ, IoU trung bình là {diagnosis['full_iou_mean']:.4f} cho toàn ảnh và {diagnosis['crop_iou_mean']:.4f} cho crop. Các trường hợp thiếu dự đoán nhận IoU bằng 0.")
    report.add_heading('Metric và kết quả',1)
    report.add_paragraph('Đánh giá COCO-positive-only ở maxDets100 và lưu thêm bộ chỉ số VisDrone có xử lý vùng ignore. AP_small theo diện tích ảnh gốc, đơn vị điểm AP. Các lượt đánh giá dùng FP32 cùng đường suy luận. Kiểm tra thêm micro recall của vật thể nhỏ ở IoU 0,75. Test-dev đã được quan sát trong giai đoạn trước, nên kết quả có giá trị thăm dò trên VisDrone.')
    def table(headers,rows):
        t=report.add_table(rows=1,cols=len(headers));t.style='Table Grid'
        for cell,value in zip(t.rows[0].cells,headers):cell.text=value
        for row in rows:
            for cell,value in zip(t.add_row().cells,row):cell.text=str(value)
    table(['Split','So sánh','Số seed','Δ AP_small','Δ AP','Seed tăng'],
          [[r['split'],r['contrast'],r['n'],f"{r['mean_AP_small']:+.4f}",f"{r['mean_AP']:+.4f}",r['positive']] for r in measurements['aggregates']])
    table(['Seed','Split','So sánh','Δ AP_small','Δ AP','Δ recall75 nhỏ'],
          [[r['seed'],r['split'],r['contrast'],f"{r['AP_small']:+.4f}",f"{r['AP']:+.4f}",
            f"{r['small_recall75']:+.4f}" if 'small_recall75' in r else '—'] for r in measurements['paired']])
    intervals=[]
    for seed in plan['seeds']:
        for split in ('valid','test'):
            records=[]
            for arm in 'BC':
                path=folder/f'eval_{arm}_{seed}_{split}'/'localization.json'
                if path.exists():records.append(read_json(path))
            if len(records)!=2:continue
            if records[0]['image_ids']!=records[1]['image_ids']:raise ValueError('Changed image order')
            b,c=[np.asarray(row['small_gt_and_tp50_tp75']) for row in records]
            if not np.array_equal(b[:,0],c[:,0]):raise ValueError('Changed GT counts')
            draws=np.random.default_rng(431).integers(len(b),size=(2000,len(b)))
            bootstrap=100*((c[:,2]-b[:,2])[draws].sum(1))/b[:,0][draws].sum(1)
            lo,hi=np.percentile(bootstrap,[2.5,97.5])
            intervals.append([seed,split,f'{lo:+.4f}',f'{hi:+.4f}'])
    if intervals:
        report.add_paragraph('Khoảng percentile 95% cho Δ micro recall75 nhỏ C−B, bootstrap ghép cặp theo ảnh trong từng seed (2.000 mẫu lại). Khoảng này mô tả biến thiên theo ảnh. Mức lặp lại theo seed được báo riêng.')
        table(['Seed','Split','Cận dưới','Cận trên'],intervals)
    report.add_heading('Diễn giải',1)
    decision=[]
    for contrast in ('C-B','C-A','C-B0'):
        r=next((r for r in measurements['aggregates'] if r['contrast']==contrast and r['split']=='test'),None)
        if r:
            decision.append(f"{contrast} trên test-dev: ΔAP_small {r['mean_AP_small']:+.4f} điểm, ΔAP {r['mean_AP']:+.4f} điểm, {r['positive']}/{r['n']} seed tăng.")
    for line in decision:report.add_paragraph(line)
    primary=next((r for r in measurements['aggregates'] if r['contrast']=='C-B' and r['split']=='test'),{})
    if primary.get('n')!=3:
        verdict='Bằng chứng ghép cặp trên ba seed cho đóng góp riêng của hướng dẫn chưa đầy đủ.'
    elif primary['mean_AP_small']<=0:
        verdict='Hướng dẫn từ crop chưa cho mức tăng AP_small trung bình so với B trên test-dev.'
    elif primary['positive']==3:
        verdict='Hướng dẫn từ crop cho mức tăng AP_small so với B trên cả ba seed trong điều kiện đã đo.'
    else:
        verdict='Hướng dẫn từ crop cho mức tăng AP_small trung bình so với B nhưng chiều thay đổi khác nhau giữa các seed.'
    report.add_paragraph(verdict)
    report.add_paragraph('Paper nền: Robinson et al., RF-DETR: Neural Architecture Search for Real-Time Detection Transformers, arXiv:2511.09554. Bối cảnh chia vùng: Akyon et al., Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection, arXiv:2202.06934.')
    tmp=folder/'.research_report.part';report.save(tmp);tmp.replace(folder/'research_report.docx')
    write_json(folder/'decision.json',dict(verdict=verdict,details=decision,recall_intervals=intervals,states=measurements['states']))


if __name__=='__main__':
    folder=Path(sys.argv[1])
    os.environ.update(job_environment(Path.cwd(),folder/'document_runtime'))
    sys.path.insert(0,str(Path.cwd()/'src'));sys.path.insert(0,str(Path.cwd()/'.tools/report_packages'))
    from sgc_rfdetr.io import read_json
    last=None
    with runtime_lock('crop_findings:'+str(folder.resolve())):
        while True:
            source=folder/'results.json'
            if source.exists() and source.stat().st_mtime_ns!=last:
                last=source.stat().st_mtime_ns;build(folder)
                states=read_json(source)['states']
                if all(r['status'] in {'finished','incomplete','failed','pilot_failed','diagnostic_unavailable','train_diagnostic_negative'} for r in states.values()):break
            if time.time()>read_json(folder/'plan.json')['deadline']+180:break
            time.sleep(45)
