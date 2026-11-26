"""Dispatch paired full-image, crop augmentation and crop-guidance experiments."""
import concurrent.futures
import csv
import html
import os
from pathlib import Path
import statistics
import sys
import time
from nas_storage import job_environment,runtime_lock
from crop_resources import execute,read,write


def pipeline(folder,role):
    plan=read(folder/'plan.json')
    end=plan['deadline']
    def wait_for(path,stop=None):
        while time.time()<end:
            if path.exists():return True
            if stop and stop.exists() and read(stop).get('status') in ('failed','deadline','finished'):return False
            time.sleep(10)
        return False

    def train_arm(seed,arm):
        name=f'{arm}_{seed}'
        if (folder/'runs'/name/'complete.json').is_file():return True
        if arm=='C' and not wait_for(folder/'teacher.json',folder/'teacher_job/status.json'):return False
        return execute(folder,'161','train_'+name,['scripts/crop_student.py',str(folder),arm,str(seed)],True)

    def batch(fn,args):
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            return list(pool.map(lambda x:fn(*x),args))

    def evaluate(seed,arm,split):
        return execute(folder,'150',f'eval_{arm}_{seed}_{split}',
                       ['scripts/crop_evaluate.py',str(folder),str(seed),arm,split])

    state=folder/(role+'_state.json')
    if not wait_for(folder/'diagnostic.json',folder/'diagnostic_job/status.json'):
        write(state,{'status':'diagnostic_unavailable'});return
    if not read(folder/'diagnostic.json')['passed']:
        write(state,{'status':'train_diagnostic_negative'});return
    if role=='training':
        if not execute(folder,'161','active_pilot',['scripts/crop_student.py',str(folder),'C','42','--pilot'],True):
            write(state,{'status':'pilot_failed'});return
    completed=[]
    for seed in plan['seeds']:
        write(state,{'status':'running','seed':seed,'completed':completed})
        if role=='training':
            # B and A can use the fixed crop schedule before the full teacher cache is ready.
            done=batch(train_arm,[(seed,a) for a in ('B','A','C')])
            if not all(done):
                write(state,{'status':'incomplete','seed':seed,'completed':completed,'outcomes':done});return
            checks={a:read(folder/'runs'/f'{a}_{seed}'/'complete.json')['sha256'] for a in 'ABC'}
            freeze=folder/f'freeze_{seed}.json'
            payload={'seed':seed,'checkpoints':checks,'selection':'fixed final epoch; all arms frozen together'}
            if freeze.exists() and read(freeze)!=payload:raise ValueError('Changed checkpoint after freeze')
            if not freeze.exists():write(freeze,payload)
        else:
            freeze=folder/f'freeze_{seed}.json'
            while not freeze.is_file() and time.time()<end:
                t=folder/'training_state.json'
                if t.exists() and read(t).get('status') in ('incomplete','pilot_failed','failed','train_diagnostic_negative'):break
                time.sleep(10)
            if not freeze.is_file():
                write(state,{'status':'incomplete','seed':seed,'completed':completed});return
            done=batch(evaluate,[(seed,a,split) for split in ('valid','test') for a in 'ABC'])
            if not all(done):
                write(state,{'status':'incomplete','seed':seed,'completed':completed,'outcomes':done});return
        completed.append(seed)
    write(state,{'status':'finished','completed':completed})


def report(folder):
    from sgc_rfdetr.io import sha256
    old=Path('.remote-runs/refinement_20261119')
    plan=read(folder/'plan.json')
    found={}
    for path in sorted(folder.glob('eval_*/result/summary.json')):
        spec=read(path)['spec']; arm,seed=Path(spec['run']).name.split('_')
        measurement=read(path)
        loc=path.parents[1]/'localization.json'
        if not loc.exists():continue
        counts=read(loc)['small_gt_and_tp50_tp75']
        sums=list(map(sum,zip(*counts)))
        found[(int(seed),spec['split'],arm)]={**measurement['coco']['metrics'],'small_recall75':100*sums[2]/sums[0]}
    deltas=[]
    for seed,split,arm in list(found):
        if arm!='A':continue
        for a,b in [('C','A'),('C','B'),('B','A')]:
            if (seed,split,a) in found and (seed,split,b) in found:
                left,right=found[(seed,split,a)],found[(seed,split,b)]
                deltas.append({'seed':seed,'split':split,'contrast':a+'-'+b,
                    **{k:left[k]-right[k] for k in ('AP','AP_small','small_recall75')}})
        # Original B0 identity must match the continuation's starting weights.
        for a in 'ABC':
            key=(seed,split,a)
            if key not in found:continue
            path=old/'tasks'/('slice_search_0' if seed==42 and split=='valid' else f'slice_B0_{seed}_{split}_0')/'result/summary.json'
            ref=read(path); cfg=read(folder/'runs'/f'{a}_{seed}'/'protocol.json')
            if ref['spec']['checkpoint_sha256']!=cfg['initial_sha256'] or ref['spec']['precision']!='fp32':raise ValueError('Reference mismatch')
            if ref['annotation_sha256']!=read(folder/f'eval_{a}_{seed}_{split}'/'result/summary.json')['annotation_sha256']:raise ValueError('Annotation mismatch')
            deltas.append({'seed':seed,'split':split,'contrast':a+'-B0',**{k:found[key][k]-ref['coco']['metrics'][k] for k in ('AP','AP_small')}})
    groups={}
    for row in deltas:groups.setdefault((row['split'],row['contrast']),[]).append(row)
    means=[{'split':k[0],'contrast':k[1],'n':len(rows),'seeds':[r['seed'] for r in rows],
            'mean_AP_small':statistics.mean(r['AP_small'] for r in rows),'mean_AP':statistics.mean(r['AP'] for r in rows),
            'positive':sum(r['AP_small']>0 for r in rows)} for k,rows in sorted(groups.items())]
    diag=read(folder/'diagnostic.json') if (folder/'diagnostic.json').exists() else {}
    states={r:read(folder/(r+'_state.json')) if (folder/(r+'_state.json')).exists() else {'status':'pending'} for r in ('training','evaluation')}
    write(folder/'results.json',dict(updated=time.time(),states=states,diagnostic=diag,paired=deltas,aggregates=means))
    text=['<!doctype html><meta charset="utf-8"><title>Thử nghiệm hướng dẫn từ crop</title><style>body{max-width:960px;margin:3em auto;font:18px/1.6 Georgia}td,th{padding:.45em;border-bottom:1px solid #aaa}</style>',
          '<h1>Hướng dẫn định vị vật thể nhỏ từ crop</h1><p>VisDrone có 6.471 ảnh train, 548 ảnh validation và 1.610 ảnh test-dev. Câu hỏi là liệu các nhóm query có học được tín hiệu định vị chính xác từ một vùng ảnh chi tiết, trong khi inference vẫn chỉ chạy toàn ảnh ở 512 × 512.</p>',
          '<p>A học từ hai góc nhìn toàn ảnh. B học từ toàn ảnh và crop có nhãn. C bổ sung vào B một loss hướng dẫn từng dự đoán đã ghép Hungarian bằng hộp crop của B0 đóng băng. Cả ba bắt đầu từ B0 cùng seed và dùng cùng số bước. Test-dev đã được quan sát trong đợt trước.</p>',
          '<p>Trạng thái: '+html.escape(str(states))+'</p>']
    if diag:text.append(f"<p>Chẩn đoán train ({diag['images']} ảnh): {diag['usable']}/{diag['small_inside']} vật thể nhỏ nằm trọn trong crop có hộp hướng dẫn hợp lệ. IoU trung bình crop {diag['crop_iou_mean']:.4f}, toàn ảnh {diag['full_iou_mean']:.4f}. Các dự đoán thiếu được tính IoU bằng 0.</p>")
    text.append('<table><tr><th>Split</th><th>So sánh</th><th>Số seed</th><th>Δ AP_small</th><th>Δ AP</th><th>Seed tăng</th></tr>')
    for r in means:text.append(f"<tr><td>{r['split']}</td><td>{r['contrast']}</td><td>{r['n']}</td><td>{r['mean_AP_small']:+.4f}</td><td>{r['mean_AP']:+.4f}</td><td>{r['positive']}/{r['n']}</td></tr>")
    text.append('</table><p>C−B đo đóng góp riêng của hướng dẫn. C−A đo toàn bộ phương pháp trong cùng ngân sách fine-tune. C−B0 so với checkpoint gốc. Mức tăng chỉ được diễn giải cùng số seed và AP tổng. Kết quả từng seed, chênh lệch recall vật thể nhỏ ở IoU 0,75 và thời điểm cập nhật có trong <a href="results.json">bảng số liệu</a>.</p>')
    tmp=folder/'report.part';tmp.write_text(''.join(text));tmp.replace(folder/'report.html')


if __name__=='__main__':
    folder=Path(sys.argv[1]);role=sys.argv[2]
    os.environ.update(job_environment(Path.cwd(),folder/('controller_'+role)))
    sys.path.insert(0,str(Path.cwd()/'src'))
    with runtime_lock('crop:'+role+':'+str(folder.resolve())):
        if role=='report':
            while True:
                report(folder)
                terminal={'finished','pilot_failed','incomplete','failed','train_diagnostic_negative','diagnostic_unavailable'}
                if all((folder/(r+'_state.json')).is_file() and read(folder/(r+'_state.json'))['status'] in terminal for r in ('training','evaluation')) or time.time()>=read(folder/'plan.json')['deadline']+60:break
                time.sleep(45)
        else:
            try:pipeline(folder,role)
            except Exception as e:
                write(folder/(role+'_state.json'),dict(status='failed',error=repr(e)));raise
