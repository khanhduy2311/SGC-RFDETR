"""Resume C only and complete the already-trained seed-42 comparison."""
import os
from pathlib import Path
import sys
import time
from nas_storage import job_environment,runtime_lock
from crop_resources import execute,read,write

folder=Path('.remote-runs/crop_guidance_20261122')
recovery=folder/'finish_seed42'
role=sys.argv[1]
os.environ.update(job_environment(Path.cwd(),recovery/role))
sys.path.insert(0,str(Path.cwd()/'src'))
from sgc_rfdetr.io import sha256
from crop_campaign import report

with runtime_lock('crop_finish42:'+role):
    run=folder/'runs/C_42'
    if role=='training':
        if not (run/'complete.json').exists():
            if not (run/'resume.pt').is_file():raise RuntimeError('No checkpoint')
            if not execute(recovery,'161','train_C_42',['scripts/crop_student.py',str(folder),'C','42'],True):
                raise RuntimeError('C resume failed; inspect attempt log')
        checkpoints={}
        for arm in 'ABC':
            r=folder/'runs'/f'{arm}_42'
            done=read(r/'complete.json')
            if done['epochs']!=4 or done['steps']!=3236 or sha256(r/'best.pt')!=done['sha256']:
                raise ValueError('Incomplete or changed weights: '+arm)
            checkpoints[arm]=done['sha256']
        write(folder/'freeze_42.json',dict(seed=42,checkpoints=checkpoints,selection='fixed final epoch'))
        write(folder/'training_state.json',dict(status='finished_seed42',completed=[42],pending=[123,2026]))
    else:
        while not (folder/'freeze_42.json').exists():
            if time.time()>read(recovery/'plan.json')['deadline']:sys.exit(1)
            time.sleep(15)
        for split in ('test','valid'):
            for arm in 'ABC':
                name=f'eval_{arm}_42_{split}'
                if (folder/name/'localization.json').exists():continue
                if not execute(recovery,'150',name,['scripts/crop_evaluate.py',str(folder),'42',arm,split]):
                    raise RuntimeError(name+' failed')
                report(folder)
        write(folder/'evaluation_state.json',dict(status='finished_seed42',completed=[42],pending=[123,2026]))
        report(folder)
        from crop_findings import build
        sys.path.insert(0,str(Path.cwd()/'.tools/report_packages'))
        build(folder)
