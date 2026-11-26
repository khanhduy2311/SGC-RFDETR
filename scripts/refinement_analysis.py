"""CPU follow-up: separate maxDets300 sensitivity and fixed-image qualitative comparisons."""
import argparse
import collections
import json
import os
from pathlib import Path
import sys
import time

from nas_storage import job_environment, runtime_lock


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--campaign',required=True);args=parser.parse_args()
    root=Path.cwd().resolve();campaign=root/args.campaign
    os.environ.update(job_environment(root,campaign/'analysis_runtime'))
    sys.path.insert(0,str(root/'src'));sys.path.insert(0,str(root/'third_party/rf-detr/src'))
    from sgc_rfdetr.io import read_json,write_json,sha256
    from sgc_rfdetr.evaluation import coco_metrics
    from PIL import Image,ImageDraw
    plan=read_json(campaign/'plan.json');destination=campaign/'analysis'
    destination.mkdir(parents=True,exist_ok=True)
    with runtime_lock('refinement_analysis:'+str(campaign)):
        while True:
            for path in sorted(campaign.glob('tasks/*/result/summary.json')):
                summary=read_json(path);spec=summary['spec']
                if spec.get('pilot'):continue
                output=destination/(path.parent.parent.name+'_maxdets300.json')
                if not output.exists():
                    predictions=read_json(path.parent/'predictions.json')
                    metrics=coco_metrics(root/'data/visdrone_coco'/spec['split']/'_annotations.coco.json',predictions,max_dets=300)
                    write_json(output,{'scope':'secondary maxDets300 sensitivity; never pooled with primary maxDets100',
                        'source_summary_sha256':sha256(path),'spec':spec,'coco':metrics})
                if spec['split']=='valid' and spec['tile'] and not spec['full_nms']:
                    demo=destination/(path.parent.parent.name+'_demo')
                    if (demo/'selection.json').exists():continue
                    # Fixed, predeclared first three image IDs: no selection by test outcome.
                    images=sorted(read_json(root/'data/visdrone_coco/valid/_annotations.coco.json')['images'],key=lambda x:x['id'])[:3]
                    base=None
                    for candidate in campaign.glob('tasks/*/result/summary.json'):
                        other=read_json(candidate)['spec']
                        if not other.get('pilot') and other['run']==spec['run'] and other['split']=='valid' and other['tile']==0 and not other['full_nms'] and other['precision']==spec['precision']:
                            base=candidate.parent;break
                    if base is None:continue
                    demo.mkdir(parents=True,exist_ok=True)
                    for item in images:
                        image=Image.open(root/'data/visdrone_coco/valid'/item['file_name']).convert('RGB')
                        canvas=Image.new('RGB',(image.width*2,image.height+40),'white');draw=ImageDraw.Draw(canvas)
                        for index,folder in enumerate((base,path.parent)):
                            offset=index*image.width;canvas.paste(image,(offset,40))
                            draw.text((offset+10,10),'Full image' if index==0 else f"Full + tiles {spec['tile']}",fill='black')
                            for record in read_json(folder/'per_image'/f"{item['id']}.json")['predictions']:
                                if record['score']<.3:continue
                                x,y,w,h=record['bbox'];draw.rectangle((offset+x,y+40,offset+x+w,y+h+40),outline='lime',width=2)
                        canvas.thumbnail((2200,1400));canvas.save(demo/f"{item['id']}.jpg",quality=90)
                    write_json(demo/'selection.json',{'policy':'first3 validation image IDs; fixed before inspection; not representative mean',
                        'ids':[r['id'] for r in images],'display_confidence':.3,'source_summary_sha256':sha256(path)})
            states=[read_json(campaign/(r+'_status.json'))['status'] if (campaign/(r+'_status.json')).exists() else 'pending' for r in ('training','slicing')]
            terminal={'finished','pilot_failed','pilot_no_active_pairs','controller_failed'}
            write_json(campaign/'analysis_status.json',{'status':'running','maxdets300_results':len(list(destination.glob('*_maxdets300.json'))),'updated':time.time()})
            pending=any(not (destination/(path.parent.parent.name+'_maxdets300.json')).exists()
                for path in campaign.glob('tasks/*/result/summary.json') if not read_json(path)['spec'].get('pilot'))
            if (all(s in terminal for s in states) and not pending) or time.time()>=plan['report_deadline']:
                write_json(campaign/'analysis_status.json',{'status':'finished','maxdets300_results':len(list(destination.glob('*_maxdets300.json'))),'updated':time.time()});break
            time.sleep(60)


if __name__=='__main__':main()
