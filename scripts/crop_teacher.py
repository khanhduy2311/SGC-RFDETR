"""Train-only fixed B0 teacher. Build paired crop and whole-image box diagnostics."""
import collections
import dataclasses
import os
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from sgc_rfdetr.io import read_json,write_json,sha256

DATA=Path('data/visdrone_coco')
ANNOT=DATA/'train/_annotations.coco.json'


def training_data():
    data=read_json(ANNOT)
    grouped=collections.defaultdict(list)
    for obj in data['annotations']:
        if not obj.get('iscrowd'):grouped[obj['image_id']].append(obj)
    return sorted(data['images'],key=lambda x:x['id']),grouped


def window(item,objects):
    rng=random.Random(431+item['id'])
    pool=[obj for obj in objects if obj['area']<1024] or objects
    x,y,w,h=rng.choice(pool)['bbox'] if pool else (0,0,item['width'],item['height'])
    width,height=min(item['width'],512),min(item['height'],512)
    left=max(0,min(round(x+w/2-width/2),item['width']-width))
    top=max(0,min(round(y+h/2-height/2),item['height']-height))
    return [left,top,left+width,top+height]


def match(gt,records):
    # Class-specific one-to-one association. One detection can supervise at most one object.
    result={}
    for cls in sorted({x['category_id'] for x in gt}):
        objects=[x for x in gt if x['category_id']==cls]
        det=[x for x in records if x['category_id']==cls]
        if not det:continue
        a=np.array([x['bbox'] for x in objects],float)[:,None,:]
        b=np.array([x['bbox'] for x in det],float)[None,:,:]
        size=np.maximum(0,np.minimum(a[:,:,:2]+a[:,:,2:],b[:,:,:2]+b[:,:,2:])-np.maximum(a[:,:,:2],b[:,:,:2]))
        area=np.prod(size,axis=-1)
        iou=area/np.maximum(1e-12,np.prod(a[:,:,2:],axis=-1)+np.prod(b[:,:,2:],axis=-1)-area)
        rows,cols=linear_sum_assignment(-iou)
        for r,c in zip(rows,cols):
            if iou[r,c]>0:
                result[objects[r]['id']]={'iou':float(iou[r,c]),'bbox':det[c]['bbox'],'score':det[c]['score']}
    return result


def main(folder,stage):
    import torch
    from sgc_rfdetr.training import ResearchModule,experiment_from_dict
    from sgc_rfdetr.inference import predict_image
    plan=read_json(folder/'plan.json')
    run=Path(plan['baselines']['42'])
    cfg=dataclasses.replace(experiment_from_dict(read_json(run/'config.json')),dataset_dir=str(DATA.resolve()),
                            output_dir=str(folder.resolve()),amp_dtype='fp32')
    torch.cuda.set_per_process_memory_fraction(int(os.environ['CROP_ALLOCATOR'])/torch.cuda.get_device_properties(0).total_memory)
    module=ResearchModule(cfg,pretrained=False)
    checkpoint=torch.load(run/'best.pt',map_location='cpu',weights_only=True)
    assert checkpoint['experiment']==read_json(run/'config.json')
    module.model.load_state_dict(checkpoint['model']);del checkpoint
    module.to('cuda').eval()
    images,grouped=training_data()
    selected=random.Random(431).sample(images,plan['diagnostic_images'])
    diagnostic_ids={x['id'] for x in selected}
    counts=collections.Counter()
    for i,item in enumerate(selected if stage=='diagnostic' else images):
        objs=grouped[item['id']]
        path=folder/'targets'/f"{item['id']}.json"
        if path.exists():row=read_json(path)
        else:
            box=window(item,objs)
            with Image.open(DATA/'train'/item['file_name']) as f:image=f.convert('RGB')
            det=predict_image(module,cfg,image.crop(box))
            for pred in det:
                pred['bbox'][0]+=box[0];pred['bbox'][1]+=box[1]
            def inside(o):
                x,y,w,h=o['bbox']
                return x>=box[0] and y>=box[1] and x+w<=box[2] and y+h<=box[3]
            # Match all fully contained objects before keeping small positives.
            within=[o for o in objs if inside(o)]
            crop=match(within,det)
            small=[o for o in within if o['area']<1024]
            full=match(objs,predict_image(module,cfg,image)) if item['id'] in diagnostic_ids else {}
            stats=collections.Counter(small_all=sum(o['area']<1024 for o in objs),small_inside=len(small))
            targets={}
            for obj in small:
                key=obj['id'];prediction=crop.get(key,{})
                ci=prediction.get('iou',0);fi=full.get(key,{}).get('iou',0)
                stats.update({'crop_iou_sum':ci,'full_iou_sum':fi,'better':int(ci>fi),'worse':int(ci<fi)})
                if ci>=.5 and prediction['score']>=.05:targets[str(key)]=prediction
            stats['usable']=len(targets)
            row={'id':item['id'],'window':box,'targets':targets,'stats':dict(stats)}
            write_json(path,row)
        counts.update(row['stats'])
        if i%25==0:write_json(folder/(stage+'_progress.json'),dict(images=i+1,total=len(selected) if stage=='diagnostic' else len(images)))
    total=max(1,counts['small_inside'])
    result={'images':len(selected) if stage=='diagnostic' else len(images),'usable':counts['usable'],
            'small_inside':counts['small_inside'],'small_all':counts['small_all'],'teacher_sha256':sha256(run/'best.pt'),
            'train_sha256':sha256(ANNOT)}
    if stage=='diagnostic':
        result.update(usable_fraction=counts['usable']/total,crop_iou_mean=counts['crop_iou_sum']/total,
                      full_iou_mean=counts['full_iou_sum']/total,better=counts['better'],worse=counts['worse'])
        result['passed']=result['usable_fraction']>=.1 and result['crop_iou_mean']>result['full_iou_mean']
    write_json(folder/(stage+'.json'),result)


if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
