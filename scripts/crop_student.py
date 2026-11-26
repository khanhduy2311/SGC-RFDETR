"""Matched A/B/C continuation from one RF-DETR Small B0 per seed."""
import dataclasses
import os
import random
import sys
from pathlib import Path

from nas_storage import configure_ipc
configure_ipc()

import torch
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader
from torchvision.transforms import v2
from PIL import Image,ImageOps

from crop_teacher import training_data,window,DATA
from sgc_rfdetr.geometry import aligned_iou,cxcywh_to_xyxy
from sgc_rfdetr.io import read_json,write_json,sha256
from sgc_rfdetr.training import ResearchModule,experiment_from_dict,atomic_torch_save,seed_run
from sgc_rfdetr.config import RFDETR_COMMIT


def mapped_box(box, view, flip):
    left,top,right,bottom=view
    x,y,w,h=box
    x1=max(x,left);y1=max(y,top);x2=min(x+w,right);y2=min(y+h,bottom)
    if x2<=x1 or y2<=y1:return None
    cx=((x1+x2)/2-left)/(right-left)
    return [1-cx if flip else cx,((y1+y2)/2-top)/(bottom-top),
            (x2-x1)/(right-left),(y2-y1)/(bottom-top)]


class PairedViews(Dataset):
    def __init__(self,folder,arm,seed):
        self.images,self.objects=training_data()
        self.folder,self.arm,self.seed,self.epoch=folder,arm,seed,0
        self.transform=v2.Compose([v2.Resize((512,512)),v2.ToImage(),v2.ToDtype(torch.float32,scale=True),
                                   v2.Normalize(mean=(.485,.456,.406),std=(.229,.224,.225))])

    def __len__(self):return len(self.images)

    def __getitem__(self,index):
        item=self.images[index];objects=self.objects[item['id']]
        with Image.open(DATA/'train'/item['file_name']) as source:image=source.convert('RGB')
        full=[0,0,image.width,image.height];crop=window(item,objects)
        teachers={}
        if self.arm=='C':
            row=read_json(self.folder/'targets'/f"{item['id']}.json")
            if row['window']!=crop:raise ValueError("Teacher/student crop mismatch")
            teachers=row['targets']
        flip=random.Random((self.seed*100+self.epoch)*100000+index).random()<.5
        views=[]
        for j,region in enumerate((full,full if self.arm=='A' else crop)):
            mirror=flip if j==0 else not flip
            picture=image.crop(region)
            if mirror:picture=ImageOps.mirror(picture)
            boxes,labels,hints=[],[],[]
            for obj in objects:
                box=mapped_box(obj['bbox'],region,mirror)
                if box is None:continue
                hint=teachers.get(str(obj['id'])) if j==0 else None
                mapped=mapped_box(hint['bbox'],region,mirror) if hint else None
                boxes.append(box);labels.append(obj['category_id']-1)
                hints.append(mapped or [0.,0.,0.,0.])
            target={'boxes':torch.tensor(boxes,dtype=torch.float32).reshape(-1,4),
                    'labels':torch.tensor(labels,dtype=torch.long),
                    'crop_hint':torch.tensor(hints,dtype=torch.float32).reshape(-1,4),
                    'image_id':torch.tensor(item['id']),'size':torch.tensor([512,512])}
            views.append((self.transform(picture),target))
        return views


def collate(items):
    pairs=[view for item in items for view in item]
    return torch.stack([x for x,_ in pairs]),[y for _,y in pairs]


class CropGuidance(torch.nn.Module):
    """Use actual final-layer Hungarian pairs across query groups. Teacher is detached."""
    def __init__(self,coefficient):
        super().__init__()
        self.coefficient=coefficient
        self.active=0

    def forward(self,outputs,targets,indices,num_boxes):
        pred=outputs['pred_boxes'].float()
        total=pred.sum()*0
        count=pred.new_zeros(())
        for i,(source,dest) in enumerate(indices):
            student=pred[i,source];hint=targets[i]['crop_hint'][dest]
            gt=targets[i]['boxes'][dest]
            teacher_iou=aligned_iou(cxcywh_to_xyxy(hint),cxcywh_to_xyxy(gt))
            student_iou=aligned_iou(cxcywh_to_xyxy(student.detach()),cxcywh_to_xyxy(gt))
            use=(hint[:,2]>0)&(teacher_iou>student_iou+.02)
            norm=gt[:,[2,3,2,3]].clamp_min(1/512)
            residual=(student-hint)/norm
            distance=F.smooth_l1_loss(residual,torch.zeros_like(residual),beta=.1,reduction='none').sum(-1)
            total=total+(distance*use).sum()
            count=count+use.sum()
        self.active+=int(count.detach())
        return {'loss_crop_guidance':self.coefficient*total/count.clamp_min(1)}


def train(folder,arm,seed,pilot=False):
    torch.cuda.set_per_process_memory_fraction(int(os.environ['CROP_ALLOCATOR'])/torch.cuda.get_device_properties(0).total_memory)
    plan=read_json(folder/'plan.json');baseline=Path(plan['baselines'][str(seed)])
    run=folder/('pilot' if pilot else 'runs')/f'{arm}_{seed}';run.mkdir(parents=True,exist_ok=True)
    saved=read_json(baseline/'config.json')
    cfg=dataclasses.replace(experiment_from_dict(saved),name='Crop'+arm,output_dir=str(run.resolve()),
        dataset_dir=str(DATA.resolve()),epochs=plan['epochs'],lr=plan['lr'],lr_encoder=plan['encoder_lr'],use_ema=False,
        grad_accum_steps=4,batch_size=4,baseline_map=None)
    seed_run(cfg)
    checkpoint=torch.load(baseline/'best.pt',map_location='cpu',weights_only=True)
    if checkpoint['experiment']!=saved:raise ValueError('Initial checkpoint/config mismatch')
    identity={'arm':arm,'seed':seed,'config':cfg.as_dict(),'initial_sha256':sha256(baseline/'best.pt'),
              'teacher_sha256':read_json(folder/'diagnostic.json')['teacher_sha256'],
              'fixed_final_epoch':True,'training_views_per_step':4,'pilot':pilot,
              'source_sha256':sha256(Path(__file__))}
    write_json(run/'config.json',cfg.as_dict());write_json(run/'protocol.json',identity)
    model=ResearchModule(cfg,pretrained=False)
    model.model.load_state_dict(checkpoint['model']);del checkpoint
    model.to('cuda').train()
    guidance=None
    if arm=='C':
        guidance=CropGuidance(plan['loss_weight'])
        model.criterion.research_extension=guidance
        model.criterion.weight_dict['loss_crop_guidance']=1.
    backbone,head=[],[]
    for name,param in model.model.named_parameters():
        if param.requires_grad:(backbone if 'backbone' in name else head).append(param)
    if not backbone or not head:raise ValueError('Invalid parameter groups')
    opt=torch.optim.AdamW([{'params':backbone,'lr':cfg.lr_encoder},{'params':head,'lr':cfg.lr}],weight_decay=cfg.weight_decay)
    resume=run/'resume.pt';start=0;steps=0;active=0
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=True)
        if state['identity']!=identity:raise ValueError('Resume identity mismatch')
        model.model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
        start,steps,active=state['epoch'],state['steps'],state['active'];del state
    dataset=PairedViews(folder,arm,seed)
    if pilot:
        diagnostic_images=random.Random(431).sample(dataset.images,plan['diagnostic_images'])
        dataset.images=diagnostic_images
    for epoch in range(start,cfg.epochs):
        torch.manual_seed(seed+epoch);dataset.epoch=epoch
        loader=DataLoader(dataset,batch_size=2,shuffle=True,num_workers=4,collate_fn=collate,
                          generator=torch.Generator().manual_seed(seed+epoch))
        max_batches=min(16,len(loader)) if pilot else len(loader)
        opt.zero_grad(set_to_none=True)
        for batch,(images,targets) in enumerate(loader):
            images=images.to('cuda');targets=[{k:v.to('cuda') for k,v in t.items()} for t in targets]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                outputs=model.model(images,targets)
                losses=model.criterion(outputs,targets)
                weighted=sum(value*model.criterion.weight_dict[key] for key,value in losses.items()
                             if key in model.criterion.weight_dict)
            if not torch.isfinite(weighted):raise FloatingPointError('Nonfinite supervised or guidance loss')
            divisor=min(4,max_batches-4*(batch//4))
            (weighted/divisor).backward()
            if (batch+1)%4==0 or batch+1==max_batches:
                torch.nn.utils.clip_grad_norm_(model.model.parameters(),cfg.clip_max_norm,error_if_nonfinite=True)
                opt.step();opt.zero_grad(set_to_none=True);steps+=1
            if batch%50==0 or batch+1==max_batches:
                write_json(run/'progress.json',dict(epoch=epoch+1,batch=batch+1,batches=max_batches,steps=steps,
                    loss=float(weighted.detach()),active=active+(guidance.active if guidance else 0)))
            if batch+1==max_batches:break
        if guidance:active+=guidance.active;guidance.active=0
        if pilot:
            if arm=='C' and not active:raise RuntimeError('Pilot did not exercise the guidance loss')
            write_json(run/'pilot.json',dict(steps=steps,active=active));return
        atomic_torch_save(dict(identity=identity,model=model.model.state_dict(),optimizer=opt.state_dict(),
                               epoch=epoch+1,steps=steps,active=active),resume)
    if arm=='C' and not active:raise RuntimeError('No positive guidance pairs')
    atomic_torch_save(dict(model=model.model.state_dict(),experiment=cfg.as_dict(),rfdetr_commit=RFDETR_COMMIT),run/'best.pt')
    write_json(run/'complete.json',dict(epochs=cfg.epochs,steps=steps,active=active,sha256=sha256(run/'best.pt')))


if __name__=='__main__':train(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),'--pilot' in sys.argv)
