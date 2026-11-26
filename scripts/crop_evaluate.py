"""Frozen single-pass evaluation using the exact same inference path on all arms."""
import os
import sys
from pathlib import Path
import numpy as np
import torch
from pycocotools.coco import COCO
from paired_small_recall import image_counts
from refinement_task import inference_task
from sgc_rfdetr.io import read_json,write_json,sha256

folder=Path(sys.argv[1]);seed=int(sys.argv[2]);arm=sys.argv[3];split=sys.argv[4]
freeze_path=folder/f'freeze_{seed}.json'
freeze=read_json(freeze_path);run=folder/'runs'/f'{arm}_{seed}'
dest=folder/f'eval_{arm}_{seed}_{split}'
torch.cuda.set_per_process_memory_fraction(int(os.environ['CROP_ALLOCATOR'])/torch.cuda.get_device_properties(0).total_memory)
spec=dict(kind='infer',run=str(run),split=split,tile=0,precision='fp32',full_nms=False,
          checkpoint_sha256=freeze['checkpoints'][arm],selection_freeze=sha256(freeze_path),pilot=False)
inference_task(Path.cwd(),spec,dest)
coco=COCO(str(Path('data/visdrone_coco')/split/'_annotations.coco.json'))
ids=sorted(coco.getImgIds())
counts=image_counts(coco,dest/'result/predictions.json',ids)
write_json(dest/'localization.json',{'image_ids':ids,'small_gt_and_tp50_tp75':counts.tolist()})
