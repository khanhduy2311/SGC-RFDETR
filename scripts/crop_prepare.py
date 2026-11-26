import os
from pathlib import Path
import sys
from nas_storage import job_environment,runtime_lock
from crop_resources import execute,read

folder=Path(sys.argv[1])
os.environ.update(job_environment(Path.cwd(),folder/'teacher_controller'))
sys.path.insert(0,str(Path.cwd()/'src'))
with runtime_lock('crop_teacher:'+str(folder.resolve())):
    for stage in ('diagnostic','teacher'):
        if not (folder/(stage+'.json')).exists():
            if not execute(folder,'150',stage+'_job',['scripts/crop_teacher.py',str(folder),stage]):break
        if stage=='diagnostic' and not read(folder/'diagnostic.json')['passed']:break
