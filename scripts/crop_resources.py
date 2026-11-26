"""Native NAS-only admission and bounded lifetime for the crop experiments."""
import contextlib
import os
import signal
import subprocess
import time
from pathlib import Path

from nas_storage import job_environment, runtime_lock
from refinement_campaign import gpu_rows, read, write


def execute(folder, server, name, arguments, training=False):
    job=folder/name
    job.mkdir(parents=True,exist_ok=True)
    deadline=read(folder/'plan.json')['deadline']
    attempts=0
    while time.time()<deadline:
        write(job/'status.json',dict(status='waiting',server=server,attempts=attempts))
        for gpu in gpu_rows(server):
            need=(5 if training else 3)*1024**3
            with contextlib.ExitStack() as locks:
                if gpu['free']<need+2*1024**3:continue
                try: locks.enter_context(runtime_lock('gpu:'+gpu['uuid']))
                except BlockingIOError:continue
                free=gpu['free']
                for _ in range(2):
                    time.sleep(2)
                    free=min(free,next(row['free'] for row in gpu_rows(server) if row['uuid']==gpu['uuid']))
                if free<need+2*1024**3:continue
                budget=min(24_000_000_000 if server=='161' else 16_000_000_000,free-2*1024**3)
                env={**os.environ,**job_environment(Path.cwd(),job,gpu['uuid']),
                     'CROP_ALLOCATOR':str(budget-1024**3),'SERVER_PATH_PREFIX':os.environ.get("SERVER_PATH_PREFIX", "")}
                attempts+=1
                with (job/f'attempt_{time.time_ns()}.log').open('w') as log:
                    child=subprocess.Popen(['env/bin/python',*arguments],env=env,stdout=log,
                        stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
                    state=dict(status='running',pid=child.pid,gpu=gpu,server=server,attempts=attempts,
                               budget=budget,started=time.time(),args=arguments)
                    try:
                        while child.poll() is None:
                            rows=subprocess.check_output(['nvidia-smi','-i',gpu['uuid'],'--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
                            for line in rows.splitlines():
                                pid,mb=map(str.strip,line.split(','))
                                if pid==str(child.pid) and mb.isdigit():state['process_bytes']=int(mb)*1024**2
                            state['updated']=time.time()
                            write(job/'status.json',state)
                            if time.time()>=deadline or state.get('process_bytes',0)>budget:break
                            try:child.wait(timeout=5)
                            except subprocess.TimeoutExpired:pass
                    finally:
                        if child.poll() is None:
                            os.killpg(child.pid,signal.SIGTERM)
                            try:child.wait(timeout=15)
                            except subprocess.TimeoutExpired:
                                os.killpg(child.pid,signal.SIGKILL);child.wait()
                    state.update(status='completed' if child.returncode==0 else 'failed',exit_code=child.returncode)
                    write(job/'status.json',state)
                    if child.returncode==0:return True
                    if attempts>=2:return False
                break
        time.sleep(10)
    write(job/'status.json',dict(status='deadline',attempts=attempts))
    return False
