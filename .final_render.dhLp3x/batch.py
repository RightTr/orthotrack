from pathlib import Path
import subprocess,sys,yaml,datetime,concurrent.futures
root=Path('/mnt/Data/RIght/MovingDrone_Final')
logs=Path(__file__).parent
def render(p):
    c=yaml.safe_load(p.read_text())
    scene=p.parent
    tag=c['map']['scene_name']
    def msg(status):print(datetime.datetime.now().isoformat(timespec='seconds'),tag,status,flush=True)
    if not Path(c['trajectory']['manual_route_file']).is_file():return msg('no route')
    with (logs/(tag+'.log')).open('a') as log:
        for action in ('generate','validate'):
            if action=='generate' and any((scene/f).exists() for f in ['video.mp4','video.partial.mp4','depth']):continue
            msg(action)
            ret=subprocess.run([sys.executable,'-u','dataset_pipline/pipeline.py',action,'--config',str(p),'--depth'],stdout=log,stderr=subprocess.STDOUT)
            if ret.returncode:return msg('FAILED '+str(ret.returncode))
        msg('verified')
paths=sorted(root.glob('*/*/config.yaml'),key=lambda p:-yaml.safe_load(p.read_text())['sequence']['frames'])
with concurrent.futures.ThreadPoolExecutor(3) as pool:list(pool.map(render,paths))
