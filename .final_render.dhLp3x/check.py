from pathlib import Path
import numpy as np,cv2,json,csv,time,os
root=Path('/mnt/Data/RIght/MovingDrone_Final')
logs=Path(__file__).parent
def check(d):
    c=json.loads((d/'config_used.json').read_text())
    s=c['sequence']
    n=s['frames']
    cap=cv2.VideoCapture(str(d/'video.mp4'))
    depth_min=1.
    for i in range(n):
        ret,frame=cap.read()
        if not ret or frame.shape!=(s['height'],s['width'],3) or frame[::8,::8,1].std()<1:
            raise ValueError(f'RGB {i}')
        depth=cv2.imread(str(d/'depth'/f'depth_{i:06d}.png'),-1)
        if depth is None or depth.shape!=frame.shape[:2] or depth.dtype!=np.uint16 or not depth.any():
            raise ValueError(f'depth {i}')
        depth_min=min(depth_min,np.count_nonzero(depth)/depth.size)
    assert not cap.read()[0]
    cap.release()
    with (d/'poses.csv').open() as f:
        poses=list(csv.DictReader(f))
    assert len(poses)==n and all(int(p['frame_id'])==i for i,p in enumerate(poses))
    return dict(frames=n,min_valid_depth_fraction=depth_min,ok=True)
report={}
while True:
    for d in sorted(root.glob('*/*/video.mp4')):
        d=d.parent
        key=str(d.relative_to(root))
        if key in report:continue
        log=logs/('_'.join(d.parts[-2:])+'.log')
        if not log.exists() or 'Validated ' not in log.read_text(errors='replace'):continue
        try: report[key]=check(d)
        except Exception as e: report[key]=dict(ok=False,error=repr(e))
        print(key,report[key],flush=True)
        (logs/'full_check.json').write_text(json.dumps(report,indent=2))
    if not Path('/proc/160871').exists() or len(report)==18:break
    time.sleep(10)
