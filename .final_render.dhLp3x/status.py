import pathlib,json,hashlib,yaml,time
root=pathlib.Path('/mnt/Data/RIght/MovingDrone_Final')
b=pathlib.Path(__file__).parent
rows=[]
for log in sorted(root.glob('*/*/config.yaml')):
    cfg=yaml.safe_load(log.read_text())
    d=log.parent
    tag=cfg['map']['scene_name']
    if tag=='siegessaeule1_tile01':continue
    f=b/(tag+'.log')
    out=f.read_text(errors='replace') if f.exists() else ''
    n=cfg['sequence']['frames']
    count=sum(1 for p in (d/'depth').glob('depth_??????.png'))
    status='verified' if 'Validated ' in out else 'failed' if 'Traceback' in out else 'started' if f.exists() else 'pending'
    if status=='verified':
        assert n==count and (d/'video.mp4').stat().st_size>0
        used=json.loads((d/'config_used.json').read_text())
        assert used['trajectory']['manual_route_sha256']==hashlib.sha256(pathlib.Path(cfg['trajectory']['manual_route_file']).read_bytes()).hexdigest()
        assert all((d/k).exists() for k in ['trajectory.json','intrinsics.json','poses.csv','preview/camera_view_samples.jpg','dop_view.jpg','dop.jpg','dsm.npz'])
    if status in ('started','failed'):print(tag,count,n,status,out.splitlines()[-1:] )
    rows.append(dict(tile=str(d.relative_to(root)),expected=n,depth_pngs=count,status=status))
print(time.strftime('%H:%M:%S'),sum(x['depth_pngs'] for x in rows),'/',sum(x['expected'] for x in rows),'verified',sum(x['status']=='verified' for x in rows),'/',len(rows))
(b/'status.json').write_text(json.dumps(rows,indent=2))
