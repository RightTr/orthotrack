"""Browser UI for drawing routes and generating saved DOP tiles."""
import argparse
from functools import lru_cache
import json
import subprocess
import sys
import traceback
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import unquote,urlparse

import cv2
import numpy as np
import yaml

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from dataset_pipline.route_editor.tiles import accept_candidate,crop_candidate,scene_names,source_info
from dataset_pipline.loader import SceneLoader
from dataset_pipline.planner import preview_route, altitude_profile
from dataset_pipline.trajectory import check_tilt, make_forward_poses
from dataset_pipline.utils import crop_dop,frustum_hits,view_warning

PAGE=Path(__file__).with_name('index.html')
mesh_height_cache={}


def tile_catalog(root,ref_path):
    catalog={}
    pattern='tile*/config.yaml' if (root/'meta.json').is_file() or root.name in scene_names(ref_path) else '*/tile*/config.yaml'
    for path in sorted(root.glob(pattern)):
        cfg=yaml.safe_load(path.read_text())
        ref=Path(cfg['map']['reference_scene'])
        loader=SceneLoader(ref,load_dsm=False,load_mesh=False)
        meta=loader.meta
        dop=loader.dop_info()
        name=cfg['map']['scene_name']
        image=ref/dop['file']
        catalog[name]={'name':name,'scene':path.parent.parent.name,
                       'width':cfg['map']['crop_width_px'],'height':cfg['map']['crop_height_px'],
                       'bounds_local':dop['bounds'],'utm_offset':meta['utm_offset'],
                       'image':image,'route':Path(cfg['trajectory']['manual_route_file']),
                       'config':path,
                       'agl_min_m':cfg['trajectory']['reference_agl_min_m'],
                       'agl_m':cfg['trajectory']['reference_agl_m'],
                       'height_agl_m':cfg['trajectory']['height_agl_m'],
                       'agl_max_m':cfg['trajectory']['reference_agl_max_m'],
                       'tilt_deg':cfg['trajectory']['tilt_from_nadir_deg'],
                       'tilt_min':cfg['trajectory'].get('minimum_tilt_from_nadir_deg', 0.),
                       'tilt_max':cfg['trajectory'].get('maximum_tilt_from_nadir_deg', 70.),
                       'camera_center_weight':cfg['trajectory'].get('camera_center_weight',0.),
                       'max_speed_mps':cfg['trajectory']['max_speed_mps'],
                       'max_turn_rate_deg_s':cfg['trajectory']['max_turn_rate_deg_s'],
                       'frames':cfg['sequence']['frames'],
                       'sequence':cfg['sequence'],'trajectory':cfg['trajectory']}
    return catalog


def editor_route(tile, submitted):
    """Use one local coordinate system and motion profile for every web preview."""
    cfg = yaml.safe_load(tile['config'].read_text())
    plan = cfg['trajectory']
    plan.pop('heading_lookahead_m', None)
    plan.setdefault('camera_center_weight', 0.)
    points = np.asarray(submitted['points'], float)
    if points.ndim != 2 or points.shape[1] != 2 or not 4 <= len(points) <= 20000:
        raise ValueError('Draw a continuous route with at least four points')
    if not np.isfinite(points).all() or np.any(points < 0) or np.any(points > 1):
        raise ValueError('Route points must stay inside the DOP')
    pixel = points * [tile['width'], tile['height']]
    if np.linalg.norm(np.diff(pixel, axis=0), axis=1).sum() < 20:
        raise ValueError('Draw a longer route')
    frames = int(submitted.get('frames', tile['frames']))
    if not 2 <= frames <= 20000:
        raise ValueError('Frame count must be between 2 and 20000')
    cfg['sequence']['frames'] = frames
    for key in ('height_agl_m', 'tilt_from_nadir_deg', 'camera_center_weight',
                'max_speed_mps', 'max_turn_rate_deg_s'):
        plan[key] = float(submitted.get(key, plan[key]))
        if not np.isfinite(plan[key]):
            raise ValueError(f'Invalid {key}')
    if plan['height_agl_m'] <= 0:
        raise ValueError('Height AGL must be positive')
    check_tilt(plan)
    x0, y0, x1, y1 = tile['bounds_local']
    local = points * [x1-x0, y0-y1] + [x0, y1]
    route = preview_route(local, tile['bounds_local'], frames, cfg['sequence']['fps'], plan)
    return cfg, route, points, pixel, local


@lru_cache(maxsize=32)
def mesh_extent(path, modified_ns):
    with np.load(path) as data:
        xy = data['vertices'][:, :2]
        return np.r_[xy.min(0), xy.max(0)]


def dop_view_preview(tile, cfg, route):
    plan = cfg['trajectory']
    loader = SceneLoader(cfg['map']['reference_scene'], load_mesh=False)
    dsm, dsm_bounds = loader.dsm()
    roof, altitude = altitude_profile(route['xy'], cfg, dsm, dsm_bounds)
    local = np.column_stack((route['xy'], altitude))
    crop = np.asarray(tile['bounds_local'], float)
    center = (crop[:2] + crop[2:]) / 2
    plan['look_at_center_xy'] = center + np.asarray(plan.get('look_at_center_offset_xy_m', [0., 0.]))
    plan['look_at_z'] = float(np.nanmedian(roof) + cfg['map']['vertical_offset_m'])
    plan['camera_tilt_lock_deg'] = plan['tilt_from_nadir_deg']
    rotations = make_forward_poses(local, cfg)
    hits=frustum_hits(local,rotations,float(np.nanmedian(roof)),cfg,dsm,dsm_bounds)
    ground_hits=hits[np.isfinite(hits[:,:,0])]
    if not len(ground_hits):raise ValueError('Camera view does not intersect the ground')
    half=(crop[2:]-crop[:2])*plan.get('max_view_crop_scale',5.)/2
    bounds=np.r_[np.minimum(ground_hits.min(0),local[:,:2].min(0))-10,
                 np.maximum(ground_hits.max(0),local[:,:2].max(0))+10]
    full_dop,full_image=loader.dop(cfg['map']['dop_year'],render=True)
    texture=np.asarray(full_dop['bounds'],float)
    bounds[:2]=np.maximum(np.maximum(bounds[:2],center-half),texture[:2])
    bounds[2:]=np.minimum(np.minimum(bounds[2:],center+half),texture[2:])
    view,actual=crop_dop(full_image,texture,bounds)
    for xy in route['xy']:
        px=int((xy[0]-actual[0])/(actual[2]-actual[0])*view.shape[1])
        py=int((actual[3]-xy[1])/(actual[3]-actual[1])*view.shape[0])
        if 0<=px<view.shape[1] and 0<=py<view.shape[0]:cv2.circle(view,(px,py),2,(0,255,255),-1)
    overlap=((hits[:,:,0]>=crop[0])&(hits[:,:,0]<=crop[2])&
             (hits[:,:,1]>=crop[1])&(hits[:,:,1]<=crop[3]))
    valid=np.isfinite(hits[:,:,0]);coverage=float(overlap[valid].mean())
    ok,encoded=cv2.imencode('.jpg',view,[cv2.IMWRITE_JPEG_QUALITY,88])
    if not ok:raise ValueError('Cannot encode DOP view preview')
    mesh = (loader.root / 'mesh.npz').resolve()
    render_bounds = np.r_[np.minimum(crop[:2], ground_hits.min(0)),
                          np.maximum(crop[2:], ground_hits.max(0))]
    warning = view_warning(render_bounds, dsm_bounds, mesh_extent(mesh, mesh.stat().st_mtime_ns), texture)
    if not warning and coverage < plan.get('min_view_overlap_fraction', .35):
        warning = f'Camera view overlap with selected tile is too low ({coverage:.1%}).'
    return encoded.tobytes(),coverage,actual,warning


def height_view_preview(cfg,route):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    from scipy.ndimage import distance_transform_edt
    ref = Path(cfg['map']['reference_scene'])
    loader = SceneLoader(ref, load_mesh=False)
    local_xy = route['xy']
    roof, local_z = altitude_profile(local_xy, cfg, *loader.dsm())
    key=str(ref)
    if key not in mesh_height_cache:
        with np.load(ref/'mesh.npz') as data:vertices=data['vertices'].astype(np.float32)
        xmin,ymin=vertices[:,:2].min(0);xmax,ymax=vertices[:,:2].max(0);nx=ny=450
        ix=np.clip(((vertices[:,0]-xmin)/(xmax-xmin)*nx).astype(int),0,nx-1)
        iy=np.clip(((vertices[:,1]-ymin)/(ymax-ymin)*ny).astype(int),0,ny-1)
        grid=np.full((ny,nx),-np.inf,np.float32);np.maximum.at(grid,(iy,ix),vertices[:,2])
        valid=np.isfinite(grid)&(grid>-np.inf)
        nearest=distance_transform_edt(~valid,return_distances=False,return_indices=True)
        grid=grid[tuple(nearest)]
        mesh_height_cache[key]=(grid,(float(xmin),float(xmax),float(ymin),float(ymax)))
    grid,extent=mesh_height_cache[key]
    distance=np.r_[0,np.cumsum(np.linalg.norm(np.diff(local_xy,axis=0),axis=1))]
    fig,(ax,profile)=plt.subplots(1,2,figsize=(14,6),gridspec_kw={'width_ratios':[1.25,1]})
    image=ax.imshow(grid,extent=extent,origin='lower',cmap='terrain',aspect='equal')
    seg=np.stack((np.column_stack((local_xy[:-1,0],local_xy[:-1,1])),
                  np.column_stack((local_xy[1:,0],local_xy[1:,1]))),axis=1)
    norm=Normalize(float(np.nanmin(grid)),float(max(np.nanmax(grid),np.max(local_z))))
    route_line=LineCollection(seg,cmap='plasma',norm=norm,linewidth=2.5);route_line.set_array((local_z[:-1]+local_z[1:])/2)
    ax.add_collection(route_line);ax.set_xlim(extent[:2]);ax.set_ylim(extent[2:]);ax.set_title('Full mesh height + UAV trajectory')
    ax.set_xlabel('Local X (m)');ax.set_ylabel('Local Y (m)');fig.colorbar(image,ax=ax,label='Mesh Z (m)',shrink=.75)
    fig.colorbar(route_line,ax=ax,label='UAV Z (m)',shrink=.75)
    profile.plot(distance,roof,color='#66502b',label='Mesh/DSM surface')
    profile.plot(distance,local_z,color='#d74726',label='UAV altitude')
    profile.fill_between(distance,roof,local_z,color='#ef9a66',alpha=.2)
    profile.set_title('Altitude along trajectory');profile.set_xlabel('Distance along route (m)');profile.set_ylabel('Local Z (m)');profile.legend()
    fig.tight_layout();from io import BytesIO
    output=BytesIO();fig.savefig(output,format='png',dpi=130);plt.close(fig)
    return output.getvalue()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ref-path',type=Path,required=True,
                        help='Reference scene root or one scene directory')
    parser.add_argument('--save-path',type=Path,default=Path('/mnt/Data/RIght/MovingDrone_Final'),
                        help='Tile output root or one scene directory')
    parser.add_argument('--host',default='127.0.0.1')
    parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args()
    args.ref_path=args.ref_path.resolve();args.save_path=args.save_path.resolve()
    args.save_path.mkdir(parents=True, exist_ok=True)
    lock=Lock()
    render_lock=Lock()
    height_lock=Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,data,content_type='application/json'):
            if not isinstance(data,bytes): data=json.dumps(data).encode()
            self.send_response(status)
            self.send_header('Content-Type',content_type)
            self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            self.wfile.write(data)

        def body(self):
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<2000000:raise ValueError('Request is too large')
            return json.loads(self.rfile.read(length))

        def do_GET(self):
            path=unquote(urlparse(self.path).path)
            if path=='/':return self.reply(200,PAGE.read_bytes(),'text/html; charset=utf-8')
            if path=='/api/scenes':return self.reply(200,scene_names(args.ref_path))
            if path.startswith('/api/source/'):
                scene=path.rsplit('/',1)[-1];info=source_info(scene,args.ref_path)
                h,w=info['image'].shape[:2]
                return self.reply(200,{'width':w,'height':h,'year':info['year'],
                                       'agl':info['agl'],'tilt':info['tilt']})
            if path.startswith('/source-image/'):
                scene=path.rsplit('/',1)[-1];image=source_info(scene,args.ref_path)['image']
                h,w=image.shape[:2];scale=min(1.,1800/max(h,w))
                if scale<1:image=cv2.resize(image,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
                ok,encoded=cv2.imencode('.jpg',image)
                if not ok:raise ValueError('Cannot encode reference DOP preview')
                return self.reply(200,encoded.tobytes(),'image/jpeg')
            if path=='/api/tiles':
                return self.reply(200,[{k:v for k,v in tile.items() if k not in ('image','route','utm_offset','sequence','trajectory','config')}
                                       |{'saved':tile['route'].is_file(),
                                         'generated':all((tile['config'].parent/path).exists()
                                                         for path in ('video.mp4','poses.csv','depth/metadata.json'))}
                                       for tile in tile_catalog(args.save_path,args.ref_path).values()])
            kind,_,name=path.lstrip('/').partition('/')
            tile=tile_catalog(args.save_path,args.ref_path).get(name)
            if tile is None:return self.reply(404,{'error':'Unknown DOP tile'})
            if kind=='dop':return self.reply(200,tile['image'].read_bytes(),'image/jpeg')
            if kind=='route':
                if not tile['route'].is_file():return self.reply(404,{'error':'No route saved'})
                return self.reply(200,tile['route'].read_bytes())
            if kind=='preview-image':
                preview=tile['config'].parent/'preview'/'first_frame_rgb.png'
                return self.reply(200,preview.read_bytes(),'image/png')
            return self.reply(404,{'error':'Not found'})

        def do_POST(self):
            path=unquote(urlparse(self.path).path)
            try:
                submitted=self.body()
                if path=='/api/accept':
                    candidate=crop_candidate(submitted['scene'],submitted['rect'],args.ref_path)
                    with lock:
                        name,config_path=accept_candidate(candidate,args.save_path,args.ref_path)
                    return self.reply(200,{'name':name,'config':str(config_path)})
                kind,_,name=path.lstrip('/').partition('/')
                tile=tile_catalog(args.save_path,args.ref_path).get(name)
                if kind in ('plan-preview', 'generate') and tile is not None:
                    if not tile['route'].is_file():
                        raise ValueError('Save a route before rendering')
                    action = 'preview' if kind == 'plan-preview' else 'generate'
                    command = [sys.executable, str(ROOT/'dataset_pipline/pipeline.py'),
                               action, '--config', str(tile['config'])]
                    if action == 'generate':
                        if submitted.get('depth', True):
                            command.append('--depth')
                        if not submitted.get('rgb', True):
                            if '--depth' not in command:
                                raise ValueError('Select RGB, depth, or both')
                            command.append('--no-rgb')
                    if not render_lock.acquire(blocking=False):
                        return self.reply(409, {'error':'A GPU render is already running'})
                    try:
                        proc = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
                    finally:
                        render_lock.release()
                    log = (proc.stdout + '\n' + proc.stderr).strip()[-3000:]
                    if proc.returncode:
                        if "ValueError: " in log:
                            return self.reply(400, {"error": log.rsplit("ValueError: ", 1)[1]})
                        return self.reply(500, {'error': log or f'Renderer exited with status {proc.returncode}'})
                    return self.reply(200, {'log': log, 'scene': str(tile['config'].parent)})
                if kind in ('route','route-preview','dop-view','height-view') and tile is not None:
                    cfg, result, points, pixel, local = editor_route(tile, submitted)
                if kind=='dop-view' and tile is not None:
                    image,coverage,bounds,warning=dop_view_preview(tile,cfg,result)
                    self.send_response(200);self.send_header('Content-Type','image/jpeg')
                    self.send_header('Content-Length',str(len(image)))
                    if warning: self.send_header('X-View-Warning', warning)
                    self.send_header('X-DOP-Coverage',f'{coverage:.3f}')
                    self.send_header('X-DOP-Bounds',','.join(f'{v:.1f}' for v in bounds))
                    self.end_headers();self.wfile.write(image);return
                if kind=='height-view' and tile is not None:
                    with height_lock:image=height_view_preview(cfg,result)
                    return self.reply(200,image,'image/png')
                if kind not in ('route','route-preview') or tile is None:return self.reply(404,{'error':'Unknown DOP tile'})
                x0,y0,x1,y1=tile['bounds_local']
                offset = np.asarray(tile['utm_offset'][:2])
                world = local + offset
                frames = cfg['sequence']['frames']
                tilt = cfg['trajectory']['tilt_from_nadir_deg']
                aim = cfg['trajectory']['camera_center_weight']
                metrics = {k:v for k,v in result.items() if k not in ('xy','smooth','yaw')}
                metrics['frames'] = frames
                ids = np.linspace(0, frames-1, min(12, frames), dtype=int)
                anchors = (result['xy'][ids] - [x0,y1]) / [x1-x0,y0-y1] * [tile['width'],tile['height']]
                metrics['arrows'] = np.column_stack((anchors, result['yaw'][ids])).tolist()
                smooth_local=result['smooth']
                smooth_norm=np.column_stack(((smooth_local[:,0]-x0)/(x1-x0),
                                             (y1-smooth_local[:,1])/(y1-y0)))
                smooth_pixel=smooth_norm*np.array([tile['width'],tile['height']])
                if kind=='route-preview':
                    return self.reply(200,{'points_pixel_xy':smooth_pixel.tolist(),'metrics':metrics})
                route={'name':name,'source':'hand_drawn_2d','status':'draft',
                       'image_size_px':[tile['width'],tile['height']],
                       'dop_bounds_local':tile['bounds_local'],'utm_offset':tile['utm_offset'],
                       'reference_agl_m':[tile['agl_min_m'],tile['agl_m'],tile['agl_max_m']],
                       'reference_tilt_from_nadir_deg':tilt,'camera_center_weight':aim,
                       'frames':frames,
                       'points_normalized':points.tolist(),'points_pixel_xy':pixel.tolist(),
                       'points_local_xy_m':local.tolist(),'points_world_xy_m':world.tolist(),
                       'points_smoothed_normalized':smooth_norm.tolist(),
                       'points_smoothed_pixel_xy':smooth_pixel.tolist(),
                       'points_smoothed_world_xy_m':(smooth_local+offset).tolist(),
                       'smoothing_m':result['smoothing_m'],'smooth_preview':metrics}
                target=tile['route'];target.parent.mkdir(parents=True,exist_ok=True)
                tmp=target.with_suffix('.json.tmp');tmp.write_text(json.dumps(route,indent=2));tmp.replace(target)
                temp=tile['config'].with_suffix('.yaml.tmp')
                temp.write_text(yaml.safe_dump(cfg,sort_keys=False));temp.replace(tile['config'])
                state_path=args.save_path/'selected_tiles.json'
                if state_path.is_file():
                    with lock:
                        state=json.loads(state_path.read_text())
                        if name in state.get('tiles',{}):
                            state['tiles'][name]['status']='drawn'
                            temp=state_path.with_suffix('.json.tmp')
                            temp.write_text(json.dumps(state,indent=2));temp.replace(state_path)
                return self.reply(200,{'saved':str(target),'points':len(points),
                                       'smooth_points':len(smooth_pixel),'points_pixel_xy':smooth_pixel.tolist(),
                                       'frames':frames,
                                       'metrics':metrics})
            except (ValueError,KeyError,TypeError,json.JSONDecodeError) as error:
                return self.reply(400,{'error':str(error)})
            except Exception as error:
                traceback.print_exc()
                return self.reply(500,{'error':str(error)})

    server=ThreadingHTTPServer((args.host,args.port),Handler)
    print(f'Route editor: http://{args.host}:{args.port} ({len(scene_names(args.ref_path))} scenes)',flush=True)
    server.serve_forever()


if __name__=='__main__':
    main()
