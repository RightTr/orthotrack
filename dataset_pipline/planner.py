"""Turn a hand-drawn DOP path into a smooth, metric UAV route."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline
from dataset_pipline.trajectory import plan_altitude, rate_limited_heading
from dataset_pipline.collision import dsm_heights


def preview_route(points, bounds, frames, fps, plan):
    points=np.asarray(points,float);bounds=np.asarray(bounds,float)
    if points.ndim!=2 or points.shape[1]!=2 or len(points)<4 or not np.isfinite(points).all():
        raise ValueError('Draw a continuous route with at least four finite points')
    if np.any(points<bounds[:2]) or np.any(points>bounds[2:]):
        raise ValueError('Drawn route leaves its DOP')
    keep=np.r_[True,np.linalg.norm(np.diff(points,axis=0),axis=1)>.25]
    points=points[keep]
    if len(points)<4: raise ValueError('Draw a longer route before rendering')
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    drawn_length=float(arc[-1])
    sample=np.linspace(0,drawn_length,max(2000,int(drawn_length/.5)))
    dense=np.column_stack([np.interp(sample,arc,points[:,j]) for j in range(2)])
    n=int(frames);fps=float(fps)
    limits = np.array([fps, plan['max_speed_mps'], plan['max_turn_rate_deg_s'],
                       plan['max_vertical_speed_mps']], float)
    if n < 2 or not np.isfinite(limits).all() or np.any(limits <= 0):
        raise ValueError('Frames, FPS and motion limits must be positive')
    _, max_speed, max_turn, max_vertical = limits
    smooth_m = float(plan['route_smoothing_m'])
    spacing = sample[1] - sample[0]
    smooth = gaussian_filter1d(dense, smooth_m / spacing, axis=0, mode='nearest') if smooth_m else dense
    ds = np.linalg.norm(np.diff(smooth, axis=0), axis=1)
    if np.any(ds < 1e-9):
        raise ValueError('Route doubles back on itself. Draw a wider turn.')
    distance = np.r_[0., np.cumsum(ds)]
    tangent = np.unwrap(np.arctan2(np.gradient(smooth[:, 1]), np.gradient(smooth[:, 0])))
    curvature = np.abs(np.gradient(tangent, distance))
    slow_distance = float(plan['turn_slowdown_distance_m'])
    # Allocate extra time to bends before sampling, reserving vertical speed
    # for altitude following and a small margin for discrete heading changes.
    horizontal = np.sqrt(max_speed**2 - min(max_vertical, max_speed / 2)**2)
    seconds_per_m = gaussian_filter1d(1 + curvature * slow_distance, 3 / spacing) / horizontal
    seconds_per_m = np.maximum(seconds_per_m, curvature / np.deg2rad(.98 * max_turn))
    dt = ds * np.maximum(seconds_per_m[1:], seconds_per_m[:-1])
    time = np.r_[0., np.cumsum(dt)]
    times = np.linspace(0, time[-1], n)
    xy = CubicSpline(distance, smooth)(np.interp(times, time, distance))
    step = np.diff(xy, axis=0)
    speed = float(np.linalg.norm(step, axis=1).max() * fps)
    heading = np.unwrap(np.arctan2(step[:, 1], step[:, 0]))
    turn_rate = float(np.rad2deg(np.abs(np.diff(heading))).max(initial=0.) * fps)
    scale = max(speed / horizontal, turn_rate / max_turn, time[-1]*fps/(n-1))
    feasible = bool(scale <= 1 + 1e-8)
    recommended = int(np.ceil((n - 1) * scale)) + 1
    center = (bounds[:2] + bounds[2:]) / 2 + np.asarray(plan.get('look_at_center_offset_xy_m', [0., 0.]))
    yaw = rate_limited_heading(xy, center, plan, fps)
    camera_rate = float(np.rad2deg(np.abs(np.diff(yaw))).max() * fps)
    result = dict(xy=xy, yaw=yaw, smooth=smooth, smoothing_m=smooth_m, drawn_length_m=drawn_length,
                  optimized_distance_m=float(distance[-1]), max_speed_mps=speed,
                  max_turn_rate_deg_s=turn_rate, max_camera_rate_deg_s=camera_rate,
                  turn_limit_deg_s=float(max_turn), recommended_frames=recommended, feasible=feasible)
    if not feasible:
        result['error'] = f'Route exceeds motion limits. Try at least {recommended} frames or draw wider turns.'
    return result


def altitude_profile(xy, cfg, dsm, dsm_bounds):
    plan = cfg['trajectory']
    roof = dsm_heights(dsm, dsm_bounds, xy)
    altitude = plan_altitude(roof, plan['height_agl_m'] + cfg['map']['vertical_offset_m'],
                             plan['safe_distance_m'], min(plan['max_vertical_speed_mps'], plan['max_speed_mps']/2),
                             cfg['sequence']['fps'])
    return roof, altitude


def make_manual_route(cfg, bounds):
    plan=cfg['trajectory']
    route_path=Path(plan['manual_route_file'])
    if not route_path.is_file():
        raise FileNotFoundError(f'Draw and save a route first: {route_path}')
    route=json.loads(route_path.read_text())
    points=np.asarray(route['points_world_xy_m'],float)
    bounds=np.asarray(bounds,float)
    drawn_bounds=np.asarray(route['dop_bounds_local'],float)+np.tile(np.asarray(route['utm_offset'][:2],float),2)
    if not np.allclose(drawn_bounds,bounds,rtol=0,atol=.01):
        raise ValueError(f'Drawn route belongs to a different DOP crop: {route_path}')
    frames=int(cfg['sequence']['frames'])
    result=preview_route(points,bounds,frames,cfg['sequence']['fps'],plan)
    if not result['feasible']:
        raise ValueError(result['error'])
    xy=result['xy']
    if np.any(xy<bounds[:2]) or np.any(xy>bounds[2:]):
        raise ValueError('Smoothed route leaves its DOP')
    plan['route_optimization']={k:v for k,v in result.items() if k not in ('xy','yaw','smooth','feasible','error')}
    return xy


def challenge_report(cfg, positions, rotations, agl):
    steps=np.linalg.norm(np.diff(positions,axis=0),axis=1)
    tilt=np.rad2deg(np.arccos(np.clip(-rotations[:,2,2],-1,1)))
    return {'route_source':'manual_2d','frames':len(positions),'distance_m':float(steps.sum()),
            'route_optimization':cfg['trajectory']['route_optimization'],
            'target_agl_m':cfg['trajectory']['height_agl_m'],
            'reference_agl_min_m':cfg['trajectory']['reference_agl_min_m'],
            'reference_agl_m':cfg['trajectory']['reference_agl_m'],
            'reference_agl_max_m':cfg['trajectory']['reference_agl_max_m'],
            'reference_tilt_from_nadir_deg':cfg['trajectory']['tilt_from_nadir_deg'],
            'camera_tilt_lock_deg':cfg['trajectory']['camera_tilt_lock_deg'],
            'agl_min_m':float(agl.min()),'agl_max_m':float(agl.max()),
            'tilt_min_deg':float(tilt.min()),'tilt_median_deg':float(np.median(tilt)),
            'tilt_max_deg':float(tilt.max())}
