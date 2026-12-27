"""Manual-route camera orientations and GES-compatible pose export."""
import json
from pathlib import Path
import numpy as np
from pyproj import Transformer
from scipy.spatial.transform import Rotation


def check_tilt(plan):
    tilt = float(plan['tilt_from_nadir_deg'])
    low = float(plan.get('minimum_tilt_from_nadir_deg', 0.))
    high = float(plan.get('maximum_tilt_from_nadir_deg', 70.))
    if not low <= tilt <= high:
        raise ValueError(f'Tilt {tilt:g}° is outside {low:g}°–{high:g}° from nadir. Lower angles look more directly down.')
    return tilt


def rate_limited_heading(xy, center, plan, fps):
    """Bound the unwrapped aim angle with symmetric forward/backward envelopes."""
    # The local tangent follows the direction of travel even on tight bends.
    # One-sided endpoint differences keep the final frame facing forward.
    direction = np.gradient(xy, axis=0)
    toward = np.asarray(center) - xy
    weight = float(plan.get('camera_center_weight', 0.))
    if not 0 <= weight <= 1:
        raise ValueError('Camera aim must be between 0 and 1')
    def unit(v):
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

    aim = (1 - weight) * unit(direction) + weight * unit(toward)
    valid = np.flatnonzero(np.linalg.norm(aim, axis=1) > 1e-8)
    if not len(valid):
        raise ValueError('Camera aim is undefined along the entire route')
    angle = np.unwrap(np.arctan2(aim[valid, 1], aim[valid, 0]))
    yaw = np.interp(np.arange(len(xy)), valid, angle)
    step = np.deg2rad(plan['max_turn_rate_deg_s']) / fps
    # At an abrupt change, start turning early and finish after the bend.
    lower, upper = yaw.copy(), yaw.copy()
    for lo, hi in ((lower, upper), (lower[::-1], upper[::-1])):
        for i in range(1, len(yaw)):
            lo[i] = max(lo[i], lo[i-1] - step)
            hi[i] = min(hi[i], hi[i-1] + step)
    return (lower + upper) / 2


def make_forward_poses(positions, cfg):
    plan = cfg['trajectory']
    if np.any(positions[:, 2] <= plan['look_at_z']):
        raise ValueError('Camera must stay above its look-at surface')
    yaw = rate_limited_heading(positions[:, :2], plan['look_at_center_xy'], plan, cfg['sequence']['fps'])
    tilt = np.deg2rad(plan['camera_tilt_lock_deg'])
    c, s = np.cos(yaw), np.sin(yaw)
    forward = np.column_stack((c*np.sin(tilt), s*np.sin(tilt), np.full_like(c, -np.cos(tilt))))
    # In ENU a camera facing east has south on its image right.
    # OpenCV camera axes are right, down, forward, including at nadir.
    right = np.column_stack((s, -c, np.zeros_like(c)))
    return np.stack((right, np.cross(forward, right), forward), axis=2)


def motion_metrics(positions, rotations, cfg):
    """Check actual 3D speed and shortest SO(3) angle between consecutive frames."""
    fps = cfg['sequence']['fps']
    plan = cfg['trajectory']
    delta = np.diff(positions, axis=0)
    relative = rotations[:-1].transpose(0, 2, 1) @ rotations[1:]
    angles = Rotation.from_matrix(relative).magnitude()
    peaks = dict(max_speed_mps=float(np.linalg.norm(delta, axis=1).max()*fps),
                 max_vertical_speed_mps=float(np.abs(delta[:, 2]).max()*fps),
                 max_camera_rate_deg_s=float(np.rad2deg(angles.max())*fps))
    for key, peak in peaks.items():
        limit = plan['max_turn_rate_deg_s' if key == 'max_camera_rate_deg_s' else key]
        if not np.isfinite(peak) or peak > limit + 1e-5:
            raise ValueError(f'{key} reached {peak:.3f} (limit {limit}). Add frames or smooth the route.')
    return peaks


def plan_altitude(ground, agl, clearance, max_vertical_speed, fps):
    altitude=np.maximum(ground+agl,ground+clearance)
    step=max_vertical_speed/fps
    for i in range(len(altitude)-2,-1,-1):
        altitude[i]=max(altitude[i],altitude[i+1]-step)
    for i in range(1,len(altitude)):
        altitude[i]=max(altitude[i],altitude[i-1]-step)
    return altitude


def export_ges(path, positions, rotations, cfg):
    zone = cfg['map']['utm_zone']
    to_geo = Transformer.from_crs(f'EPSG:326{zone}', 'EPSG:4979', always_xy=True)
    to_ecef = Transformer.from_crs('EPSG:4979','EPSG:4978',always_xy=True)
    lon,lat,alt = to_geo.transform(positions[:,0],positions[:,1],positions[:,2])
    ex,ey,ez = to_ecef.transform(lon,lat,alt)
    frames=[]
    for i in range(len(positions)):
        la,lo=np.deg2rad(lat[i]),np.deg2rad(lon[i]); sl,cl=np.sin(la),np.cos(la); so,co=np.sin(lo),np.cos(lo)
        ecef_to_enu=np.array([[-so,co,0],[-sl*co,-sl*so,cl],[cl*co,cl*so,sl]])
        angles=Rotation.from_matrix(ecef_to_enu.T @ rotations[i]).as_euler('XYZ',degrees=True)
        frames.append({'coordinate':{'latitude':float(lat[i]),'longitude':float(lon[i]),'altitude':float(alt[i])},'position':{'x':float(ex[i]),'y':float(ey[i]),'z':float(ez[i])},'rotation':dict(zip('xyz',map(float,angles))),'fovVertical':cfg['sequence']['fov_vertical_deg']})
    doc={'name':cfg['sequence']['name'],'width':cfg['sequence']['width'],'height':cfg['sequence']['height'],'frameRate':cfg['sequence']['fps'],'numFrames':len(frames)-1,'durationSeconds':len(frames)/cfg['sequence']['fps'],'cameraFrames':frames}
    Path(path).write_text(json.dumps(doc))
    return doc
