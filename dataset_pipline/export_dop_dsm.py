"""Export local metric DSM grids on the two existing orthophoto grids per flight."""
import argparse
import csv
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates


def extract(source, extent, bounds, size):
    """Bounds describe outer edges. Row zero is north."""
    h, w = source.shape
    width, height = size
    x0, y0, x1, y1 = extent
    left, bottom, right, top = bounds
    edges = np.array([(left-x0)*w/(x1-x0), (y1-top)*h/(y1-y0),
                      (right-x0)*w/(x1-x0), (y1-bottom)*h/(y1-y0)])
    l, t, r, b = edges
    if l < -1e-6 or t < -1e-6 or r > w+1e-6 or b > h+1e-6:
        raise ValueError('DOP extends beyond source DSM')
    col, row, end, stop = np.rint(edges).astype(int)
    if np.max(abs(edges-np.rint(edges))) < 1e-6 and (end-col,stop-row)==size:
        return source[row:stop,col:end], 'crop'
    # Interpolate fractional offsets without mixing invalid values into heights.
    xx = l + (np.arange(width)+.5)*(r-l)/width-.5
    yy = t + (np.arange(height)+.5)*(b-t)/height-.5
    result = map_coordinates(source,np.meshgrid(yy,xx,indexing='ij'),order=1,mode='nearest')
    return result, 'bilinear'


def export(tile, source, extent, meta, name, info):
    dst = tile / ('dsm_' + name + '.npz')
    with Image.open(tile / (name+'.jpg')) as image:
        size = image.size
    bounds = np.array(info['bounds'], dtype=np.float64)
    grid, method = extract(source,extent,bounds,size)
    valid = np.isfinite(grid)
    if not valid.any():
        raise ValueError(f'Empty DSM for {tile}')
    spacing = (bounds[2:]-bounds[:2])/size
    with tempfile.NamedTemporaryFile(dir=tile,suffix='.npz',delete=False) as tmp:
        tmp_path = Path(tmp.name)
        np.savez_compressed(tmp, height=grid, bounds=bounds, gsd=spacing[0],
                            gsd_xy=spacing, utm_offset=meta['utm_offset'],
                            epsg=32600+int(meta['utm_zone']),valid_mask=valid,
                            image=name+'.jpg', method=method)
    try:
        with np.load(tmp_path) as saved:
            assert saved['height'].shape == size[::-1]
            assert np.array_equal(saved['height'],grid,equal_nan=True)
            assert np.array_equal(saved['bounds'],bounds)
        tmp_path.chmod(0o664)
        tmp_path.replace(dst)
    finally:
        tmp_path.unlink(missing_ok=True)
    return [str(tile.relative_to(tile.parents[1])),dst.name,*size,method,
            float(valid.mean()),float(np.nanmin(grid)),float(np.nanmax(grid))]


def main(roots):
    entries = {root:[] for root in roots}
    videos = sorted((p for root in roots for p in root.glob('*/*/video.mp4')),
                    key=lambda p: str((p.parent/'dsm.npz').resolve()))
    previous = None
    for video in videos:
        tile = video.parent
        root = tile.parents[1]
        path = (tile/'dsm.npz').resolve(strict=True)
        meta = json.loads((tile/'meta.json').read_text())
        if path != previous:
            with np.load(path) as src:
                source = src['height'].astype(np.float32,copy=False)
                extent = src['bounds']
            source[(source <= -9000) | ~np.isfinite(source)] = np.nan
            previous = path
        assert np.allclose(extent, meta['dsm']['bounds'],atol=1e-6,rtol=0)
        view, = meta['dops'].values()
        for name,info in [('dop',meta['selected_dop']),('dop_view',view)]:
            record = export(tile,source,extent,meta,name,info)
            entries[root].append(record)
            print(root.name,*record,flush=True)
    for root, rows in entries.items():
        with (root/'dsm_manifest.csv').open('w',newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['tile','file','width','height','method','valid_fraction','min_local_z_m','max_local_z_m'])
            writer.writerows(sorted(rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots',type=Path,nargs='+')
    main(parser.parse_args().roots)
