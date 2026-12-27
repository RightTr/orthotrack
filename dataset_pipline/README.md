# MovingDrone Tile Pipeline

Create UAV sequences from a hand-cropped DOP tile and a drawn 2D route. Rendering reuses the reference scene's mesh and DOP.

## Start the editor

Run from the OrthoTrack repository root.

```bash
conda activate dualmap
EGL_PLATFORM=surfaceless python dataset_pipline/route_editor/app.py \
  --ref-path /mnt/Data/RIght/MovingDrone_Ref \
  --host 127.0.0.1 --port 8765
```

Open [http://localhost:8765](http://localhost:8765). New tiles go to `/mnt/Data/RIght/MovingDrone_Final` by default. Use `--save-path` to override this directory. A tile is stored as `<save-path>/<scene>/tile01/`.

## Create and render a tile

1. In **Draw route**, select a scene, crop its DOP, and draw a route.
2. Set **Height AGL**, **Tilt from nadir**, **Frames**, and **Camera aim**. The previews show the camera view, mesh height, route speed, and camera direction.
3. Click **Plan + Preview first RGB**. Adjust the route or frame count if planning fails. More frames give the UAV more time to travel the same route, reducing its speed.
4. In **Generate data**, select the saved tile and choose **RGB video**, **Depth maps**, or both.

Each scene has a directory containing its tiles.

```text
/mnt/Data/RIght/MovingDrone_Final/airport10/tile01/
```

New tiles use a camera tilt of 55° from nadir (0°–70° allowed). The defaults in `config/config.yaml` limit 3D speed to 8 m/s, vertical speed to 3 m/s, and both flight heading and camera rotation to 6°/s. At 15 FPS this allows 0.4° per frame. **Max speed** and **Max turn & camera** are saved per tile. The planner reserves part of the speed budget for altitude changes, slows down near bends, and starts rotating the camera before sharp changes of aim. The camera may temporarily point away from its requested target. The editor shows horizontal speed and the recommended frame count. See `plan_report.json` for the final 3D and angular peaks.

 Generation requires the OrthoTrack GPU rendering environment with Open3D/EGL.

## Command line

```bash
python dataset_pipline/pipeline.py plan --config /path/to/tile/config.yaml
python dataset_pipline/pipeline.py preview --config /path/to/tile/config.yaml
python dataset_pipline/pipeline.py generate --config /path/to/tile/config.yaml --depth
python dataset_pipline/pipeline.py validate --config /path/to/tile/config.yaml --depth
```

Omit `--depth` to generate RGB only. Add `--no-rgb --depth` for depth only. Outputs are stored in the tile directory, including `video.mp4` when RGB is selected and `depth/` when depth is selected.
