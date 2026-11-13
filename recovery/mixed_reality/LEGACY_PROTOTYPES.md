# Historical camera-overlay prototypes

These are the earlier laptop/AI-deck ArUco and OptiTrack/VTK experiments,
retained to explain the development history. They are not the current Unreal
mixed-reality pipeline. Statements below about future OptiTrack integration,
VTK rendering, flat materials, or planned Unreal support describe those older
prototypes only. Start with [README.md](README.md) for the working system.

## Historical status


The first demo places the single exported pimiento plant over the Crazyflie
AI-deck camera stream. It renders the actual FBX triangle mesh in 3D each frame, so the
plant has perspective, depth ordering, and parallax as the camera moves around
the floor marker. The marker is a temporary pose reference; the intended
operational pose source is OptiTrack's reflective-marker rigid-body tracking.

The live pipeline receives NanoCockpit CPX grayscale frames, runs OpenCV/ArUco
for marker pose, uses VTK for 3D rendering, and OpenCV for compositing. Unreal
Engine 5.1.1 remains installed with the imported FBX and a saved one-plant
preview level. Unreal's built-in
Media Framework supports live camera capture on Windows and Android; Linux
currently has the WebM player, so this live camera path uses VTK.
Epic's [Media Framework reference](https://dev.epicgames.com/documentation/unreal-engine/media-framework-technical-reference-for-unreal-engine)
documents those platform limits.

The rendered plant uses flat colors by FBX material slot because the FBX does
not contain the referenced textures. The demo does not yet use OptiTrack, ROS
image output, real-scene occlusion, or shadows/contact lighting.

## Run the demo

Dependencies available on this host are OpenCV 4.5.4 with ArUco, VTK 9.1,
Assimp 5.2.2 development files, and a C++ compiler. The launcher builds the
small Assimp FBX reader, exports mesh data under the ignored Unreal `Saved`
folder, then connects to the AI-deck streamer and opens the mixed-reality window:

```bash
bash recovery/mixed_reality/run_overlay.sh
```

Close `plt_viewer` first, then press `q` or Escape to close this preview. The
overlay connects to `aideck.local:5000`, like `plt_viewer`, and uses each raw
Crazyflie camera frame for both the background and ArUco tracking. Override
the endpoint with `--host` and `--port`. The stream is grayscale. Without
calibration, it assumes a moderate field of view, so pose and scale are
approximate.

The preview opens in a resizable window with the camera's aspect ratio kept.
Resize it using the window border or maximize button; the camera feed and plant
overlay scale together for display while tracking continues at stream resolution.

## OptiTrack crop-row projection test

The first row-placement test projects repeated pimiento plant meshes over the
live AI-deck image. Each row runs parallel to OptiTrack +Z; its X/Y position
comes from the mean of that row's labeled marker positions, and plants are
placed between the anchors at 0.6 m spacing by default. The camera transform
uses the CFbl rigid body, the camera's +Z-forward/+Y-up/+X-left axes, and the
AI-deck mount offset `(0, -0.003, 0.025) m`. The initial lens model uses the
published 87 degree FOV; provide a calibration YAML for accurate projection.

Close `plt_viewer` and run:

```bash
python3 recovery/mixed_reality/PimientoAR/Content/Python/camera_crop_lines_preview.py
```

The current marker groups are row 1 `50641,50644,50750` and row 2
`50713,50749`, based on the latest live stream. Override them with
`--row1-markers` and `--row2-markers` if Motive assigns different IDs. Adjust
plant spacing with `--plant-spacing 0.5` as needed. This initial geometric
overlay still needs tuning against the physical scene.

## Floor marker

Generate the 100 mm square ArUco marker on a US Letter page:

```bash
python3 recovery/mixed_reality/PimientoAR/Content/Python/generate_marker.py
```

This writes `pimiento_marker_0.pdf` and `pimiento_marker_0.png` in the repo
root. Print the PDF at **Actual Size / 100%**, verify the square with a ruler,
and place it flat on the floor with the printed side facing the camera. The
plant base sits at the marker origin and the plant's local +Z axis follows the
marker surface normal, perpendicular to the floor.

The preview defaults to a 100 mm marker. The earlier physical print was 50 mm;
to use that one, run:

```bash
bash recovery/mixed_reality/run_overlay.sh --marker-size 0.05
```

The marker is only a temporary anchor for this demo. The final setup should use
OptiTrack's reflective-marker rigid-body pose instead.

## Pose stabilization

The floor assumption lets the filter stabilize the marker normal while still
allowing the plant to yaw around that normal:

- marker Z-axis direction: 0.30 s time constant;
- yaw around marker Z: 0.08 s time constant;
- translation: 0.08 s time constant.

The tracker also seeds each new iterative pose estimate from the previous
filtered pose to reduce planar-marker solution flips. Tune the filter from the
launcher, for example:

```bash
bash recovery/mixed_reality/run_overlay.sh --normal-smoothing 0.4 --yaw-smoothing 0.08 --position-smoothing 0.08
```

Increase `--normal-smoothing` to steady the up direction more, or decrease it
if camera movement feels delayed. `--yaw-smoothing` controls rotation around
the floor normal. The app sends timestamped pose JSON to `127.0.0.1:5005` for a
future bridge; there is no active UE or ROS subscriber on that port yet.

## Camera calibration

For reliable metric pose, calibrate the AI-deck camera with a checkerboard
with 9 by 6 inner corners and 25 mm squares. Capture at least ten views at
varied distances and tilts:

```bash
python3 recovery/mixed_reality/PimientoAR/Content/Python/calibrate_camera.py --output camera_calibration.yml
bash recovery/mixed_reality/run_overlay.sh --calibration camera_calibration.yml
```

During calibration, press Space to capture each usable view and `q` when done.
The calibration image size must match the AI-deck stream resolution used by
the live preview.

## Files

- `PimientoAR/PimientoAR.uproject`: Unreal 5.1.1 authoring/preview project.
- `PimientoAR/Content/Python/import_plant.py`: imports the FBX, creates the
  preview level, converts its meter-scale coordinates to Unreal centimeters,
  and compensates for the FBX's offset origin.
- `PimientoAR/Content/Python/export_mesh.cpp`: Assimp-based FBX triangle export
  used by the live renderer.
- `PimientoAR/Content/Python/vtk_plant_renderer.py`: builds and renders the
  3D plant mesh from the current camera pose.
- `PimientoAR/Content/Python/camera_marker_preview.py`: AI-deck stream capture, ArUco
  pose, pose filtering, UDP output, and final image composition.
- `PimientoAR/Content/Python/generate_marker.py`: printable marker generator.
- `PimientoAR/Content/Python/calibrate_camera.py`: checkerboard calibration.
- `run_overlay.sh`: build the FBX mesh data and start the live preview.
- `PimientoAR/Saved/AR/`: generated mesh JSON and exporter executable; ignored
  by Git and recreated by the launcher.

The source asset is the repo-root `high_poly_pimiento_plant.fbx`. The Unreal
project also contains `/Game/Maps/PlantPreview` and the imported static mesh
with simple preview materials. Unreal world units are centimeters; the plant
is approximately 2.026 m tall.

## OptiTrack and ROS direction

Replace the ArUco pose source with the timestamped OptiTrack rigid-body pose.
Define and document the OptiTrack-to-camera/world transform, axis conventions,
units, and timestamp handling. Use that pose to place the camera/render view
relative to the fixed greenhouse geometry. Keep Gazebo as the physics and
control authority; the virtual plant renderer must not command the Crazyflie.

The intended ROS output is a timestamped `sensor_msgs/Image` matching the real
camera dimensions and frame convention, ultimately on
`/crazyflie/camera/image_mixed`. That ROS bridge and timing/latency validation
have not been implemented yet.

## Host notes

- Ubuntu 22.04.5, kernel 6.8, Intel i7-13700HX, 16 GB RAM, NVIDIA RTX 4070
  Laptop GPU.
- NVIDIA driver 595.99.02 was installed and its Secure Boot MOK was enrolled.
- Unreal Engine 5.1.1 is installed at `~/Unreal/UE_5.1.1`.
- The filesystem had about 428 GB free at the initial host check; there is no
  separate `/data` mount.
