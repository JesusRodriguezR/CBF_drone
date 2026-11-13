# Unreal + Crazyflie mixed reality

Last updated: **2026-11-13**. The user confirmed the live system working again
following the USB Wi-Fi reconnection. See [HANDOFF.md](HANDOFF.md) for the latest
session state and next steps, and [CLOCK_SYNC.md](CLOCK_SYNC.md) for timing details.

## Start the working system

From the repository root, close other camera viewers (`plt_viewer`, legacy
previews, and sync diagnostics), then run:

```bash
bash recovery/mixed_reality/run_unreal_mr.sh
```

The laptop needs Ethernet to the OptiTrack switch and Wi-Fi to the AI-deck.
Keep the drone's markers inside the capture volume with **CFbl / streaming ID
26** tracked. Make the five row markers visible at startup or when re-anchoring.
Clock synchronization alone works outside the capture volume; rendering needs a
valid tracked camera pose.

The launcher builds the native Unreal editor module, starts UE 5.1.1, creates
missing plant materials, and opens a separate **Unreal + Crazyflie mixed reality**
window. The editor initially shows the saved one-plant authoring level. Live
row actors are spawned when the bridge receives the anchored scene; the editor's
initial one-plant view is not the camera composite.

| Control | Action |
| --- | --- |
| Q / Escape | Close compositor and its launcher-owned Unreal process |
| Ctrl+C in launcher terminal | Stop the run |
| A | Discard current row anchors and capture them again from visible markers |
| + / - | Increase/decrease physical plant height by 10%, around the plant base |

For example, select a physical height explicitly:

```bash
bash recovery/mixed_reality/run_unreal_mr.sh --plant-height 0.8
```

There are no manual pose-delay controls in the automatic-sync implementation.
Pressing the window close button is not the supported exit path; use Q/Escape.

## Architecture

```text
AI-deck grayscale frame + GAP8 timestamp -----+--> matching camera background
                                            |
GAP8 timestamp exchanges --> GAP8 clock map --+--> timestamped camera pose
Motive timestamp echoes --> NatNet clock map-+          |
OptiTrack exposure-time CFbl pose history ----+          v
Latched marker rows --------------------------------> Unreal Engine
                                                SceneCapture2D + plant meshes
                                                       |
                                               transparent RGBA + frame ID
                                                       |
matching camera background ------------------------> compositor --> display
```

**Unreal renders all virtual geometry and materials.** Python receives data,
converts coordinate conventions, selects the historical camera pose, and blends
Unreal's RGBA render over the matching real frame. It does not render geometry.
No VTK or ArUco tracker participates in this entry point. Rendering is passive:
this pipeline does not command takeoff, motors, or flight control.

The native module listens on localhost UDP `5006`. Its SceneCapture2D uses a
custom projection matrix derived from the image's camera matrix. It publishes
straight-alpha RGBA frames through atomic replacement of
`/tmp/pimiento_unreal/render.rgba`. Each response includes a random session ID and
camera frame ID. The compositor retains the corresponding camera image and drops
unmatched/expired responses, rather than blending a render with newer video.

Synchronous Unreal GPU readback is the current prototype transport. The previous
live render tests measured roughly **47–51 ms median request-to-composite time**;
this excludes video capture/delivery latency and is not a clock-accuracy metric.

## Configuration and coordinates

Settings live in [unreal_scene.json](unreal_scene.json). Override its path using
`PIMIENTO_CONFIG=/absolute/path/config.json`; `UE_ROOT` overrides the engine path
(default `~/Unreal/UE_5.1.1`). The launcher builds incrementally on each start.

| Input | Current setting |
| --- | --- |
| Motive server / selected Motive interface | `169.254.112.181` |
| Laptop Ethernet interface / address | `enp109s0` / `169.254.67.122/16` |
| NatNet multicast / command / data | `239.255.42.99` / UDP `1510` / UDP `1511` |
| Verified NatNet version | `3.1.0.0`, server clock frequency `10,000,000 Hz` |
| Drone rigid body | `CFbl`, streaming ID `26` |
| AI-deck | `aideck.local:5000`, resolves to `192.168.4.1` |
| Laptop AI-deck USB Wi-Fi | `wlx502b73082dfa`, normally `192.168.4.2/24` |
| Separate internet Wi-Fi | `wlp0s20f3`, saved network `Tec` |
| Row 1 last configured IDs | `50641, 50644, 50750` |
| Row 2 last configured IDs | `50713, 50749` |

Addresses and interface names are host-specific. Check them before reusing the
config on another laptop or after network changes. The server's Motive interface
address must not also be assigned to this laptop.

OptiTrack uses metres with **+X left, +Y up, +Z forward** in the reference drone
orientation. Camera optical coordinates are **+X right, +Y down, +Z forward**:
`R_body_from_optical = diag(-1,-1,1)` (180 degrees about Z). This corrects an
earlier conversational statement that incorrectly named the Y axis.

The user-provided camera translation in body coordinates is
`(0, -0.003, +0.025) m`. It rotates with the tracked rigid body. NatNet quaternions
are normalized and interpreted as body-to-world orientation. Conversion to UE is:

```text
UE centimetres = 100 * (OptiTrack Z, -OptiTrack X, OptiTrack Y)
```

Both camera translation and its forward/up axes are converted; the rigid body's
full orientation drives Unreal's camera, including pitch and roll.

## Anchors, scale, assets, and lens

Each row has constant OptiTrack X/Y, taken from its marker group's mean, and runs
parallel to world +Z between the group's minimum and maximum Z. Default physical
plant spacing is **0.6 m**; height is **2.02610064 m**, the source plant height.
Change height with `--plant-height` or +/-; change spacing with `--plant-spacing`.
These are scene dimensions, not calibration corrections. The observed two-row
layout generated five plants with these defaults.

Rows are latched once and remain stationary despite marker jitter or occlusion.
A re-anchors them. `anchors.json` is a record of the current latch, not an
automatically restored scene on next startup. Configured marker IDs are preferred.
If those are missing and exactly five visible free markers form two distinct X
clusters of sizes 2 and 3, the receiver can recover the two rows automatically.
This fallback assumes those five points belong to the crops; additional free
points can prevent anchoring. Free-marker IDs can change after movement/occlusion.
Labeled marker flag bit 0 means **occluded**, whereas rigid-body bit 0 means
**tracking valid**; they must not be interpreted identically.

The reusable source is repo-root `high_poly_pimiento_plant.fbx`. Unreal uses
`/Game/Pimiento/SM_HighPolyPimientoPlant`. The native renderer uses the imported
mesh bounds to normalize the requested height and correct the offset mesh pivot.
Plants stand along Unreal +Z / OptiTrack +Y. The complete rows FBX remains an
available asset, but this prototype places instances of the single plant.

Persistent lit materials are authored under `/Game/MixedReality/Materials` by
`prepare_unreal_materials.py`, using [the material recreation notes](../../Unreal_Material_Recreation.md).
Leaves use two-sided foliage and procedural color variation; stems and fruit use
lit materials with separate colors/roughness. Existing material assets are kept
so they can be refined in Unreal. These are reconstructed materials, not the
original Blender procedural graph or a textured full greenhouse.

The sensor readout is up to 324x324; **NanoCockpit FULL mode crops it to 320x320**,
which is the measured live image size. The nominal 87-degree horizontal/vertical
FOV comes from the [Bitcraze monochrome module datasheet](https://www.bitcraze.io/documentation/hardware/ai_deck_mono_camera/ai_deck_mono_camera-datasheet.pdf).
It supplies a starting pinhole estimate, not a per-device intrinsic calibration;
applying that nominal FOV to the cropped image also leaves a small approximation.
A supplied `--calibration` YAML must contain `camera_matrix`,
`distortion_coefficients`, `image_width`, and `image_height` matching the actual
stream. Video is undistorted before compositing. Lens calibration and exact
mounting extrinsics remain work for physical registration.

## Synchronization and diagnostics

Automatic synchronization replaces the old manual offset experiment. See
[CLOCK_SYNC.md](CLOCK_SYNC.md) and [firmware/README.md](firmware/README.md).
Run diagnostics with Unreal and other viewers closed:

```bash
python3 -u recovery/mixed_reality/PimientoAR/Content/Python/sync_diagnostics.py --seconds 20
```

Allow warmup. Expect `locked: true`, increasing sample counts for **both** clocks,
nonzero `camera_frames`, and no camera error. A lock may be withheld when the
measured uncertainty is too large. The 2026-11-13 receiver fix restored about
**8 FPS** at 320x320. The latest recovery check locked both clocks, with about
**0.41 ms NatNet** and **10 ms GAP8** estimated uncertainty. These estimates are
not independently measured ground-truth errors and do not include sensor event
placement uncertainty.

Camera freshness uses a separate **5 s** timeout from the **0.25 s** tracking
freshness tolerance. Keep the last matched camera/render pair visible between
images. Stale/invalid tracking or an unlocked clock suppresses the overlay.
The TCP-only transport drains all complete packets from each read, handles
fragmentation/coalescing, and reconnects after 5 s without incoming CPX bytes.
That watchdog detects total receive silence; clock traffic alone does not prove
that new images are arriving. Reconnecting the laptop cannot reset a hung GAP8.

## Recovery and known failures

- **Frozen image / waiting for camera:** check `nmcli device status` and
  `getent ahostsv4 aideck.local`. On the last failure the USB Wi-Fi disconnected;
  reconnecting restored video and both locks without reflashing:

  ```bash
  nmcli --wait 15 connection up aideck-nanocockpit ifname wlx502b73082dfa
  ```

  Why that Wi-Fi drop happened is unknown. If it recurs, collect kernel and
  NetworkManager logs around the failure before declaring a firmware fault.
- **Only one plant in editor:** the saved preview level has one authoring plant;
  inspect the separate composite and Unreal's `Rendered frame ... N plants` log.
- **Immediate exit:** a Linux OpenCV window visibility-property check caused
  premature shutdown and was removed. Use Q/Escape. The launcher now records
  compositor stderr as well as stdout.
- **`rg: command not found`:** fixed; runtime readiness checks now use `grep`.
- **Both clocks initially false:** expected during warmup. `samples: 0` persisting
  indicates absent/unaccepted replies, not simply a large timing error.
- **Camera data exists on the wire but Python reports zero frames/samples:**
  the prior combined TCP/UDP client receiver failed in this setup; `cpx_tcp.py`
  replaces that transport while retaining NanoCockpit metadata/frame decoding.
- **GAP8 stops after a sync request:** the first endpoint incorrectly waited for
  TX completion inside an RX callback. Corrected firmware queues the reply,
  returns to rearm RX, and releases its reply buffer only after asynchronous TX.
  Do not restore the original blocking endpoint.

## Logs, tests, and file ownership

| Path | Purpose |
| --- | --- |
| `PimientoAR/Saved/MixedReality/unreal.log` | Native module startup/render counts and UE errors |
| `PimientoAR/Saved/MixedReality/compositor.log` | Python startup, clock/stream output, errors, final statistics |
| `PimientoAR/Saved/MixedReality/timing.csv` | Frame timestamp, clock uncertainty, selected target/pose |
| `PimientoAR/Saved/MixedReality/anchors.json` | Latched rows for inspection |
| `PimientoAR/Saved/ClockSync/flash.log` | Latest firmware flash output |
| `/tmp/pimiento_clock_diagnostics.json` | Latest saved diagnostic report, if requested; temporary |
| `PimientoAR/Source/PimientoAR/PimientoAR.cpp` | Native Unreal camera, row actors, alpha render/readback |
| `PimientoAR/Content/Python/clock_sync.py` | Clock exchanges, offset/drift estimation and uncertainty |
| `PimientoAR/Content/Python/optitrack_scene.py` | NatNet parsing, exposure-time pose interpolation, anchors |
| `PimientoAR/Content/Python/cpx_tcp.py` | Reliable TCP-only CPX packet transport and receive watchdog |
| `PimientoAR/Content/Python/unreal_compositor.py` | Matched video/render composition and UI |

Logs are overwritten on a new run; copy them before restarting when investigating
an incident. `Saved/`, `Binaries/`, `Intermediate/`, caches, firmware build images,
and temporary render files are generated/ignored and must be rebuilt after a
clean checkout. Firmware sources and build/flash instructions live in `firmware/`.
The external NanoCockpit source/package remains a dependency under
`~/Documents/Crazyflie/aideck-gap8-examples`.

Run the relevant tests and an explicitly synthetic Unreal demonstration:

```bash
python3 -m unittest discover -s recovery/mixed_reality/tests -v
bash recovery/mixed_reality/run_unreal_mr.sh --demo --plant-height 1.0
```

The latest software test run passed **14 tests** covering coordinate conversion,
mount rotation, marker visibility, latched rows, alpha blending, clock offset/drift,
uncertainty, wrap/reboot, exposure-time pose selection, and TCP packet framing.
Synthetic checks verify the render bridge; they are not real-scene calibration.

## Remaining work

1. Measure actual camera intrinsics/distortion at 320x320 and refine camera-to-CFbl
   rotation/translation; verify plant roots against physical reference points.
2. Characterize end-of-readout versus exposure-midpoint timing (see clock notes).
3. Investigate recurring Wi-Fi drops and quantify image age, frame ID gaps, and
   throughput under sustained motion. Hardware-frame counter gaps are not by
   themselves proof of Wi-Fi packet loss.
4. Confirm desired plant height/spacing and lighting; improve GPU readback if
   necessary. Real-object occlusion and floor shadow catching are not implemented.
5. Add timestamped ROS `/crazyflie/camera/image_mixed` and Gazebo mirroring when
   registration is reliable. The mixed-reality prototype currently bypasses ROS.

The earlier ArUco and VTK paths are documented in
[LEGACY_PROTOTYPES.md](LEGACY_PROTOTYPES.md). They are retained for reference and
are not the active renderer.
