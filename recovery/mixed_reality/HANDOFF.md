# Mixed-reality handoff — 2026-11-13

## Resume here

The user confirmed the Unreal/real-camera mixed-reality setup working again.
The active entry point is:

```bash
cd ~/Documents/CBF_drone
bash recovery/mixed_reality/run_unreal_mr.sh
```

Use [README.md](README.md) for operation, [CLOCK_SYNC.md](CLOCK_SYNC.md) for timing,
and [firmware/README.md](firmware/README.md) for build/flash/recovery.
Earlier ArUco/VTK viewers are historical and should not be substituted for Unreal.

## Accepted architecture and current state

- Unreal renders virtual plants, using its camera driven by the full OptiTrack
  CFbl pose. Python receives real camera/tracking data and composites Unreal RGBA
  over the matching camera frame. This fulfills the user's requested architecture.
- CFbl streaming ID is 26. The nominal camera axes relative to its reference body
  are optical right=-X, down=-Y, forward=+Z. Camera mount offset is
  `(0,-0.003,+0.025) m`, provided approximately by the user.
- The crop rows are parallel to world OptiTrack +Z, placed from five point anchors
  in a 3+2 grouping. Markers may get new IDs; configured IDs plus a constrained
  five-free-marker clustering fallback are supported. Rows latch once; A resets.
- Default source plant height is 2.0261 m and spacing is 0.6 m. No final physical
  target height was supplied by the user. Do not silently treat changing model
  scale as a camera calibration. +/- and `--plant-height` are available.
- Camera images are 320x320 from NanoCockpit FULL mode. Nominal lens FOV is 87
  degrees each direction; per-device lens/extrinsic calibration is still pending.
- Automatic clock mapping is implemented for both Motive and GAP8. Manual delay
  tuning was explicitly rejected by the user and removed. Do not restore it as
  the normal synchronization solution.
- Clock lock maps timestamps, but GAP currently timestamps end-of-camera-readout
  while NatNet provides exposure midpoint. That event offset remains unresolved;
  clock lock alone does not prove exact image-exposure/pose alignment.
- The prototype does not yet publish ROS mixed images, mirror the live pose in
  Gazebo, handle real-object occlusion, or catch shadows on the real floor.

## Verified results and incident history

1. Unreal native C++ bridge built with installed UE 5.1.1 and its bundled compiler.
   Synthetic scenes proved transparent plant rendering and frame-ID matching.
   Live tests returned roughly 47–51 ms median Unreal request/composite time.
2. The saved authoring map contains one plant; live requests spawn the actual rows
   (five plants for the observed anchor spans/default spacing). Seeing one plant
   in the initial editor viewport does not describe the camera composite.
3. Early problems fixed: missing `rg` dependency (launcher now uses `grep`),
   unreliable OpenCV window-visibility check (use Q/Escape), and 0.25 s camera
   freshness causing plants to disappear between slow frames (camera timeout 5 s).
4. Initial GAP sync firmware deadlocked by waiting for TX in the receive callback.
   Corrected firmware queues the reply without waiting and releases the buffer
   on TX completion. User flashed the corrected image; raw CPX tests verified it.
5. Python initially reported zero GAP samples and zero camera images despite
   traffic on the wire. A TCP-only CPX transport replaced the external client's
   combined TCP/UDP receive path, restoring about 8 FPS and clock lock. Fourteen
   software tests passed, including packet fragmentation/coalescing and clock math.
6. Last freeze: USB Wi-Fi `wlx502b73082dfa` had disconnected, while OptiTrack
   Ethernet remained connected. Reconnecting the saved `aideck-nanocockpit`
   profile restored camera frames and both locks; user confirmed it working.
   Why Wi-Fi disconnected is unknown. A 5 s CPX receive-silence reconnect watchdog
   was added. Do not claim that the underlying USB/Wi-Fi issue is solved.

Latest recorded recovery check: approximately 8 FPS, both clocks locked, NatNet
estimated uncertainty 0.41 ms and GAP8 about 10 ms. These are estimates from short
runs, not independently measured synchronization error or long-duration proof.

## Host, network, and hardware prerequisites

- Engine: `~/Unreal/UE_5.1.1`; project: `recovery/mixed_reality/PimientoAR`.
- Camera dependency: `~/Documents/Crazyflie/aideck-gap8-examples/nanocockpit/client/aideck_cpx_streamer`.
- Ethernet: `enp109s0`, laptop `169.254.67.122/16`, server `169.254.112.181`.
- NatNet: multicast `239.255.42.99`, command 1510, data 1511, verified v3.1.
- AI-deck: `aideck.local` / `192.168.4.1`, TCP 5000; USB Wi-Fi normally `192.168.4.2`.
- Internet Wi-Fi: internal `wlp0s20f3`, saved profile `Tec`; keep it separate.
- Clock diagnostics do not require the drone inside the capture volume. Rendering
  requires tracked/valid CFbl, and anchors must be visible while latching them.
- Close other camera clients before using the compositor or diagnostics.

If camera reception stops:

```bash
nmcli device status
getent ahostsv4 aideck.local
nmcli --wait 15 connection up aideck-nanocockpit ifname wlx502b73082dfa
python3 -u recovery/mixed_reality/PimientoAR/Content/Python/sync_diagnostics.py --seconds 20
```

Preserve logs before restarting: `PimientoAR/Saved/MixedReality/{unreal.log,
compositor.log,timing.csv,anchors.json}`. They are overwritten. Investigate kernel
and NetworkManager logs around future disconnects to separate USB resets, radio
loss, and driver faults. Reflashing is not the first step for every zero-sample
report; inspect network reachability and actual received traffic first.

## Firmware state and rebuild

The fixed firmware sources are in `firmware/clock_sync.c` and `.h`; the source
preparer copies the external NanoCockpit tree and adds the endpoint safely in a
separate build tree. CPX bidirectional mode is enabled (7.2 MHz SPI), reducing
image bandwidth relative to the original 30 MHz one-way mode.

The prepared/flashed image under ignored `PimientoAR/Saved/ClockSync` is 58,400
bytes, SHA256 `0aa01bde0d3f3fd294802a78a03a5fbeaa728788c441dee77f25c68da5a0e25a`.
A clean checkout does not include this generated image or build tree. Rebuild with
`bash recovery/mixed_reality/firmware/build_sync_firmware.sh` if missing. Flashing
requires a powered AI-deck/JTAG connection; see the firmware guide. After flashing,
disconnect JTAG, power-cycle, reconnect Wi-Fi, and verify both clocks.

## Next technical work

1. Capture a sustained run with timing/pose logs while moving the drone slowly;
   assess clock uncertainty, tracking gaps, frame age, and root registration.
2. Characterize sensor readout versus exposure midpoint from sensor timing or a
   measured synchronization signal. Do not guess or hide this inside model scale.
3. Calibrate actual 320x320 lens intrinsics/distortion, then refine rigid-body to
   camera translation/rotation. Confirm the desired plant height and row spacing.
4. Investigate Wi-Fi disconnects if they recur; collect timestamped OS logs.
   Hardware frame-ID gaps can reflect skipped sensor frames as well as transport
   issues; they are not a direct measurement of Wi-Fi packet loss.
5. Add ROS `/crazyflie/camera/image_mixed` and Gazebo pose mirroring after the
   registration is sufficiently reliable.

## Repository state

The earlier camera-overlay prototype was commit `6e1666f`. The Unreal bridge,
sync/firmware source, transport fixes, and these docs are included together in
the subsequent mixed-reality implementation commit. Generated Unreal binaries
and firmware build artifacts remain ignored and require rebuilding on a clean
checkout. An earlier push encountered expired GitHub authentication; check the
actual branch/remote state when resuming. Preserve unrelated existing edits, including
`Unreal_Material_Recreation.md` and the recovery/ROS launcher files.
