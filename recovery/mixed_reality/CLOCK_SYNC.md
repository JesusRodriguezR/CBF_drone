# Automatic camera / OptiTrack clock synchronization

Status: 2026-11-13. Both device clock mappings were observed locked in live
diagnostics after the corrected GAP8 firmware and TCP-only CPX receiver were used.
Start with [README.md](README.md) for normal operation.

## What is synchronized

All timestamps are mapped into the laptop's monotonic clock; the operating
systems' wall clocks are not changed. There are two independently measured maps:

- **Motive to laptop:** NatNet message 0/1 obtains server information and its
  high-resolution clock frequency (10 MHz on this server). Message 12 sends a
  local monotonic token; message 13 echoes that token plus one Motive timestamp.
  This is a Cristian-style round-trip midpoint observation, not a four-timestamp
  NTP exchange. The whole round trip is retained in its uncertainty because the
  server does not return separate receive/send timestamps in this response.
- **GAP8 to laptop:** the custom timestamp-only CPX TEST endpoint exchanges the
  host send token, GAP receive time, GAP send-queue time, and host receive time.
  NTP-style equations estimate offset and remove the measured GAP processing
  interval from the round trip. Queueing after the send timestamp remains in
  the measured transport delay/uncertainty.

For host timestamps h1/h4 and device timestamps d2/d3 in seconds:

```text
remote midpoint = (d2 + d3) / 2
host midpoint   = (h1 + h4) / 2
network RTT     = (h4 - h1) - (d3 - d2)
host time       = affine_offset + rate * remote time
```

The implementation keeps up to 120 seconds / 600 exchanges, prefers the
least-delayed sample in each host-second interval, and rejects observations far
above the minimum RTT. It starts with an offset map, then fits clock rate when
at least six selected buckets span at least ten seconds. Accepted rates are
within +/-2000 ppm of nominal. Startup lock requires at least four observations;
that does not imply a drift estimate is ready yet.

Uncertainty includes half RTT, fit residuals, timestamp precision, and a
conservative 2000 ppm extrapolation allowance. These bounds depend on the stated
clock-rate assumptions and are not a laboratory measurement of absolute accuracy.
They retain the ambiguity caused by asymmetric Wi-Fi paths. Samples older than
5 seconds cannot maintain a lock. Device resets clear the mapping; GAP's 32-bit
microsecond counter wrap is unwrapped rather than mistaken for a reboot.

Defaults in `unreal_scene.json` allow 20 ms per-clock uncertainty and 30 ms combined
uncertainty for pose selection. A high-uncertainty map is withheld rather than
silently replaced with an arrival-time guess. There is no manual `pose_delay_ms`
parameter or [/] adjustment in this implementation.

Algorithm references: [NTPv4 equations](https://www.rfc-editor.org/rfc/rfc5905.html)
and [OptiTrack timestamps/latency](https://docs.optitrack.com/v3.2/developer-tools/natnet-sdk/latency-measurements).

## How camera poses are selected

1. The camera receiver records each frame's GAP `frame_timestamp` (32-bit us).
2. The GAP clock map converts that source event to laptop monotonic time.
3. NatNet frames retain `CameraMidExposureTimestamp`, not just packet arrival
   time. The NatNet clock map makes that timeline comparable to the video event.
4. Select two valid CFbl samples bracketing the target event. Interpolate position
   linearly and orientation with normalized quaternion SLERP. Do not extrapolate
   beyond history or bridge a tracking gap larger than 0.1 s.
5. Rotate the mounting offset with that interpolated body pose, then send the
   resulting camera pose and camera-frame ID to Unreal.
6. Blend only the Unreal response matching that retained camera frame and session.

The receiver keeps up to 6000 mocap frames so delayed camera frames can select
historical poses. Current tracking must also be fresh/valid to display the live
overlay. A lost clock lock, invalid tracking, or missing bracketing pose suppresses
the virtual layer and shows a waiting state.

## Remaining sensor-event timing limitation

NanoCockpit timestamps the completion of camera readout in `camera.c` after its
capture callback. OptiTrack provides the midpoint of exposure. **Clock lock does
not make these different acquisition events identical.** The present mapper uses
the accurately mapped GAP end-of-frame event; an exposure/readout offset remains
to be characterized from sensor timing or a measured trigger/VSYNC signal.

The endpoint reports configured integration and sensor period values (14 ms and
approximately 33.3 ms in the currently prepared firmware). They are diagnostic
configuration values, not a measured readout-to-mid-exposure correction. No
unverified correction is applied. Camera/lens extrinsic errors also remain
independent of clock synchronization.

## Observe synchronization

Close other camera clients, then:

```bash
python3 -u recovery/mixed_reality/PimientoAR/Content/Python/sync_diagnostics.py --seconds 20 --report /tmp/pimiento_clock_diagnostics.json
```

For a Motive-only check:

```bash
python3 -u recovery/mixed_reality/PimientoAR/Content/Python/sync_diagnostics.py --tracking-only --seconds 20
```

Neither diagnostic requires the drone to be inside the capture volume. Valid
CFbl tracking is required only when checking actual overlay registration.

Interpretation:

| Output | Meaning |
| --- | --- |
| `samples: 0` persists | No accepted round-trip responses; inspect connection/protocol/firmware |
| `locked: false` with samples | Warmup, excessive uncertainty, stale responses, or invalid rate fit |
| `generation` increments | Device clock went backwards / reboot detected |
| `uncertainty_ms` | Estimated clock-map uncertainty, not image latency |
| `drift_ppm: 0` initially | Offset-only startup fit; not proof that the oscillator has zero drift |
| `camera_frames` increases | Complete images reached Python; a TCP connection alone does not prove this |
| `natnet_parse_errors` increases | Packet layout/length issue; do not trust guessed tracking data |

The latest Wi-Fi-recovery diagnostic recorded 32 GAP samples at approximately
10.00 ms estimated uncertainty, 36 NatNet samples at approximately 0.41 ms,
67 camera frames in the last emitted report and 75 frames by receiver shutdown.
Steady received rate was around 8 FPS. An earlier 20-second transport test
received 144 frames, and both clock maps locked. These short runs do not establish
long-duration reliability or independently verify exposure-time alignment.

During normal rendering, `Saved/MixedReality/timing.csv` records camera sequence,
raw device timestamp, receive time, mapped EOF time, both clock uncertainty
estimates, selected pose time, availability, position, and quaternion. This file
is overwritten at startup. Copy it with the UE/compositor logs before rerunning
if investigating an incident.

## Firmware and transport dependencies

See [firmware/README.md](firmware/README.md). The custom endpoint needs
`CPX_SPI_BIDIRECTIONAL`; the configured SPI clock becomes 7.2 MHz rather than the
one-way 30 MHz path. That reduces image bandwidth. Do not label hardware frame
counter gaps as Wi-Fi packet loss without separating sensor frames skipped by
the bounded capture/streamer pipeline from actual missing network data.

`cpx_tcp.py` replaces the external client's combined TCP/UDP transport. It
reconstructs packets across arbitrary TCP read boundaries and drains every
complete buffered packet; its five-second receive-silence watchdog reconnects
instead of staying on an idle connection indefinitely. Clock and image packets
share the same TCP connection. Stop other viewers before diagnostics/rendering.
