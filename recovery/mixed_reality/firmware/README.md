# GAP8 NanoCockpit clock-sync firmware

Last updated: 2026-11-13. The corrected timestamp endpoint was flashed by the
user and subsequently returned valid clock replies and camera images. See
[../CLOCK_SYNC.md](../CLOCK_SYNC.md) for host-side synchronization and limitations.

## Endpoint and important deadlock fix

`clock_sync.c` / `clock_sync.h` add a timestamp-only endpoint on CPX TEST function
`0x0e`, addressed from Wi-Fi host to GAP8. It does not generate flight or inference
commands. Source/destination headers, magic and exact payload length are checked.

All fields below are packed little-endian:

| Packet | Fields | Payload bytes |
| --- | --- | --- |
| Request | `CS01`, uint64 echoed host monotonic-ns token | 12 |
| Response | `CS01`, token, uint32 receive-us, uint32 send-queue-us, uint32 integration-us, uint32 frame-period-us | 28 |

A single persistent reply buffer remains busy until asynchronous TX completion.
New queries while busy are ignored and the host retries. The receive callback
**must return without waiting for TX**: NanoCockpit's SPI loop waits for RX to be
rearmed before it can transmit. The first implementation waited in the callback
and deadlocked. The corrected callback queues TX and returns; its completion
callback releases the buffer. Do not reintroduce `CO_WAIT` in that RX handler.

The host matches echoed tokens, rejects mismatched/out-of-order replies, handles
counter wrap/reboots, and maps GAP timestamps to laptop monotonic time using
measured round trips. `CPX_SPI_BIDIRECTIONAL` must be enabled for host-to-GAP data.
This lowers SPI from 30 MHz one-way to 7.2 MHz duplex in this NanoCockpit version.

## Source and build layout

The source dependency is normally:

```text
~/Documents/Crazyflie/aideck-gap8-examples
```

`prepare_sync_firmware.py` copies its `nanocockpit` source into a separate build
tree, excluding previous builds and the Python client. It adds the endpoint,
registers it after `cpx_init`, adds the C file to the streamer Makefile, and enables
bidirectional SPI. The original source and firmware builds are preserved.

The prepared source preserves other source configuration values. At the working
build these were FULL `HIMAX_FORMAT=0`, 30 FPS configured sensor timing, and
14 ms integration. Full sensor readout is cropped to a 320x320 image. Configured
sensor FPS is not the measured network frame rate.

Build on this laptop with its installed `bitcraze/aideck:3.8.1` Docker SDK:

```bash
cd ~/Documents/CBF_drone
bash recovery/mixed_reality/firmware/build_sync_firmware.sh
```

The script uses `pkexec` for Docker permissions and can display a desktop password
prompt. Passwordless `sudo` and direct Docker access were unavailable in this
session. Building alone does not flash the device. An alternate source root can
be passed as `--source /absolute/path/aideck-gap8-examples`.

Outputs are under `recovery/mixed_reality/PimientoAR/Saved/ClockSync/`:

- `pimiento_clock_sync.img`: copy of the built HyperFlash image.
- `pimiento_clock_sync.sha256`: image integrity check.
- `build_source.txt`: absolute build-tree path used by the flash script.
- `source/` for the current prepared build, or `build-<date>/` for subsequent builds.
- `clock_sync_manifest.json` within the build tree: hashes of modified source files.
- `flash.log`: output from the last flash attempt.

These generated files are ignored by Git. After a clean clone or deletion of
Saved, rebuild them; do not expect the image/build-source path to be present.
The latest corrected image is 58,400 bytes, SHA256:

```text
0aa01bde0d3f3fd294802a78a03a5fbeaa728788c441dee77f25c68da5a0e25a
```

Future rebuilt images may differ; use their freshly generated checksum. The
previous blocking image also had 58,400 bytes, so file size alone cannot identify
the fixed firmware.

## Flash and verify

Connect the powered AI-deck to its JTAG programmer. The script is configured for
an Olimex ARM-USB-TINY-H interface; another programmer requires updating that
OpenOCD configuration. Then:

```bash
cd ~/Documents/CBF_drone
bash recovery/mixed_reality/firmware/flash_sync_firmware.sh
```

The script checks the checksum and verifies that the top-level image matches the
build-tree image before flashing via the SDK. It requires `/dev/serial` and passes
USB devices through Docker. Inspect `flash.log` for completion or errors.

After flashing, disconnect JTAG, **power-cycle the Crazyflie**, reconnect the
laptop to `aideck-nanocockpit`, and run:

```bash
python3 -u recovery/mixed_reality/PimientoAR/Content/Python/sync_diagnostics.py --seconds 20
```

Expect both clocks to lock after warmup and complete camera frames to arrive.
The drone does not need to be inside the capture volume for clock diagnostics.

## Troubleshooting evidence

- A successful TCP connection proves the ESP32 network service is reachable; it
  does not alone prove that GAP8 is transmitting images or replying to queries.
- Passive TCP listening received about 3.4 MB in six seconds during one fault
  investigation. A raw CPX query returned a 28-byte `CS01` reply. This established
  that the corrected firmware was working despite Python reporting zero frames.
- Replacing the Python combined TCP/UDP receiver with the TCP-only transport
  restored clock samples and roughly 8 FPS without another firmware flash.
- On a later freeze, the USB Wi-Fi adapter was disconnected. Reconnecting it
  restored both clocks and images. The reason for the disconnect remains unknown.
- Preserve the flash log and runtime diagnostics before changing firmware again;
  zero host-side samples are not sufficient evidence that the image is wrong.
