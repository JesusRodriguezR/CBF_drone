#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SAVED="$(cd -- "$HERE/../PimientoAR" && pwd)/Saved/ClockSync"
test -f "$SAVED/build_source.txt" || { echo 'Build the clock-sync firmware first.' >&2; exit 1; }
read -r BUILD_SOURCE < "$SAVED/build_source.txt"
case "$BUILD_SOURCE" in "$SAVED/"*) ;; *) echo 'Unexpected firmware build directory.' >&2; exit 1;; esac
(cd "$SAVED" && sha256sum --check pimiento_clock_sync.sha256)
IMAGE="$BUILD_SOURCE/nanocockpit/examples/streamer/BUILD/GAP8_V2/GCC_RISCV/target.board.devices.flash.img"
cmp "$IMAGE" "$SAVED/pimiento_clock_sync.img"
test -d /dev/serial || { echo 'Connect the powered AI-deck to its JTAG programmer first.' >&2; exit 1; }
pkexec /usr/bin/docker run --rm -v "$BUILD_SOURCE:/module/data" \
    -e GAPY_OPENOCD_CABLE=interface/ftdi/olimex-arm-usb-tiny-h.cfg \
    --device-cgroup-rule='c 189:* rmw' --device-cgroup-rule='c 188:* rmw' \
    -v /dev/bus:/dev/bus:ro -v /dev/serial:/dev/serial:ro \
    bitcraze/aideck:3.8.1 /bin/bash -c \
    'source /gap_sdk/configs/ai_deck.sh; cd /module/data/nanocockpit/examples/streamer; make flash' 2>&1 | tee "$SAVED/flash.log"
echo 'Disconnect JTAG, power-cycle the Crazyflie, then run sync_diagnostics.py.'
