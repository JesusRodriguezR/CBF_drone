#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SAVED="$(cd -- "$HERE/../PimientoAR" && pwd)/Saved/ClockSync"
BUILD_SOURCE="$SAVED/build-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$SAVED"
python3 "$HERE/prepare_sync_firmware.py" --destination "$BUILD_SOURCE" "$@"
pkexec /usr/bin/docker run --rm -v "$BUILD_SOURCE:/module/data" bitcraze/aideck:3.8.1 \
    /bin/bash -c 'source /gap_sdk/configs/ai_deck.sh; cd /module/data/nanocockpit/examples/streamer; make build image'
IMAGE="$BUILD_SOURCE/nanocockpit/examples/streamer/BUILD/GAP8_V2/GCC_RISCV/target.board.devices.flash.img"
cp "$IMAGE" "$SAVED/pimiento_clock_sync.img"
(cd "$SAVED" && sha256sum pimiento_clock_sync.img > pimiento_clock_sync.sha256)
printf '%s\n' "$BUILD_SOURCE" > "$SAVED/build_source.txt"
echo "Built clock-sync image: $SAVED/pimiento_clock_sync.img"
