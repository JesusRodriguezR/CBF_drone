#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_ROOT="${UE_ROOT:-$HOME/Unreal/UE_5.1.1}"
CONFIG="${PIMIENTO_CONFIG:-$SCRIPT_DIR/unreal_scene.json}"
LOG_DIR="$SCRIPT_DIR/PimientoAR/Saved/MixedReality"
mkdir -p "$LOG_DIR"
# Hold this lock until both child processes have exited.
exec 9>"$LOG_DIR/launcher.lock"
flock -n 9 || { echo 'This Unreal MR launcher is already running.' >&2; exit 1; }
bash "$SCRIPT_DIR/build_unreal_bridge.sh"
mapfile -t BRIDGE_SETTINGS < <(python3 -c 'import json,sys; c=json.load(open(sys.argv[1]))["unreal"]; print(c["port"]); print(c["output"])' "$CONFIG")
"$ENGINE_ROOT/Engine/Binaries/Linux/UnrealEditor" "$SCRIPT_DIR/PimientoAR/PimientoAR.uproject" \
    -PimientoBridge "-PimientoPort=${BRIDGE_SETTINGS[0]}" "-PimientoOutput=${BRIDGE_SETTINGS[1]}" \
    -unattended -nosplash -NoSound -NoLiveCoding \
    '-ExecCmds=t.IdleWhenNotForeground 0,Slate.bAllowThrottling 0,t.MaxFPS 30' \
    >"$LOG_DIR/unreal.log" 2>&1 &
ENGINE_PID=$!
cleanup() { kill "$ENGINE_PID" 2>/dev/null || true; wait "$ENGINE_PID" 2>/dev/null || true; }
trap cleanup EXIT
trap 'exit 130' INT TERM
echo "Starting Unreal renderer; log: $LOG_DIR/unreal.log"
for ((attempt=0; attempt<180; attempt++)); do
    if grep -q 'LogPimientoBridge:.*Listening on' "$LOG_DIR/unreal.log"; then break; fi
    if ! kill -0 "$ENGINE_PID" 2>/dev/null; then
        tail -n 40 "$LOG_DIR/unreal.log" >&2
        exit 1
    fi
    sleep 0.5
done
if ! grep -q 'LogPimientoBridge:.*Listening on' "$LOG_DIR/unreal.log"; then
    echo 'Unreal did not start the render bridge within 90 seconds. Inspect the log above.' >&2
    exit 1
fi
echo 'Unreal renderer ready. Opening the separate Unreal + Crazyflie mixed reality window...'
python3 -u "$SCRIPT_DIR/PimientoAR/Content/Python/unreal_compositor.py" --config "$CONFIG" "$@" 2>&1 | tee "$LOG_DIR/compositor.log"
