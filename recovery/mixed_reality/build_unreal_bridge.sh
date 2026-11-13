#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_ROOT="${UE_ROOT:-$HOME/Unreal/UE_5.1.1}"
exec bash "$ENGINE_ROOT/Engine/Build/BatchFiles/Linux/Build.sh" \
    PimientoAREditor Linux Development \
    "-Project=$SCRIPT_DIR/PimientoAR/PimientoAR.uproject" -NoHotReload -MaxParallelActions=2
