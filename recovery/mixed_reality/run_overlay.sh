#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
PROJECT_DIR="$SCRIPT_DIR/PimientoAR"
AR_DIR="$PROJECT_DIR/Saved/AR"
mkdir -p "$AR_DIR"

g++ -std=c++17 -O2 "$PROJECT_DIR/Content/Python/export_mesh.cpp" \
    -lassimp -o "$AR_DIR/export_mesh"
"$AR_DIR/export_mesh" "$REPO_DIR/high_poly_pimiento_plant.fbx" > "$AR_DIR/plant_mesh.json"

PYTHONUNBUFFERED=1 python3 "$PROJECT_DIR/Content/Python/camera_marker_preview.py" "$@"
