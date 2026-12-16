#!/bin/bash
set -euo pipefail
# Node-local executable cache; /models is a GCS mount for artifacts, not venvs.
# Reused on the same node only; it retains no TPU allocation.
: "${MAXKERNEL_DEMAND_CACHE_ROOT:?Missing user-scoped runtime cache path}"
demand_digest=$(cat demand-requirements.txt setup_demand.sh | sha256sum | cut -d' ' -f1)
demand_runtime="$MAXKERNEL_DEMAND_CACHE_ROOT/$(uname -m)-$demand_digest"
echo "[setup] node-local runtime: $demand_runtime"
mkdir -p "$demand_runtime"
exec 9>"$demand_runtime/install.lock"
flock 9
if [[ ! -f "$demand_runtime/ready" ]]; then
  python3 -m venv "$demand_runtime/bootstrap"
  "$demand_runtime/bootstrap/bin/python" -m pip install --disable-pip-version-check uv==0.13.12
  export UV_PYTHON_INSTALL_DIR="$demand_runtime/python"
  export UV_CACHE_DIR="$demand_runtime/uv-cache"
  "$demand_runtime/bootstrap/bin/uv" venv --clear --python 3.12 "$demand_runtime/venv"
  "$demand_runtime/bootstrap/bin/uv" pip install --python "$demand_runtime/venv/bin/python" -r demand-requirements.txt
  "$demand_runtime/bootstrap/bin/uv" pip check --python "$demand_runtime/venv/bin/python"
  "$demand_runtime/bootstrap/bin/uv" pip freeze --python "$demand_runtime/venv/bin/python" > "$demand_runtime/dependency-freeze.txt"
  touch "$demand_runtime/ready"
fi
flock -u 9
mkdir -p "${TPU_OUTPUT_DIR:?Missing persistent output directory}"
cp "$demand_runtime/dependency-freeze.txt" "$TPU_OUTPUT_DIR/dependency-freeze.txt"
"$demand_runtime/venv/bin/python" -u demand_worker.py
