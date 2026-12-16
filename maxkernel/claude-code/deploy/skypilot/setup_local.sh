#!/bin/bash
# Install a workspace-local CPU runtime and the verified native Codex CLI.
set -euo pipefail
local_root=$(cd "$(dirname "$0")/../.." && pwd)
local_runtime="$local_root/workspace/.local-demand"
mkdir -p "$local_runtime"
python3 -m venv "$local_runtime/bootstrap"
"$local_runtime/bootstrap/bin/python" -m pip install uv==0.13.12
export UV_PYTHON_INSTALL_DIR="$local_runtime/python"
"$local_runtime/bootstrap/bin/uv" venv --python 3.12 --allow-existing "$local_runtime/venv"
"$local_runtime/bootstrap/bin/uv" pip install --python "$local_runtime/venv/bin/python" \
  -r "$local_root/deploy/skypilot/local-requirements.txt"
"$local_runtime/bootstrap/bin/uv" pip check --python "$local_runtime/venv/bin/python"
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) local_node_platform=darwin-arm64 ;;
  Darwin-x86_64) local_node_platform=darwin-x64 ;;
  Linux-x86_64) local_node_platform=linux-x64 ;;
  Linux-aarch64) local_node_platform=linux-arm64 ;;
  *) echo 'Unsupported local platform' >&2; exit 1 ;;
esac
local_node_name="node-v22.14.0-$local_node_platform"
"$local_runtime/venv/bin/python" - "$local_runtime" "$local_node_name" <<'PY'
import hashlib
import pathlib
import sys
import tarfile
import urllib.request
runtime, name = pathlib.Path(sys.argv[1]), sys.argv[2]
url = 'https://nodejs.org/dist/v22.14.0/'
with urllib.request.urlopen(url + 'SHASUMS256.txt', timeout=60) as response:
    digests = {line.split()[1]: line.split()[0] for line in response.read().decode().splitlines()}
archive = runtime / (name + '.tar.gz')
with urllib.request.urlopen(url + archive.name, timeout=120) as response:
    archive.write_bytes(response.read())
assert hashlib.sha256(archive.read_bytes()).hexdigest() == digests[archive.name], 'Node checksum mismatch'
with tarfile.open(archive) as source:
    source.extractall(runtime, filter='data')
PY
export PATH="$local_runtime/$local_node_name/bin:$PATH"
npm install --prefix "$local_runtime/cli" --no-audit --no-fund @openai/codex@0.171.0-alpha.13
"$local_runtime/cli/node_modules/.bin/codex" --version
"$local_runtime/bootstrap/bin/uv" pip freeze --python "$local_runtime/venv/bin/python" > "$local_runtime/dependency-freeze.txt"
echo "Local runtime ready: $local_runtime"
