#!/usr/bin/env bash
# All installations stay inside this experiment's runtime directory.
set -euo pipefail
runtime="$1"
root="$2"
mkdir -p "$runtime"
# The upload deliberately omits the developer's .git; Codex exec needs a repo.
git -C "$root" init --quiet
python3 -m venv "$runtime/bootstrap"
"$runtime/bootstrap/bin/python" -m pip install --disable-pip-version-check uv==0.13.12
uv_bin="$runtime/bootstrap/bin/uv"
export UV_PYTHON_INSTALL_DIR="$runtime/python"
"$uv_bin" venv --python 3.12 "$runtime/venv"
# uv's first-index policy otherwise resolves unrelated packages (e.g. requests)
# from the CPU wheel mirror. Route only PyTorch packages to that mirror.
python3 "$root/deploy/skypilot/prepare_requirements.py" \
  "$root/requirements.txt" "$runtime/requirements.txt"
"$uv_bin" pip install --python "$runtime/venv/bin/python" \
  --torch-backend cpu -r "$runtime/requirements.txt"
"$uv_bin" pip check --python "$runtime/venv/bin/python"

if [[ "${3:-}" == "--python-only" ]]; then
  "$uv_bin" pip freeze --python "$runtime/venv/bin/python" > "$root/dependency-freeze.txt"
  exit 0
fi

# Official Node distribution; verify its published digest before extracting.
case "$(uname -m)" in
  x86_64) node_arch=x64 ;;
  aarch64|arm64) node_arch=arm64 ;;
  *) echo 'Unsupported Linux architecture' >&2; exit 1 ;;
esac
node_version=v22.14.0
node_archive="node-$node_version-linux-$node_arch.tar.gz"
export MAXKERNEL_NODE_ARCHIVE="$node_archive"
export MAXKERNEL_NODE_VERSION="$node_version"
"$runtime/venv/bin/python" - "$runtime" <<'PY'
import hashlib, os, pathlib, sys, tarfile, urllib.request
runtime = pathlib.Path(sys.argv[1])
name = os.environ['MAXKERNEL_NODE_ARCHIVE']
url = 'https://nodejs.org/dist/' + os.environ['MAXKERNEL_NODE_VERSION'] + '/'
with urllib.request.urlopen(url + 'SHASUMS256.txt', timeout=60) as response:
    digests = dict((line.split()[1], line.split()[0]) for line in response.read().decode().splitlines())
archive = runtime / name
urllib.request.urlretrieve(url + name, archive)
assert hashlib.sha256(archive.read_bytes()).hexdigest() == digests[name], 'Node checksum mismatch'
with tarfile.open(archive) as source:
    source.extractall(runtime, filter='data')
PY
export PATH="$runtime/node-$node_version-linux-$node_arch/bin:$PATH"
npm install --prefix "$runtime/cli" --no-audit --no-fund @openai/codex@0.171.0-alpha.13
"$runtime/cli/node_modules/.bin/codex" --version
"$uv_bin" pip freeze --python "$runtime/venv/bin/python" > "$root/dependency-freeze.txt"
