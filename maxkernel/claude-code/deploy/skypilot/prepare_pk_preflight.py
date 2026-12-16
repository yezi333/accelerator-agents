"""Prepare the eight-case compatibility job; does not submit jobs."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

from pk_compat import apply_repeat_compat

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def digest(path):
  return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(workspace, manifest_path, destination, run_id, *,
            task_name="pk-v1-preflight-8cases-bf16-v6e",
            job_timeout=3600, case_timeout=240, compat_repeat=False):
  if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", run_id):
    raise ValueError("Invalid run ID")
  manifest = json.loads(manifest_path.read_text())
  if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", task_name):
    raise ValueError("Invalid task name")
  if not 0 < case_timeout <= job_timeout:
    raise ValueError("Invalid timeout budget")
  source = workspace / manifest["source_root"]
  for case in manifest["cases"]:
    kinds = ["config", "reference", "implementation"]
    if "registry_file" in case:
      kinds.append("registry")
    for kind in kinds:
      path = (workspace / case[f"{kind}_file"]).resolve()
      if not path.is_relative_to(source.resolve()):
        raise ValueError("Source path outside library snapshot")
      if digest(path) != case[f"{kind}_sha256"]:
        raise ValueError(f"Source changed: {path}")
  destination = destination.resolve()
  destination.mkdir(parents=True, exist_ok=False)
  bundle = destination / "workdir"
  code = bundle / "claude-code"
  deploy = code / "deploy/skypilot"
  deploy.mkdir(parents=True)
  for name in (
    "setup.sh", "prepare_requirements.py", "run_job.py",
    "pk_preflight.py", "pk_adapters.py", "run_pk_preflight.py",
  ):
    shutil.copy2(HERE / name, deploy / name)
  shutil.copy2(ROOT / "requirements.txt", code / "requirements.txt")
  library = bundle / "library"
  library.mkdir()
  ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store")
  for name in ("pallas_kernels", "jax_ops"):
    shutil.copytree(source / name, library / name, ignore=ignore)
  for name in ("pyproject.toml", "README.md"):
    shutil.copy2(source / name, library / name)
  for license_file in source.glob("LICENSE*"):
    shutil.copy2(license_file, library / license_file.name)
  patches = apply_repeat_compat(library, bundle) if compat_repeat else []
  shutil.copy2(manifest_path, bundle / "cases.json")
  shutil.copy2(workspace / manifest["plan"], bundle / "plan.md")
  (bundle / ".skyignore").write_text(".git/\n__pycache__/\n*.pyc\n.DS_Store\n")
  hashes = {
    str(p.relative_to(bundle)): digest(p)
    for p in sorted(bundle.rglob("*")) if p.is_file()
  }
  (bundle / "bundle.json").write_text(json.dumps({
    "kind": "pk_compatibility_preflight", "run_id": run_id,
    "source_commit": manifest["source_commit"], "sha256": hashes,
    "library_patches": patches,
    "library_loading": "source snapshot on PYTHONPATH; compatibility under test",
  }, indent=2) + "\n")
  task = destination / f"{task_name}.yaml"
  task.write_text(
    "resources:\n  accelerators: tpu-v6e-1\n  use_spot: false\n\n"
    f"workdir: {json.dumps(str(bundle))}\n\n"
    f"envs:\n  MAXKERNEL_JOB_TIMEOUT: '{job_timeout}'\n"
    f"  PK_CASE_TIMEOUT: '{case_timeout}'\n\n"
    "run: |\n  set -euo pipefail\n"
    "  python3 -u claude-code/deploy/skypilot/run_pk_preflight.py\n"
  )
  return task


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--workspace", type=Path, required=True)
  parser.add_argument("--manifest", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--run-id", required=True)
  parser.add_argument("--task-name", default="pk-v1-preflight-8cases-bf16-v6e")
  parser.add_argument("--job-timeout", type=int, default=3600)
  parser.add_argument("--case-timeout", type=int, default=240)
  parser.add_argument("--compat-repeat", action="store_true")
  args = parser.parse_args()
  print(prepare(args.workspace.resolve(), args.manifest.resolve(),
                args.output, args.run_id, task_name=args.task_name,
                job_timeout=args.job_timeout, case_timeout=args.case_timeout,
                compat_repeat=args.compat_repeat))
