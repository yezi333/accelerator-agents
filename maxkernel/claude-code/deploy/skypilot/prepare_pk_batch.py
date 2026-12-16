"""Package hotspot tuning workloads in one TPU allocation."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

from prepare_pk_tuning import NAMES, prepare

HERE = Path(__file__).resolve().parent


def prepare_batch(workspace, destination, batch_id):
  if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,55}", batch_id):
    raise ValueError("Batch ID must be 1–56 letters, digits, hyphens or underscores")
  destination = destination.resolve()
  destination.mkdir(parents=True, exist_ok=False)
  bundle = destination / "workdir"
  driver = bundle / "driver"
  driver.mkdir(parents=True)
  for name in ("run_pk_batch.py", "run_job.py"):
    shutil.copy2(HERE / name, driver / name)
  cases = []
  for config in NAMES:
    run_id = f"{batch_id}-{config}"
    folder = bundle / "cases" / config
    task = prepare(workspace, folder, config, run_id, iterations=5)
    task.unlink()  # Only the batch task is submitted to the scheduler.
    cases.append({"config": config, "run_id": run_id, "iterations": 5,
                  "timeout_seconds": 43200,
                  "code": str((folder / "workdir/claude-code").relative_to(bundle))})
  (bundle / ".skyignore").write_text(".git/\n__pycache__/\n*.pyc\n.DS_Store\n")
  hashes = {str(p.relative_to(bundle)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(bundle.rglob("*")) if p.is_file()}
  # One hour setup, twelve hours per case, ten minutes per-case archive margin,
  # and an additional hour for staging/cleanup. Round up to whole hours.
  budget = ((3600 + len(cases) * (43200 + 600) + 3600 + 3599) // 3600) * 3600
  (bundle / "batch.json").write_text(json.dumps({
    "batch_id": batch_id, "kind": "pk_agent_batch", "cases": cases,
    "sha256": hashes, "shared_setup_timeout_seconds": 3600,
    "timeout_seconds": budget,
  }, indent=2) + "\n")
  task = destination / f"pk-v2-flash-gqa-mla-kda-muon-{len(cases)}kernels-5iter.yaml"
  task.write_text(
    "resources:\n  accelerators: tpu-v6e-1\n  use_spot: false\n\n"
    f"workdir: {json.dumps(str(bundle))}\n\n"
    "envs:\n"
    "  OPENAI_BASE_URL: https://agent.infiscale-tech.com/v1\n"
    "  MAXKERNEL_MODEL: gpt-5.6-sol\n"
    "  MAXKERNEL_REASONING_EFFORT: high\n"
    "  MAXKERNEL_API_TIMEOUT: '360'\n"
    "  MAXKERNEL_API_MAX_RETRIES: '2'\n"
    f"  MAXKERNEL_JOB_TIMEOUT: '{budget}'\n\n"
    "run: |\n  set -euo pipefail\n  python3 -u driver/run_pk_batch.py\n"
  )
  return task


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--workspace", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--batch-id", required=True)
  args = parser.parse_args()
  print(prepare_batch(args.workspace.resolve(), args.output, args.batch_id))
