"""Keep one TPU allocation for serial, isolated multi-kernel optimization."""

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from run_job import command, save, verified_source, without_key


def run_cases(bundle, manifest, output, env, remaining):
  """Archive each case before starting the next; retain failures in the batch status."""
  results = []
  for case in manifest["cases"]:
    case_output = output / case["config"]
    case_output.mkdir(parents=True, exist_ok=True)
    case_env = dict(env, TPU_OUTPUT_DIR=str(case_output),
                    MAXKERNEL_JOB_TIMEOUT=str(case["timeout_seconds"]))
    code = bundle / case["code"]
    started = time.monotonic()
    status = {"config": case["config"], "run_id": case["run_id"], "status": "running"}
    save(output / "summary.json", {"status": "running", "cases": results + [status]})
    try:
      # Child has its own deadline and cleanup; allow an additional archive margin.
      command([sys.executable, code / "deploy/skypilot/run_job.py"],
              code.parent, case_env, case_output / "driver.log",
              min(case["timeout_seconds"] + 600, remaining()))
      exit_code = 0
    except subprocess.CalledProcessError as exc:
      exit_code = exc.returncode
    except subprocess.TimeoutExpired:
      exit_code = 124
    status.update(exit_code=exit_code, elapsed_seconds=round(time.monotonic() - started, 1))
    report = case_output / "summary.json"
    if report.is_file():
      status["result"] = json.loads(report.read_text())
    status["status"] = "completed" if exit_code == 0 else "failed"
    results.append(status)
    save(output / "summary.json", {"status": "running", "cases": results})
  return results


def main():
  bundle = Path(__file__).resolve().parents[1]
  output = Path(os.environ["TPU_OUTPUT_DIR"])
  output.mkdir(parents=True, exist_ok=True)
  manifest = json.loads((bundle / "batch.json").read_text())
  summary = {"batch_id": manifest["batch_id"], "status": "starting", "cases": []}
  started = time.monotonic()
  budget = int(os.environ.get("MAXKERNEL_JOB_TIMEOUT", str(manifest.get("timeout_seconds", 93600))))

  def remaining():
    value = budget - (time.monotonic() - started)
    if value <= 0:
      raise TimeoutError("Batch time budget exhausted")
    return value

  def interrupted(signum, frame):
    raise KeyboardInterrupt

  signal.signal(signal.SIGTERM, interrupted)
  code = 1
  try:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", manifest["batch_id"]):
      raise ValueError("Invalid batch ID")
    if not os.environ.get("OPENAI_API_KEY"):
      raise ValueError("Submit with --secret OPENAI_API_KEY")
    verified_source(bundle, manifest)
    # Install once in a batch-owned directory; children use it sequentially.
    base = Path("/tmp/maxkernel-skypilot") / manifest["batch_id"]
    base.mkdir(parents=True, exist_ok=False)
    root = base / "setup-source"
    first_code = bundle / manifest["cases"][0]["code"]
    shutil.copytree(first_code, root)
    runtime = base / "runtime"
    summary["status"] = "installing"
    save(output / "summary.json", summary)
    command(["bash", root / "deploy/skypilot/setup.sh", runtime, root], root,
            without_key(os.environ), output / "setup.log", min(3600, remaining()))
    shutil.copy2(root / "dependency-freeze.txt", runtime / "dependency-freeze.txt")
    shutil.copy2(root / "dependency-freeze.txt", output / "dependency-freeze.txt")
    save(runtime / "ready.json", {
      "requirements_sha256": hashlib.sha256((root / "requirements.txt").read_bytes()).hexdigest()
    })
    env = dict(os.environ, MAXKERNEL_SHARED_RUNTIME=str(runtime))
    summary["cases"] = run_cases(bundle, manifest, output, env, remaining)
    code = 0 if all(c["exit_code"] == 0 for c in summary["cases"]) else 1
    summary["status"] = "completed" if code == 0 else "completed_with_failures"
  except (Exception, KeyboardInterrupt) as exc:
    # Preserve already published per-case results even on scheduler interruption.
    progress = output / "summary.json"
    if progress.exists():
      summary["cases"] = json.loads(progress.read_text()).get("cases", [])
    code = 130 if isinstance(exc, KeyboardInterrupt) else 1
    summary.update(status="interrupted" if code == 130 else "failed",
                   error=str(exc).replace(os.environ.get("OPENAI_API_KEY", "\0"), "[REDACTED]"))
  finally:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    summary.update(exit_code=code, elapsed_seconds=round(time.monotonic() - started, 1))
    save(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
  return code


if __name__ == "__main__":
  sys.exit(main())
