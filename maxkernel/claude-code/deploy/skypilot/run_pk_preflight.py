"""Run serial library compatibility checks on the shared TPU worker."""

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path

from pk_preflight import save
from run_job import command, verified_source, without_key


def pack(source, destination):
  temporary = destination.with_suffix(destination.suffix + ".tmp")
  with tarfile.open(temporary, "w:gz") as archive:
    archive.add(source, arcname=source.name)
  temporary.replace(destination)
  digest = hashlib.sha256(destination.read_bytes()).hexdigest()
  destination.with_suffix(destination.suffix + ".sha256").write_text(
    f"{digest}  {destination.name}\n"
  )


def case_result(directory, case, error=None):
  path = directory / "result.json"
  result = json.loads(path.read_text()) if path.exists() else {
    "config": case["config"], "case_id": case["case_id"], "stage": "startup",
  }
  if error is not None:
    result["status"] = "timeout" if isinstance(error, subprocess.TimeoutExpired) else "failed"
    result.setdefault("error", f"{type(error).__name__}: {error}")
  elif result.get("status") != "eligible":
    result["status"] = "failed"
    result.setdefault("error", "Worker returned without eligible result")
  save(path, result)
  return result


def main():
  bundle = Path(__file__).resolve().parents[3]
  output = Path(os.environ["TPU_OUTPUT_DIR"])
  output.mkdir(parents=True, exist_ok=True)
  spec = json.loads((bundle / "bundle.json").read_text())
  run_id = spec["run_id"]
  if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", run_id):
    raise ValueError("Invalid run ID")
  summary = {"run_id": run_id, "kind": "compatibility_preflight",
             "status": "starting", "cases": [], "agent_iterations": 0}
  save(output / "summary.json", summary)
  start = time.monotonic()
  budget = int(os.environ.get("MAXKERNEL_JOB_TIMEOUT", "3600"))

  def remaining():
    value = budget - (time.monotonic() - start)
    if value <= 0:
      raise TimeoutError("Preflight job budget exhausted")
    return value

  def interrupted(signum, frame):
    raise KeyboardInterrupt

  signal.signal(signal.SIGTERM, interrupted)
  exit_code = 1
  try:
    if sys.platform != "linux":
      raise RuntimeError("Submit this entry point to the Linux TPU worker")
    verified_source(bundle, spec)
    base = Path("/tmp/maxkernel-skypilot") / run_id
    base.mkdir(parents=True, exist_ok=False)
    staged = base / "workdir"
    shutil.copytree(bundle, staged)
    code = staged / "claude-code"
    runtime = base / "runtime"
    for name in ("bundle.json", "cases.json", "plan.md"):
      shutil.copy2(staged / name, output / name)
    if (staged / "compatibility").exists():
      shutil.copytree(staged / "compatibility", output / "compatibility")
    pack(staged / "library", output / "library-source.tar.gz")
    env = without_key(dict(os.environ))
    # Use only this job's source; disable inherited dump/interpret settings.
    for name in list(env):
      if name.startswith(("JAX_", "XLA_", "PALLAS_", "LIBTPU_")):
        env.pop(name)
    env["PYTHONPATH"] = str(staged / "library")
    env["JAX_PLATFORMS"] = "tpu,cpu"
    env["PYTHONUNBUFFERED"] = "1"
    summary["status"] = "installing"
    save(output / "summary.json", summary)
    command(["bash", code / "deploy/skypilot/setup.sh", runtime, code,
             "--python-only"], code, env, output / "setup.log", remaining())
    shutil.copy2(code / "dependency-freeze.txt", output / "dependency-freeze.txt")
    python = runtime / "venv/bin/python"
    worker = code / "deploy/skypilot/pk_preflight.py"
    common = [python, worker, "--library", staged / "library",
              "--manifest", staged / "cases.json"]
    command(common + ["--hardware", "--output", output], code, env,
            output / "hardware.log", min(180, remaining()))
    manifest = json.loads((staged / "cases.json").read_text())
    summary["status"] = "running"
    for case in manifest["cases"]:
      summary["active_config"] = case["config"]
      save(output / "summary.json", summary)
      directory = output / "cases" / case["config"]
      directory.mkdir(parents=True, exist_ok=False)
      (directory / "config.yaml").write_text(case["config_yaml"])
      error = None
      try:
        command(common + ["--config", case["config"], "--output", directory],
                code, env, directory / "worker.log",
                min(int(os.environ.get("PK_CASE_TIMEOUT", "240")), remaining()))
      except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        error = exc
      result = case_result(directory, case, error)
      summary["cases"].append(result)
      pack(directory, output / f"{case['config']}.tar.gz")
      save(output / "summary.json", summary)
      # Check common device health after a failure before spending more time.
      if result["status"] != "eligible":
        command(common + ["--hardware", "--output", output], code, env,
                output / "hardware-recheck.log", min(120, remaining()))
    summary.pop("active_config", None)
    summary["eligible_count"] = sum(r["status"] == "eligible" for r in summary["cases"])
    summary["status"] = "completed" if summary["eligible_count"] == len(manifest["cases"]) else "completed_with_failures"
    exit_code = 0 if summary["status"] == "completed" else 1
  except (Exception, KeyboardInterrupt) as error:
    summary["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
    summary["error"] = f"{type(error).__name__}: {error}"
    (output / "failure.log").write_text(traceback.format_exc())
  finally:
    summary["elapsed_seconds"] = round(time.monotonic() - start, 2)
    summary["exit_code"] = exit_code
    save(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
  return exit_code


if __name__ == "__main__":
  sys.exit(main())
