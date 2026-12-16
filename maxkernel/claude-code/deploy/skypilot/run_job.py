"""Run one isolated MaxKernel experiment inside a SkyPilot managed job."""

import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


def save(path, value):
  path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def without_key(env):
  return {
    k: v
    for k, v in env.items()
    if k not in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY")
  }


def stop(process, first_signal=signal.SIGINT):
  if process is None or process.poll() is not None:
    return
  try:
    os.killpg(process.pid, first_signal)
    process.wait(timeout=40)
  except subprocess.TimeoutExpired:
    os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=10)
  except ProcessLookupError:
    pass


def command(args, cwd, env, log_path, timeout):
  """Stream redacted output, with bounded runtime and child cleanup."""
  key = env.get("OPENAI_API_KEY")
  with log_path.open("w") as log:
    process = subprocess.Popen(
      list(map(str, args)),
      cwd=cwd,
      env=env,
      stdout=subprocess.PIPE,
      stderr=subprocess.STDOUT,
      text=True,
      errors="replace",
      start_new_session=True,
    )

    def drain():
      for line in process.stdout:
        line = line.replace(key, "[REDACTED]") if key else line
        log.write(line)
        log.flush()
        print(line, end="", flush=True)

    thread = threading.Thread(target=drain, daemon=True)
    thread.start()
    try:
      code = process.wait(timeout=max(1, timeout))
    finally:
      stop(process)
      thread.join(timeout=5)
      if not thread.is_alive():
        process.stdout.close()
    if code:
      raise subprocess.CalledProcessError(code, list(map(str, args)))


def local_request(path, payload=None, timeout=5):
  data = None if payload is None else json.dumps(payload).encode()
  request = urllib.request.Request(
    "http://127.0.0.1:8000" + path,
    data=data,
    headers={"Content-Type": "application/json"},
  )
  # Local server traffic must not use the external model proxy.
  opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
  with opener.open(request, timeout=timeout) as response:
    return json.load(response)


def verified_source(source, manifest):
  for relative, expected in manifest["sha256"].items():
    path = source / relative
    if not path.resolve().is_relative_to(source.resolve()):
      raise ValueError("Invalid source manifest path")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
      raise ValueError("Upload checksum mismatch: " + relative)


def result_code(host_status, code):
  if code:
    return code
  return (
    0
    if (
      host_status.get("status") == "completed"
      and host_status.get("has_valid_candidate") is True
    )
    else 1
  )


def job_path(root, manifest):
  relative = manifest.get("job_path", "openai_runtime/examples/matmul_bias_relu.job.json")
  path = (root / relative).resolve()
  if not path.is_relative_to(root.resolve()) or relative not in manifest["sha256"]:
    raise ValueError("Job must be a checksummed file inside the bundle")
  return path


def archive(root, output):
  """Publish only a closed archive; exclude installed runtimes and temp files."""
  temporary = root.parent / "run.tar.gz"
  with tarfile.open(temporary, "w:gz") as target:
    for relative in (
      "workspace",
      "tpu_config.json",
      "dependency-freeze.txt",
      "bundle.json",
      "pk_workload",
    ):
      path = root / relative
      if path.exists():
        target.add(path, arcname=relative, recursive=True)
  shutil.copy2(temporary, output / "run.tar.gz")
  digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
  (output / "run.tar.gz.sha256").write_text(digest + "  run.tar.gz\n")


def main():
  source = Path(__file__).resolve().parents[2]
  output = Path(os.environ["TPU_OUTPUT_DIR"])
  output.mkdir(parents=True, exist_ok=True)
  manifest = json.loads((source.parent / "bundle.json").read_text())
  run_id = manifest["run_id"]
  if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", run_id):
    raise ValueError("Invalid run_id")
  base = Path("/tmp/maxkernel-skypilot") / run_id
  root = base / "claude-code"
  run = root / "workspace" / run_id
  runtime = base / "runtime"
  summary = {
    "run_id": run_id,
    "status": "starting",
    "iterations": manifest["iterations"],
  }
  save(output / "summary.json", summary)
  server = None
  server_log = None
  owns_root = False
  code = 1
  started = time.monotonic()
  budget = int(os.environ.get("MAXKERNEL_JOB_TIMEOUT", "7200"))

  def remaining():
    value = budget - (time.monotonic() - started)
    if value <= 0:
      raise TimeoutError("Overall MaxKernel job time budget exhausted")
    return value

  def interrupted(signum, frame):
    raise KeyboardInterrupt

  signal.signal(signal.SIGTERM, interrupted)
  try:
    if sys.platform != "linux":
      raise RuntimeError("Run this entry point on the Linux TPU worker")
    if not os.environ.get("OPENAI_API_KEY"):
      raise ValueError(
        "Submit with --secret OPENAI_API_KEY (local environment variable required)"
      )
    verified_source(source, manifest)
    # Fail on collisions, rather than overwrite a previous run or its state.
    base.mkdir(parents=True, exist_ok=False)
    owns_root = True
    shutil.copytree(source, root)
    shutil.copy2(source.parent / "bundle.json", root / "bundle.json")
    env = dict(os.environ)
    summary["status"] = "installing"
    save(output / "summary.json", summary)
    shared_runtime = env.get("MAXKERNEL_SHARED_RUNTIME")
    if shared_runtime:
      runtime = Path(shared_runtime)
      ready = json.loads((runtime / "ready.json").read_text())
      expected = hashlib.sha256((root / "requirements.txt").read_bytes()).hexdigest()
      if ready["requirements_sha256"] != expected:
        raise ValueError("Shared runtime requirements differ from this workload")
      command(["git", "init", "--quiet"], root, without_key(env),
              output / "setup.log", remaining())
      shutil.copy2(runtime / "dependency-freeze.txt", root / "dependency-freeze.txt")
    else:
      command(
        ["bash", root / "deploy/skypilot/setup.sh", runtime, root],
        root,
        without_key(env),
        output / "setup.log",
        remaining(),
      )
    python = runtime / "venv/bin/python"
    codex = runtime / "cli/node_modules/.bin/codex"
    node = next(runtime.glob("node-*-linux-*/bin"))
    env["PATH"] = (
      str(python.parent)
      + os.pathsep
      + str(node)
      + os.pathsep
      + env.get("PATH", "")
    )
    env["MAXKERNEL_PLATFORM_RUN_ID"] = run_id
    temporary = base / "tmp"
    temporary.mkdir()
    env["TMPDIR"] = str(temporary)
    env["NO_PROXY"] = "127.0.0.1,localhost" + (
      "," + env["NO_PROXY"] if env.get("NO_PROXY") else ""
    )
    env["no_proxy"] = env["NO_PROXY"]
    save(root / "tpu_config.json", {"mode": "local"})
    with socket.socket() as port:
      port.bind(("127.0.0.1", 8000))
    server_log = (output / "server.log").open("w")
    server = subprocess.Popen(
      [str(python), str(root / "server/tpu_server.py")],
      cwd=root,
      env=without_key(env),
      stdout=server_log,
      stderr=subprocess.STDOUT,
      start_new_session=True,
    )
    deadline = time.monotonic() + min(60, remaining())
    while time.monotonic() < deadline:
      if server.poll() is not None:
        raise RuntimeError("TPU server exited; see server.log")
      try:
        health = local_request("/health")
        if health.get("platform_run_id") == run_id:
          break
        raise RuntimeError("Port 8000 belongs to another TPU server")
      except (OSError, urllib.error.URLError):
        time.sleep(0.5)
    else:
      raise TimeoutError("TPU server health check timed out")
    hardware = local_request(
      "/correctness_test",
      {
        "timeout": 120,
        "code": (
          "import json, jax, jax.numpy as jnp\n"
          "assert jax.default_backend() == 'tpu', jax.devices()\n"
          "x = jnp.ones((128,128)); y = (x @ x).block_until_ready()\n"
          "assert float(y[0,0]) == 128.0\n"
          "print(json.dumps({'jax': jax.__version__, 'devices': [str(d) for d in jax.devices()], "
          "'device_kind': jax.devices()[0].device_kind, 'device_count': len(jax.devices())}))\n"
        ),
      },
      timeout=min(150, remaining()),
    )
    save(output / "hardware.json", hardware)
    if hardware["exit_code"] != 0:
      raise RuntimeError("TPU preflight failed; see hardware.json")
    cli = [
      python,
      "-m",
      "codex_cli",
      "--codex",
      codex,
      "--python",
      python,
      "--run-dir",
      run,
      "--sandbox",
      "workspace-write",
    ]
    command(
      cli
      + [
        "--job",
        job_path(root, manifest),
        "--dry-run",
      ],
      root,
      without_key(env),
      output / "preflight.log",
      remaining(),
    )
    summary["status"] = "running"
    save(output / "summary.json", summary)
    command(cli + ["--resume"], root, env, output / "pipeline.log", remaining())
    if manifest.get("kind") == "pk_agent_tuning":
      # Evaluation owns the TPU only after all server children have stopped.
      local_request("/cancel", {}, timeout=10)
      stop(server, signal.SIGTERM)
      evaluation = run / "final_evaluation"
      summary["status"] = "evaluating_final_candidate"
      save(output / "summary.json", summary)
      command(
        [python, source / "deploy/skypilot/pk_evaluate.py", "--workload",
         source / "pk_workload", "--candidate", run / "optimized.py",
         "--output", evaluation],
        root, without_key(env), output / "final_evaluation.log", remaining(),
      )
      summary["final_evaluation"] = json.loads((evaluation / "result.json").read_text())
      shutil.copy2(evaluation / "result.json", output / "final_evaluation.json")
    code = 0
  except KeyboardInterrupt:
    code = 130
    summary["error"] = "Interrupted"
  except subprocess.CalledProcessError as exc:
    code = exc.returncode if exc.returncode > 0 else 1
    summary["error"] = (
      f"Stage command exited with code {exc.returncode}; see logs"
    )
  except (subprocess.TimeoutExpired, TimeoutError) as exc:
    code = 124
    summary["error"] = "Job time limit exceeded"
  except Exception as exc:
    summary["error"] = str(exc).replace(
      os.environ.get("OPENAI_API_KEY", "\0"), "[REDACTED]"
    )
  finally:
    # Finish cleanup/archiving even if the scheduler repeats SIGTERM.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if server is not None and server.poll() is None:
      try:
        if local_request("/health").get("platform_run_id") == run_id:
          local_request("/cancel", {}, timeout=10)
      except Exception:
        pass
      stop(server, signal.SIGTERM)
    if server_log:
      server_log.close()
    host_status = {}
    status_file = run / "codex_host/status.json"
    if owns_root and status_file.is_file():
      try:
        host_status = json.loads(status_file.read_text())
      except (OSError, ValueError) as exc:
        code = 1
        summary["error"] = "Unreadable host status: " + str(exc)
    summary["host_status"] = host_status
    evaluation_file = run / "final_evaluation/result.json"
    if owns_root and evaluation_file.is_file():
      summary["final_evaluation"] = json.loads(evaluation_file.read_text())
      shutil.copy2(evaluation_file, output / "final_evaluation.json")
    code = result_code(host_status, code)
    summary["status"] = (
      "needs_input"
      if code == 2
      else "completed"
      if code == 0
      else "interrupted"
      if code == 130
      else "failed"
    )
    try:
      if owns_root and root.is_dir():
        archive(root, output)
    except Exception as exc:
      code = 1
      summary.update(status="failed", archive_error=str(exc))
    summary.update(
      exit_code=code, elapsed_seconds=round(time.monotonic() - started, 1)
    )
    save(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
  return code


if __name__ == "__main__":
  sys.exit(main())
