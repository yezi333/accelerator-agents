"""Offline checks for shared-machine cleanup, bundling and result handling."""

import asyncio
import base64
import importlib.util
import io
import os
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def module(name, path):
  spec = importlib.util.spec_from_file_location(name, path)
  result = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(result)
  return result


runner = module("platform_runner", HERE / "run_job.py")
builder = module("platform_builder", HERE / "prepare.py")
server = module("platform_test_server", ROOT / "server/tpu_server.py")
client = module("platform_test_client", ROOT / "tools/tpu_client.py")


class PlatformTests(unittest.TestCase):
  def test_no_valid_candidate_is_not_success(self):
    self.assertEqual(
      runner.result_code(
        {"status": "completed", "has_valid_candidate": False}, 0
      ),
      1,
    )
    self.assertEqual(
      runner.result_code(
        {"status": "completed", "has_valid_candidate": True}, 0
      ),
      0,
    )
    self.assertEqual(runner.result_code({}, 2), 2)
    self.assertEqual(runner.result_code({}, 130), 130)

  def test_archive_contains_state_and_trace_but_not_runtime(self):
    with tempfile.TemporaryDirectory() as directory:
      base = Path(directory)
      root, output = base / "code", base / "output"
      run = root / "workspace/run"
      run.mkdir(parents=True)
      output.mkdir()
      (run / "state.json").write_text('{"iteration":1}')
      (run / "trace.xplane.pb").write_bytes(b"trace")
      (root / "secret.env").write_text("do not archive")
      runner.archive(root, output)
      with tarfile.open(output / "run.tar.gz") as saved:
        names = saved.getnames()
        self.assertIn("workspace/run/state.json", names)
        self.assertIn("workspace/run/trace.xplane.pb", names)
        self.assertNotIn("secret.env", names)
      self.assertTrue((output / "run.tar.gz.sha256").is_file())

  def test_uploaded_source_must_match_manifest(self):
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory)
      (path / "a.py").write_text("changed")
      with self.assertRaisesRegex(ValueError, "checksum"):
        runner.verified_source(path, {"sha256": {"a.py": "wrong"}})
      with self.assertRaisesRegex(ValueError, "manifest path"):
        runner.verified_source(path, {"sha256": {"../escape": "wrong"}})

  def test_platform_server_only_cleans_its_own_jobs(self):
    async def check():
      record = mock.Mock(status=server.JobStatus.RUNNING)
      with (
        mock.patch.object(server, "PLATFORM_RUN_ID", "test-run"),
        mock.patch.object(server, "jobs", {"ours": record}),
        mock.patch.object(server.subprocess, "call") as shell,
      ):
        async with server.lifespan(server.app):
          health = await server.health_check()
          self.assertEqual(health["platform_run_id"], "test-run")
        shell.assert_not_called()
        record.kill_process.assert_called_once()
        record.done_event.set.assert_called_once()

    asyncio.run(check())

  def test_platform_does_not_scan_shared_tmp_for_traces(self):
    with (
      tempfile.TemporaryDirectory() as directory,
      mock.patch.object(server, "PLATFORM_RUN_ID", "test-run"),
      mock.patch.object(
        server.os, "listdir", side_effect=AssertionError("shared scan")
      ),
    ):
      self.assertIsNone(server._collect_trace_artifacts(directory))
      (Path(directory) / "trace.xplane.pb").write_bytes(b"trace")
      archive = server._collect_trace_artifacts(directory)
      with tarfile.open(fileobj=io.BytesIO(base64.b64decode(archive))) as saved:
        self.assertEqual(saved.getnames(), ["trace.xplane.pb"])

  def test_client_will_not_spawn_unmanaged_server(self):
    with (
      mock.patch.dict(os.environ, {"MAXKERNEL_PLATFORM_RUN_ID": "test-run"}),
      mock.patch.object(client, "check_health", return_value=False),
      mock.patch.object(client.subprocess, "Popen") as spawn,
    ):
      self.assertFalse(client.start_server_for_tpu({"mode": "local"}))
      spawn.assert_not_called()

  def test_client_rejects_another_runs_server(self):
    response = mock.MagicMock()
    response.__enter__.return_value = response
    response.status = 200
    response.read.return_value = (
      b'{"status":"healthy","platform_run_id":"other"}'
    )
    with (
      mock.patch.dict(os.environ, {"MAXKERNEL_PLATFORM_RUN_ID": "test-run"}),
      mock.patch.object(
        client.urllib.request, "urlopen", return_value=response
      ),
    ):
      self.assertFalse(client.check_health())

  def test_platform_stale_lock_does_not_delete_shared_files(self):
    with (
      mock.patch.object(server, "PLATFORM_RUN_ID", "test-run"),
      mock.patch.object(
        server.subprocess, "check_output", return_value=b"USER STATE CMD\n"
      ),
      mock.patch.object(server.subprocess, "call") as shell,
    ):
      _, error, code = server._handle_execution_result(
        "", "already in use by process with pid 99999", 1
      )
      self.assertEqual(code, 409)
      self.assertIn("No global lockfiles", error)
      shell.assert_not_called()

  def test_platform_server_executes_real_child_without_global_cleanup(self):
    from fastapi.testclient import TestClient

    with (
      mock.patch.object(server, "PLATFORM_RUN_ID", "test-run"),
      mock.patch.object(server, "jobs", {}),
      mock.patch.object(server, "_job_queue", None),
      mock.patch.object(server.subprocess, "call") as shell,
    ):
      with TestClient(server.app) as http:
        response = http.post(
          "/correctness_test", json={"code": "print(6 * 7)", "timeout": 5}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["exit_code"], 0)
        self.assertEqual(response.json()["output"].strip(), "42")
      shell.assert_not_called()

  def test_command_reports_failure_and_redacts_logs(self):
    import subprocess

    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory)
      env = dict(os.environ, OPENAI_API_KEY="fake-test-key")
      with self.assertRaises(subprocess.CalledProcessError) as caught:
        runner.command(
          [
            sys.executable,
            "-c",
            "import os; print(os.environ['OPENAI_API_KEY']); raise SystemExit(2)",
          ],
          path,
          env,
          path / "run.log",
          10,
        )
      self.assertEqual(caught.exception.returncode, 2)
      self.assertEqual((path / "run.log").read_text().strip(), "[REDACTED]")

  def test_command_timeout_stops_child(self):
    import subprocess

    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory)
      script = "import os,time; open('pid','w').write(str(os.getpid())); time.sleep(30)"
      with self.assertRaises(subprocess.TimeoutExpired):
        runner.command(
          [sys.executable, "-c", script],
          path,
          os.environ.copy(),
          path / "run.log",
          1,
        )
      pid = int((path / "pid").read_text())
      with self.assertRaises(ProcessLookupError):
        os.kill(pid, 0)

  def test_builder_rejects_unsafe_id(self):
    with tempfile.TemporaryDirectory() as directory:
      with self.assertRaises(ValueError):
        builder.prepare(Path(directory) / "bundle", "../../escape", 1)


if __name__ == "__main__":
  unittest.main()
