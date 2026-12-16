"""CPU-only checks that a failed kernel does not discard the rest of a batch."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pk_batch import run_cases


class BatchTests(unittest.TestCase):
  def test_failed_case_continues_and_keeps_separate_results(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      cases = [{"config": name, "run_id": "batch-" + name,
                "timeout_seconds": 43200, "code": name}
               for name in ("gqa_fwd", "mla_decode")]
      calls = []

      def command(args, cwd, env, log, timeout):
        calls.append((env.copy(), timeout))
        output = Path(env["TPU_OUTPUT_DIR"])
        (output / "run.tar.gz").write_bytes(output.name.encode())
        failed = output.name == "gqa_fwd"
        (output / "summary.json").write_text(json.dumps({
          "status": "failed" if failed else "completed", "iterations": 5}))
        if failed:
          raise subprocess.CalledProcessError(1, args)

      with mock.patch("run_pk_batch.command", side_effect=command):
        results = run_cases(root, {"cases": cases}, root,
                            {"MAXKERNEL_SHARED_RUNTIME": "/batch/runtime"}, lambda: 90000)
      self.assertEqual([r["exit_code"] for r in results], [1, 0])
      self.assertEqual([r["status"] for r in results], ["failed", "completed"])
      self.assertEqual(len(calls), 2)
      for env, timeout in calls:
        self.assertEqual(env["MAXKERNEL_JOB_TIMEOUT"], "43200")
        self.assertEqual(env["MAXKERNEL_SHARED_RUNTIME"], "/batch/runtime")
        self.assertEqual(timeout, 43800)
      self.assertNotEqual(calls[0][0]["TPU_OUTPUT_DIR"], calls[1][0]["TPU_OUTPUT_DIR"])
      self.assertEqual((root / "gqa_fwd/run.tar.gz").read_bytes(), b"gqa_fwd")
      self.assertEqual((root / "mla_decode/run.tar.gz").read_bytes(), b"mla_decode")

  def test_case_timeout_continues_but_interruption_stops_batch(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      cases = [{"config": name, "run_id": name, "code": name,
                "timeout_seconds": 10} for name in ("a", "b")]
      with mock.patch("run_pk_batch.command", side_effect=[
        subprocess.TimeoutExpired("worker", 10), None,
      ]) as command:
        results = run_cases(root, {"cases": cases}, root, {}, lambda: 1000)
        self.assertEqual([r["exit_code"] for r in results], [124, 0])
        self.assertEqual(command.call_count, 2)
      with mock.patch("run_pk_batch.command", side_effect=KeyboardInterrupt) as command:
        with self.assertRaises(KeyboardInterrupt):
          run_cases(root, {"cases": cases}, root, {}, lambda: 1000)
        self.assertEqual(command.call_count, 1)


if __name__ == "__main__":
  unittest.main()
