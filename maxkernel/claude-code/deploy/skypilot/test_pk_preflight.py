"""Checks for false-positive correctness, failed workers and archive integrity."""

import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from pk_preflight import compare, save
from run_job import command, verified_source
from run_pk_preflight import case_result, pack


class PreflightTests(unittest.TestCase):
  def test_softmax_zeros_rejected_despite_loose_atol(self):
    reference = np.full((2, 4096), 1 / 4096, np.float32)
    zeros = np.zeros_like(reference)
    np.testing.assert_allclose(zeros, reference, atol=0.01, rtol=0.01)
    with self.assertRaisesRegex(AssertionError, "row sum"):
      compare(reference, zeros, {"atol": 0.01, "rtol": 0.01}, softmax=True)

  def test_tuple_outputs_cannot_be_dropped(self):
    x = np.ones((4,), np.float32)
    with self.assertRaisesRegex(AssertionError, "tree"):
      compare((x, x), x, {"atol": 0.01, "rtol": 0.01})

  def test_dtype_and_nonfinite_rejected(self):
    x = np.ones((4,), np.float32)
    with self.assertRaisesRegex(AssertionError, "dtype"):
      compare(x, x.astype(np.float64), {"atol": 0.01, "rtol": 0.01})
    with self.assertRaisesRegex(AssertionError, "Non-finite"):
      compare(x, np.full_like(x, np.nan), {"atol": 0.01, "rtol": 0.01})

  def test_timeout_keeps_stage_and_archives_partial_result(self):
    with tempfile.TemporaryDirectory() as folder:
      root = Path(folder)
      case_dir = root / "case"
      case_dir.mkdir()
      save(case_dir / "result.json", {"stage": "compile", "status": "running"})
      result = case_result(case_dir, {"config": "example"},
                           subprocess.TimeoutExpired(["worker"], 1))
      self.assertEqual(result["status"], "timeout")
      self.assertEqual(result["stage"], "compile")
      pack(case_dir, root / "case.tar.gz")
      with tarfile.open(root / "case.tar.gz") as archive:
        stored = json.load(archive.extractfile("case/result.json"))
      self.assertEqual(stored, result)
      self.assertTrue((root / "case.tar.gz.sha256").is_file())

  def test_success_exit_without_result_is_failure(self):
    with tempfile.TemporaryDirectory() as folder:
      result = case_result(Path(folder), {"config": "example", "case_id": "id"})
      self.assertEqual(result["status"], "failed")

  def test_tampered_bundle_is_rejected(self):
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder)
      (path / "source.py").write_text("modified")
      with self.assertRaisesRegex(ValueError, "checksum"):
        verified_source(path, {"sha256": {"source.py": "bad"}})

  def test_timeout_stops_its_process(self):
    with tempfile.TemporaryDirectory() as folder:
      root = Path(folder)
      pid_file = root / "pid"
      script = (
        "import os,pathlib,sys,time; "
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(30)"
      )
      with self.assertRaises(subprocess.TimeoutExpired):
        command([sys.executable, "-c", script, pid_file], root,
                dict(os.environ), root / "worker.log", 1)
      pid = int(pid_file.read_text())
      with self.assertRaises(ProcessLookupError):
        os.kill(pid, 0)


if __name__ == "__main__":
  unittest.main()
