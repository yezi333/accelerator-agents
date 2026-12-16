"""Offline checks for workload fidelity and safe job routing."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[4]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(WORKSPACE / "references/PallasKernels-3a78b2bc187aa044e78df4971093cc5940772c82"))

import jax
import jax.numpy as jnp
import numpy as np
from pallas_kernels.kernels import get_kernel
from pallas_kernels.kernels.config_loader import load_kernel_config
from pk_adapters import adapt, verify_cache
from pk_preflight import compare
from prepare_pk_tuning import standalone
from run_job import job_path

CASES = json.loads((WORKSPACE / "analysis/pallaskernels-hotspot-v2.json").read_text())["cases"]


def workload(config):
  case = next(c for c in CASES if c["config"] == config)
  ns = {"__name__": "standalone_test"}
  exec(compile(standalone(case, WORKSPACE), config, "exec"), ns)
  return ns


class TuningTests(unittest.TestCase):
  def test_router_selects_declared_job_and_rejects_unhashed_or_escaping_path(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      for relative in ("pk_workload/job.json", "openai_runtime/examples/matmul_bias_relu.job.json"):
        manifest = {"sha256": {relative: "unused"}}
        if relative.startswith("pk_workload"):
          manifest["job_path"] = relative
        self.assertEqual(job_path(root, manifest), (root / relative).resolve())
      for relative, hashes in (("../job.json", {"../job.json": "x"}),
                               ("pk_workload/job.json", {})):
        with self.assertRaises(ValueError):
          job_path(root, {"job_path": relative, "sha256": hashes})

  def test_main_shape_emitted_inputs_match_library_exactly(self):
    for config in ("gqa_fwd", "mla_decode"):
      with self.subTest(config=config):
        ns = workload(config)
        cfg = load_kernel_config(config)
        _, _, _, make = adapt(get_kernel(config, cfg), cfg)
        expected = make(jax.random.PRNGKey(0))
        actual = ns["get_inputs"]()
        self.assertEqual(len(expected), len(actual))
        for a, b in zip(expected, actual):
          np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        del expected, actual

  def test_gqa_source_preserves_causality_and_reference_at_smaller_sequence(self):
    from jax_ops.gqa_fwd import gqa_fwd_reference

    keys = jax.random.split(jax.random.PRNGKey(4), 3)
    q = jax.random.normal(keys[0], (1, 8, 16, 128), dtype=jnp.bfloat16)
    k, v = [jax.random.normal(key, (1, 2, 16, 128), dtype=jnp.bfloat16) for key in keys[1:]]
    fn = workload("gqa_fwd")["computation"]
    compare(gqa_fwd_reference(q, k, v), fn(q, k, v), {"atol": 0.01, "rtol": 0.01}, scale_check=True)
    changed = fn(q, k, v.at[:, :, -1, :].set(20))
    np.testing.assert_array_equal(np.asarray(fn(q, k, v))[:, :, :-1], np.asarray(changed)[:, :, :-1])

  def test_emitted_mla_fixed_512_latent_cache_and_boundaries(self):
    from pallas_kernels.kernels.mla_decode import mla_decode_paged_reference

    keys = jax.random.split(jax.random.PRNGKey(4), 3)
    q = jax.random.normal(keys[0], (7, 16, 576), dtype=jnp.bfloat16)
    new = jax.random.normal(keys[1], (7, 576), dtype=jnp.bfloat16)
    cache = jax.random.normal(keys[2], (7, 128, 640), dtype=jnp.bfloat16)
    lengths = jnp.array([-1, 0, 1, 64, 127, 128, 129], jnp.int32)
    args = (q, new, cache, lengths)
    actual = workload("mla_decode")["computation"](*args)
    expected = mla_decode_paged_reference(*args, lkv_dim=512, sm_scale=0.07216878364870323)
    compare(expected, actual, {"atol": 0.01, "rtol": 0.01}, scale_check=True)
    verify_cache(args, actual)


if __name__ == "__main__":
  unittest.main()
