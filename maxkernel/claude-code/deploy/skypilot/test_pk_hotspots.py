"""CPU contracts for standalone hotspot optimization workloads."""

import ast
import json
import os
import sys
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
from pk_adapters import adapt, get_runner, validation_inputs
from pk_evaluate import check_kda_rollout
from pk_preflight import compare
from pk_sources import RUNNERS
from prepare_pk_tuning import NAMES, standalone

CASES = json.loads((WORKSPACE / "analysis/pallaskernels-hotspot-v2.json").read_text())["cases"]
SMALL = {
  "flash_attention": {"batch": 1, "num_heads": 2, "q_seq_len": 16, "kv_seq_len": 16, "head_dim": 128},
  "gqa_bwd": {"batch": 1, "num_q_heads": 8, "num_kv_heads": 2, "seq_len": 16, "head_dim": 128},
  "mla_fwd": {"batch": 1, "num_heads": 2, "seq_len": 16, "q_latent_dim": 32,
              "kv_latent_dim": 16, "qk_nope_head_dim": 16, "qk_rope_head_dim": 8, "value_head_dim": 16},
  "kda_fwd": {"batch": 1, "seq_len": 1024, "num_heads": 1, "key_dim": 8, "value_dim": 8},
  "kda_decode": {"batch": 2, "num_q_heads": 2, "num_kv_heads": 2, "k_dim": 16, "v_dim": 16},
  "muon": {"rows": 16, "cols": 8},
}


def workload(config, shape=None):
  case = dict(next(c for c in CASES if c["config"] == config))
  if shape is not None:
    case["shape"] = shape
  source = standalone(case, WORKSPACE)
  ns = {"__name__": "standalone_test"}
  exec(compile(source, config, "exec"), ns)
  return ns, source


class HotspotTests(unittest.TestCase):
  def test_main_shape_contracts_and_no_library_imports(self):
    self.assertEqual(len(NAMES), 8)
    for config in NAMES:
      with self.subTest(config=config):
        ns, source = workload(config)
        cfg = load_kernel_config(config)
        case = next(c for c in CASES if c["config"] == config)
        _, baseline, _, make_inputs = adapt(get_runner(case, cfg), cfg)
        expected_inputs = jax.eval_shape(make_inputs, jax.random.PRNGKey(0))
        inputs = jax.eval_shape(ns["get_inputs"])
        self.assertEqual([(x.shape, x.dtype) for x in inputs],
                         [(x.shape, x.dtype) for x in expected_inputs])
        expected = jax.eval_shape(baseline, *expected_inputs)
        actual = jax.eval_shape(ns["computation"], *inputs)
        self.assertEqual(jax.tree.structure(actual), jax.tree.structure(expected))
        self.assertEqual([(x.shape, x.dtype) for x in jax.tree.leaves(actual)],
                         [(x.shape, x.dtype) for x in jax.tree.leaves(expected)])
        for node in ast.walk(ast.parse(source)):
          if isinstance(node, ast.ImportFrom):
            self.assertFalse((node.module or "").startswith(("jax_ops", "pallas_kernels")))

  def test_new_workloads_inputs_and_full_outputs_match_bound_references(self):
    for config in RUNNERS:
      with self.subTest(config=config):
        ns, _ = workload(config, SMALL[config])
        cfg = load_kernel_config(config, overrides={"shape": SMALL[config]})
        case = next(c for c in CASES if c["config"] == config)
        _, baseline, _, make_inputs = adapt(get_runner(case, cfg), cfg)
        args = tuple(ns["get_inputs"](1))
        expected_args = make_inputs(jax.random.PRNGKey(1))
        for a, b in zip(args, expected_args, strict=True):
          np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        actual = ns["computation"](*args)
        expected = baseline(*expected_args)
        compare(expected, actual, {"atol": 0, "rtol": 0}, scale_check=True)
        if config == "kda_fwd":
          self.assertEqual(actual[1].dtype, jnp.float32)
          zero_state = ns["computation"](*args[:-1], jnp.zeros_like(args[-1]))
          self.assertFalse(np.array_equal(np.asarray(actual[0]), np.asarray(zero_state[0])))
          with self.assertRaises(AssertionError):
            compare(expected, actual[0], {"atol": 0.01, "rtol": 0.01})
        jax.clear_caches()

  def test_muon_nondefault_parameters_and_missing_update_rejected(self):
    from jax_ops.muon import muon_reference

    case = dict(next(c for c in CASES if c["config"] == "muon"))
    params = dict(learning_rate=0.03, beta=0.7, ns_steps=2, eps=1e-5, weight_decay=0.04)
    case.update(shape=SMALL["muon"], params=params)
    ns = {}
    exec(compile(standalone(case, WORKSPACE), "muon_custom", "exec"), ns)
    cfg = load_kernel_config("muon", overrides={"shape": SMALL["muon"], "params": params})
    _, baseline, _, make_inputs = adapt(get_runner(case, cfg), cfg)
    args = make_inputs(jax.random.PRNGKey(1))
    expected = muon_reference(*args, **params)
    compare(expected, baseline(*args), {"atol": 0, "rtol": 0})
    compare(expected, ns["computation"](*args), {"atol": 0, "rtol": 0})
    for label, probe in validation_inputs("muon", args):
      expected = baseline(*probe)
      self.assertTrue(all(np.isfinite(np.asarray(x)).all() for x in expected))
      if label == "zero_param":
        with self.assertRaises(AssertionError):
          compare(expected, (probe[0], expected[1]), case["tolerance"], scale_check=True)
        with self.assertRaises(AssertionError):
          compare(expected, expected[0], case["tolerance"], scale_check=True)

  def test_flash_is_noncausal(self):
    ns, _ = workload("flash_attention")
    q = jnp.zeros((1, 1, 4, 256), jnp.bfloat16)
    v = q.at[:, :, -1].set(4)
    np.testing.assert_allclose(np.asarray(ns["computation"](q, q, v)).astype(float), 1)

  def test_gqa_backward_all_gradients_match_autodiff(self):
    from jax_ops.gqa_fwd import gqa_fwd_reference

    ns, _ = workload("gqa_bwd")
    keys = jax.random.split(jax.random.PRNGKey(8), 4)
    q = jax.random.normal(keys[0], (1, 4, 8, 16)) * 0.1
    k, v = [jax.random.normal(key, (1, 2, 8, 16)) * 0.1 for key in keys[1:3]]
    do = jax.random.normal(keys[3], q.shape) * 0.1
    o, lse = gqa_fwd_reference(q, k, v, return_lse=True)
    expected = jax.grad(lambda q, k, v: jnp.sum(gqa_fwd_reference(q, k, v) * do),
                        argnums=(0, 1, 2))(q, k, v)
    actual = ns["computation"](q, k, v, o, lse, do)
    compare(expected, actual, {"atol": 1e-6, "rtol": 1e-4})

  def test_decode_rollout_reuses_each_implementations_own_state(self):
    ns, _ = workload("kda_decode", SMALL["kda_decode"])
    args = tuple(ns["get_inputs"]())
    fn = ns["computation"]
    rows = check_kda_rollout(fn, {"agent": jax.jit(fn)}, args,
                             jax.devices("cpu")[0], {"atol": 0.01, "rtol": 0.01})
    self.assertEqual(len(rows), 4)
    # A candidate that ignores its supplied state passes step one but must fail
    # subsequent steps. Resetting both implementations to the oracle hides this.
    def frozen(*xs):
      return fn(*xs[:-1], args[-1])
    with self.assertRaises(AssertionError):
      check_kda_rollout(fn, {"broken": jax.jit(frozen)}, args,
                       jax.devices("cpu")[0], {"atol": 0, "rtol": 0})


if __name__ == "__main__":
  unittest.main()
