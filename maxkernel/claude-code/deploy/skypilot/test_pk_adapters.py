"""CPU checks of hotspot API boundaries and the independent MLA baseline."""

import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

os.environ["JAX_PLATFORMS"] = "cpu"
HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[4]
LIBRARY = WORKSPACE / "references/PallasKernels-3a78b2bc187aa044e78df4971093cc5940772c82"
sys.path.insert(0, str(LIBRARY))
sys.path.insert(0, str(HERE))

import jax
import jax.numpy as jnp
import numpy as np
from pallas_kernels.kernels import get_kernel
from pallas_kernels.kernels.config_loader import load_kernel_config
from pk_adapters import adapt, get_runner, mla_decode_jax, verify_cache
from pk_preflight import compare


class AdapterTests(unittest.TestCase):
  def test_all_main_shape_contracts(self):
    cases = json.loads((WORKSPACE / "analysis/pallaskernels-hotspot-v2.json").read_text())["cases"]
    outputs = {"gqa_bwd": 3, "mla_decode": 2, "kda_fwd": 2, "kda_decode": 2, "muon": 2}
    for case in cases:
      with self.subTest(config=case["config"]):
        cfg = load_kernel_config(case["config"])
        runner = get_runner(case, cfg)
        _, baseline, oracle, inputs = adapt(runner, cfg)
        shapes = jax.eval_shape(inputs, jax.random.PRNGKey(0))
        expected = jax.eval_shape(oracle, *shapes)
        result = jax.eval_shape(baseline, *shapes)
        self.assertEqual(jax.tree.structure(expected), jax.tree.structure(result))
        self.assertEqual(len(jax.tree.leaves(result)), outputs.get(cfg.kernel, 1))
        self.assertEqual([(x.shape, x.dtype) for x in jax.tree.leaves(expected)],
                         [(x.shape, x.dtype) for x in jax.tree.leaves(result)])
        if cfg.kernel == "kda_fwd":
          self.assertEqual(result[1].dtype, jnp.float32)
        if cfg.kernel == "gqa_fwd":
          self.assertEqual(shapes[0].shape[-2:], (cfg.shape["seq_len"], cfg.shape["head_dim"]))

  def test_kda_state_is_keyword_and_final_state_enabled(self):
    cfg = load_kernel_config("kda_fwd")
    runner = mock.Mock()
    runner.reference_functions.return_value = [lambda *args: None]
    library, _, _, _ = adapt(runner, cfg)
    inputs = tuple(object() for _ in range(6))
    library(*inputs)
    runner.assert_called_once_with(*inputs[:5], initial_state=inputs[5],
                                   output_final_state=True)

  def test_small_attention_outputs_cannot_be_zeroed(self):
    x = np.full((2, 128), 0.0001, np.float32)
    with self.assertRaisesRegex(AssertionError, "Scale-aware"):
      compare(x, np.zeros_like(x), {"atol": 0.01, "rtol": 0.01}, scale_check=True)

  def test_mla_pure_jax_matches_fp64_oracle_and_cache_contract(self):
    from pallas_kernels.kernels.mla_decode import mla_decode_paged_reference

    keys = jax.random.split(jax.random.PRNGKey(0), 3)
    q = jax.random.normal(keys[0], (7, 16, 192), dtype=jnp.bfloat16)
    new = jax.random.normal(keys[1], (7, 192), dtype=jnp.bfloat16)
    cache = jax.random.normal(keys[2], (7, 128, 256), dtype=jnp.bfloat16)
    saved_cache = np.array(cache)
    lengths = jnp.array([-1, 0, 1, 64, 127, 128, 129], dtype=jnp.int32)
    for window, cap in [(0, 0.0), (32, 2.0)]:
      kwargs = dict(lkv_dim=128, sm_scale=0.07216878364870323,
                    sliding_window=window, soft_cap=cap)
      expected = mla_decode_paged_reference(q, new, cache, lengths, **kwargs)
      actual = mla_decode_jax(q, new, cache, lengths, **kwargs)
      compare(expected, actual, {"atol": 0.01, "rtol": 0.01}, scale_check=True)
      verify_cache((q, new, cache, lengths), actual)
      np.testing.assert_array_equal(np.asarray(cache), saved_cache)
      np.testing.assert_array_equal(np.asarray(actual[0])[:2], 0)
      lowered = jax.jit(lambda *xs: mla_decode_jax(*xs, **kwargs)).lower(q, new, cache, lengths)
      self.assertNotIn("callback", lowered.compiler_ir(dialect="hlo").as_hlo_text().lower())


if __name__ == "__main__":
  unittest.main()
