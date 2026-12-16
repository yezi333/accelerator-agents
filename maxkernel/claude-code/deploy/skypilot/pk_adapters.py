"""Public API adapters for the pinned PallasKernels hotspot configurations."""

from functools import partial


def get_runner(case, cfg):
  if case["package"] == ["kernels"]:
    from pallas_kernels.kernels import get_kernel
    return get_kernel(case["kernel"], cfg)
  if case["package"] == ["presilicon_ops"]:
    from pallas_kernels.presilicon_ops import get_presilicon_op
    return get_presilicon_op(case["kernel"], cfg)
  raise ValueError("Unsupported kernel package: " + repr(case["package"]))


def mla_decode_jax(q, new_kv, cache, lengths, *, lkv_dim, sm_scale,
                   sliding_window=0, soft_cap=0.0):
  """Pure-JAX cache update and attention; the independent oracle runs on CPU."""
  import jax
  import jax.numpy as jnp

  batch, _, dim = q.shape
  dense = cache.reshape(batch, -1, cache.shape[-1])
  capacity = dense.shape[1]
  stops = jnp.clip(lengths, 0, capacity)
  index = jnp.maximum(stops - 1, 0)
  rows = jnp.arange(batch)
  update = jnp.where((stops > 0)[:, None], new_kv, dense[rows, index, :dim])
  dense = dense.at[rows, index, :dim].set(update)
  scores = jnp.einsum("bhd,btd->bht", q.astype(jnp.float32),
                      dense[:, :, :dim].astype(jnp.float32)) * sm_scale
  if soft_cap:
    scores = soft_cap * jnp.tanh(scores / soft_cap)
  tokens = jnp.arange(capacity)[None, :]
  valid = tokens < stops[:, None]
  if sliding_window:
    valid &= tokens >= jnp.maximum(0, stops - sliding_window)[:, None]
  weights = jax.nn.softmax(jnp.where(valid[:, None, :], scores, -1e30), axis=-1)
  weights = jnp.where(valid[:, None, :], weights, 0)
  output = jnp.einsum("bht,btd->bhd", weights,
                      dense[:, :, :lkv_dim].astype(jnp.float32))
  return output.astype(q.dtype), dense.reshape(cache.shape)


def adapt(runner, cfg):
  """Return library call, TPU JAX baseline, CPU oracle and input builder."""
  references = runner.reference_functions()
  if len(references) != 1:
    raise ValueError("Expected one full-workload reference")
  reference = references[0]
  library = runner

  def make_inputs(key):
    if cfg.kernel in ("gqa_fwd", "gqa_bwd"):
      return tuple(runner.make_public_inputs(key))
    groups = runner.make_inputs(key)
    if len(groups) != 1:
      raise ValueError("Expected one full-workload input group")
    return tuple(groups[0])

  if cfg.kernel == "flash_attention":
    kwargs = {"causal": bool(cfg.params.get("causal", False)),
              "sm_scale": cfg.params.get("sm_scale")}
    reference = partial(reference, **kwargs)
    library = partial(runner, **kwargs)
  elif cfg.kernel == "kda_fwd":
    def library(q, k, v, g, beta, state):
      return runner(q, k, v, g, beta, initial_state=state,
                    output_final_state=True)
  elif cfg.kernel == "kda_decode":
    reference = partial(reference, scale=cfg.params.get("scale"))
  elif cfg.kernel == "muon":
    kwargs = {name: cfg.params[name] for name in
              ("learning_rate", "beta", "ns_steps", "eps", "weight_decay")}
    reference = partial(reference, **kwargs)
    library = partial(runner, **kwargs)
  elif cfg.kernel == "mla_decode":
    if cfg.params.get("interface") != "contiguous":
      raise ValueError("Hotspot preflight supports contiguous MLA cache only")
    baseline = partial(
      mla_decode_jax, lkv_dim=int(cfg.shape["lkv_dim"]),
      sm_scale=float(cfg.params["sm_scale"]),
      sliding_window=int(cfg.params.get("sliding_window") or 0),
      soft_cap=float(cfg.params.get("soft_cap") or 0),
    )
    return library, baseline, reference, make_inputs
  elif "eps" in cfg.params:
    reference = partial(reference, eps=cfg.params["eps"])
  return library, reference, reference, make_inputs


def validation_inputs(kernel, args):
  """Extra same-shape probes, separate from performance inputs."""
  import jax.numpy as jnp

  if kernel == "mla_decode":
    q, new, cache, lengths = args
    capacity = cache.size // (cache.shape[0] * cache.shape[-1])
    probes = [0, 1, capacity // 2, capacity - 1, capacity, capacity + 1, -1]
    # Use two rotations so even B=1 smoke tests include inactive and active rows.
    for shift in (0, 1):
      varied = jnp.asarray([probes[(i + shift) % len(probes)]
                           for i in range(lengths.shape[0])], dtype=lengths.dtype)
      yield f"lengths_{shift}", (q, new, cache, varied)
  elif kernel == "mla_fwd":
    # Exercise stability beyond the registry's small-amplitude random inputs.
    yield "large_query", (args[0] * 128, *args[1:])
  elif kernel == "muon":
    param, grad, momentum = args
    # Random nonzero parameters can hide a missing small optimizer update
    # under BF16 rounding and the library's absolute tolerance.
    yield "zero_param", (jnp.zeros_like(param), grad, momentum)
    yield "zero_update", (param, jnp.zeros_like(grad), jnp.zeros_like(momentum))


def verify_cache(args, output):
  """Require exact cache semantics, independent of attention tolerances."""
  import numpy as np

  q, new, cache, lengths = args
  dense = np.array(cache, copy=True).reshape(cache.shape[0], -1, cache.shape[-1])
  for b, length in enumerate(np.asarray(lengths)):
    stop = min(max(int(length), 0), dense.shape[1])
    if stop:
      dense[b, stop - 1, :q.shape[-1]] = np.asarray(new[b])
  np.testing.assert_array_equal(np.asarray(output[1]), dense.reshape(cache.shape))
