"""Split-KV candidate for the contiguous MLA decode workload (one KV head).

The first kernel reduces each partition into an FP32 max, denominator and
unnormalized numerator. The outer JIT includes the cache update and merge.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl


def split_kv_decode(q, new_kv, cache, lengths, *, lkv_dim, sm_scale,
                    partitions, tile, interpret=False):
  batch, heads, dim = q.shape
  capacity, stored_dim = cache.shape[1:]
  if partitions <= 0 or tile <= 0 or capacity % (partitions * tile):
    raise ValueError('The KV capacity must be divisible by partitions * tile')
  span = capacity // partitions
  stops = jnp.clip(lengths, 0, capacity)
  row = jnp.arange(batch)
  slot = jnp.maximum(stops - 1, 0)
  updates = jnp.where((stops > 0)[:, None], new_kv, cache[row, slot, :dim])
  updated = cache.at[row, slot, :dim].set(updates)

  def kernel(query, kv, stop, partial):
    max_score = jnp.full((heads,), -jnp.inf, jnp.float32)
    denom = jnp.zeros((heads,), jnp.float32)
    numer = jnp.zeros((heads, lkv_dim), jnp.float32)

    partition_start = pl.program_id(1) * span

    def step(i, state):
      old_max, old_denom, old_numer = state
      block = kv[0, pl.ds(i * tile, tile), :]
      scores = jnp.dot(query[0], block[:, :dim].T,
                       preferred_element_type=jnp.float32) * sm_scale
      valid = partition_start + i * tile + jnp.arange(tile) < stop[0, 0, 0]
      masked = jnp.where(valid[None, :], scores, -jnp.inf)
      new_max = jnp.maximum(old_max, jnp.max(masked, axis=1))
      safe_max = jnp.where(jnp.isneginf(new_max), 0., new_max)
      rescale = jnp.exp(old_max - safe_max)
      weights = jnp.exp(masked - safe_max[:, None])
      contribution = jnp.dot(weights, block[:, :lkv_dim].astype(jnp.float32),
                             preferred_element_type=jnp.float32)
      return (new_max, old_denom * rescale + weights.sum(axis=1),
              old_numer * rescale[:, None] + contribution)

    max_score, denom, numer = jax.lax.fori_loop(0, span // tile, step,
                                                (max_score, denom, numer))
    partial[0, 0, :, :] = jnp.concatenate(
        [numer, max_score[:, None], denom[:, None]], axis=1)

  partials = pl.pallas_call(
      kernel, grid=(batch, partitions),
      in_specs=(pl.BlockSpec((1, heads, dim), lambda b, s: (b, 0, 0)),
                pl.BlockSpec((1, span, stored_dim), lambda b, s: (b, s, 0)),
                pl.BlockSpec((1, 1, 1), lambda b, s: (b, 0, 0))),
      out_specs=pl.BlockSpec((1, 1, heads, lkv_dim + 2), lambda b, s: (b, s, 0, 0)),
      out_shape=jax.ShapeDtypeStruct((batch, partitions, heads, lkv_dim + 2), jnp.float32),
      interpret=interpret)(q, updated, stops[:, None, None])
  maxima = partials[..., lkv_dim]
  maximum = maxima.max(axis=1, keepdims=True)
  weights = jnp.exp(maxima - jnp.where(jnp.isneginf(maximum), 0., maximum))
  total = (weights * partials[..., lkv_dim + 1]).sum(axis=1)
  output = (weights[..., None] * partials[..., :lkv_dim]).sum(axis=1)
  return (output / jnp.where(total > 0, total, 1.)[..., None]).astype(q.dtype), updated


def computation(q, new_kv, cache, lengths):
  return split_kv_decode(q, new_kv, cache, lengths, lkv_dim=512,
                         sm_scale=0.07216878364870323, partitions=4, tile=128)
