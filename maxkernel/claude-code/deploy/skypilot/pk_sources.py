"""Emit self-contained JAX workloads from the pinned public reference contracts."""

import ast

RUNNERS = {
  "flash_attention": "FlashAttentionKernel",
  "gqa_bwd": "GqaBwdKernel",
  "mla_fwd": "MlaFwdKernel",
  "kda_fwd": "KdaFwdKernel",
  "kda_decode": "KdaDecodeKernel",
  "muon": "MuonKernel",
}
CONTRACTS = {
  "flash_attention": "Noncausal FlashAttention forward; no bias or segment IDs. Time full attention output.",
  "gqa_bwd": "Causal GQA backward: six public inputs Q/K/V/O/LSE/dO; return dQ/dK/dV. Saved O/LSE are built outside the timed computation. Do not time forward or drop any gradient.",
  "mla_fwd": "Causal MLA prefill: all seven inputs and both projections plus attention belong to computation. q_pe/k_pe already contain external RoPE. Preserve full output and numerical stability; no additional RoPE or stage-only timing.",
  "kda_fwd": "KDA forward with chunk_size=512: six inputs including initial_state. Return BF16 output AND FP32 final_state. Preserve the full chunk recurrence, including nonzero initial state; no stage-only timing.",
  "kda_decode": "KDA single-token decode: six inputs including BF16 state. Return BF16 output AND complete BF16 updated state. Preserve input state; no input donation or in-place mutation. State updates are part of timing and checked over multiple steps.",
  "muon": "Full Muon optimizer step: param/grad/momentum inputs; return next_param AND next_momentum in the input dtypes. Include momentum, Frobenius normalization, all configured Newton-Schulz steps and weight decay in timing. Do not mutate inputs, omit orthogonalization or reduce ns_steps. Algorithm steps are distinct from agent tuning iterations.",
}


def standalone_reference(case, workspace):
  """Inline reference code and the config-bound registry's input generator."""
  config = case["config"]
  if config not in RUNNERS:
    raise ValueError("Unsupported reference workload: " + config)
  source = (workspace / case["reference_file"]).read_text()
  if config == "gqa_bwd":
    # The only package dependency is default_scale; include the forward reference
    # also needed to construct saved O/LSE before the timed backward call.
    forward = (workspace / case["reference_file"]).with_name("gqa_fwd.py").read_text()
    source = forward + "\n" + source.replace("from jax_ops.gqa_fwd import default_scale\n", "")
  source = source.replace("from __future__ import annotations\n", "")
  registry = ast.parse((workspace / case["registry_file"]).read_text())
  runner = next(n for n in registry.body if isinstance(n, ast.ClassDef) and n.name == RUNNERS[config])
  method_name = "make_public_inputs" if config == "gqa_bwd" else "make_inputs"
  method = next(n for n in runner.body if isinstance(n, ast.FunctionDef) and n.name == method_name)
  method.name = "_make_inputs"
  method.args.args = method.args.args[1:]
  inputs = ast.unparse(method).replace("self.config.shape", "_WORKLOAD_SHAPE").replace(
    "self.config.dtype", repr(case["dtype"]))
  if "self." in inputs:
    raise ValueError("Input builder requires an unhandled runner dependency")
  unwrap = "" if config == "gqa_bwd" else "[0]"
  if config == "flash_attention":
    wrapper = f'''def computation(q, k, v):
  return flash_attention_reference(q, k, v, causal={bool(case['params'].get('causal', False))!r},
                                    sm_scale={case['params'].get('sm_scale')!r})
'''
  elif config == "gqa_bwd":
    wrapper = "computation = gqa_bwd_saved_state_reference\n"
  elif config == "mla_fwd":
    wrapper = "computation = mla_fwd_reference\n"
  elif config == "kda_fwd":
    # Public positional state is adapted to the keyword-only reference argument.
    wrapper = '''def computation(q, k, v, g, beta, initial_state):
  output, state = kda_fwd_reference(q, k, v, g, beta, initial_state=initial_state,
                                  output_final_state=True, chunk_size=512)
  return output, state.astype(jnp.float32)
'''
  elif config == "muon":
    params = case["params"]
    wrapper = f'''def computation(param, grad, momentum):
  return muon_reference(param, grad, momentum,
                        learning_rate={params['learning_rate']!r}, beta={params['beta']!r},
                        ns_steps={params['ns_steps']!r}, eps={params['eps']!r},
                        weight_decay={params['weight_decay']!r})
'''
  else:
    wrapper = f'''def computation(q, k, v, g, beta, state):
  return kda_decode_reference(q, k, v, g, beta, state, scale={case['params'].get('scale')!r})
'''
  result = (
    repr(CONTRACTS[config]) + "\nfrom __future__ import annotations\nfrom typing import Any\n"
    + source + "\n\n" + wrapper
    + f"\n_WORKLOAD_SHAPE = {case['shape']!r}\n\n" + inputs
    + f"\n\ndef get_inputs(seed=0):\n  return list(_make_inputs(jax.random.PRNGKey(seed)){unwrap})\n"
  )
  tree = ast.parse(result)
  # TPU tools execute a single file, without the source library on PYTHONPATH.
  for node in ast.walk(tree):
    if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(("jax_ops", "pallas_kernels")):
      raise ValueError("Workload is not self-contained")
  return result
