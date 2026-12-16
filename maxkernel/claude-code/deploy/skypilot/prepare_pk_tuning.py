"""Build isolated hotspot tuning jobs with fixed library controls; never submit."""

import argparse
import ast
import hashlib
import json
import shutil
from pathlib import Path

from pk_compat import apply_repeat_compat
from pk_sources import RUNNERS, standalone_reference
from prepare import prepare as prepare_base

HERE = Path(__file__).resolve().parent
NAMES = {
  "gqa_fwd": "pk-v2-gqa-fwd-b2-hq32-hkv8-s1024-d128",
  "mla_decode": "pk-v2-mla-decode-b8-hq16-s16384-lkv512-r64",
  "flash_attention": "pk-v2-flash-attn-b1-h16-s2048-d256-noncausal",
  "gqa_bwd": "pk-v2-gqa-bwd-b2-hq32-hkv8-s1024-d128",
  "mla_fwd": "pk-v2-mla-fwd-b1-h16-s4096-rq1536-rkv512",
  "kda_fwd": "pk-v2-kda-fwd-b1-h2-t4096-k128-v128-c512",
  "kda_decode": "pk-v2-kda-decode-b256-h16-k256-v256",
  "muon": "pk-v2-muon-r4096-c4096-bf16-ns4",
}


def standalone(case, workspace):
  """Emit a single-file JAX workload, matching registry inputs exactly."""
  if case["config"] in RUNNERS:
    return standalone_reference(case, workspace)
  if case["config"] == "gqa_fwd":
    source = (workspace / case["reference_file"]).read_text()
    return source + '''

# Causal GQA public API, no LSE output; full unpadded inputs.
computation = gqa_fwd_reference


def get_inputs(seed=0):
  keys = jax.random.split(jax.random.PRNGKey(seed), 3)
  shapes = [(2, 32, 1024, 128), (2, 8, 1024, 128), (2, 8, 1024, 128)]
  return [jax.random.normal(key, shape, dtype=jnp.bfloat16)
          * jnp.asarray(0.02, jnp.bfloat16) for key, shape in zip(keys, shapes)]
'''
  if case["config"] != "mla_decode":
    raise ValueError("Unsupported workload: " + case["config"])
  source = (HERE / "pk_adapters.py").read_text()
  node = next(n for n in ast.parse(source).body
              if isinstance(n, ast.FunctionDef) and n.name == "mla_decode_jax")
  return '''"""MLA decode: preserve the full updated cache and all padding.

Fixed contiguous API: Q[8,16,576], new_KV[8,576], cache[8,16384,640],
lengths[8]. Return (BF16 attention[8,16,512], BF16 cache[8,16384,640]).
Clip lengths to [0,16384]; inactive rows return zero attention and unchanged
cache. Replace only [:576] of row length-1. Never donate or mutate inputs.
Timing includes cache output. Shape specialization is allowed, data/seed
specialization is not. Implement computation as self-contained TPU Pallas.
"""

import jax
import jax.numpy as jnp

''' + ast.get_source_segment(source, node) + '''


def computation(q, new_kv, cache, lengths):
  return mla_decode_jax(q, new_kv, cache, lengths, lkv_dim=512,
                        sm_scale=0.07216878364870323)


def get_inputs(seed=0):
  keys = jax.random.split(jax.random.PRNGKey(seed), 3)
  shapes = [(8, 16, 576), (8, 576), (8, 16384, 640)]
  q, new, cache = [jax.random.normal(key, shape, dtype=jnp.bfloat16)
                 for key, shape in zip(keys, shapes)]
  cache = cache.at[:, :, 576:].set(0).at[:, -1, :].set(0)
  return [q, new, cache, jnp.full((8,), 16384, jnp.int32)]
'''


def prepare(workspace, destination, config, run_id, iterations=5):
  manifest = json.loads((workspace / "analysis/pallaskernels-hotspot-v2.json").read_text())
  case = next(c for c in manifest["cases"] if c["config"] == config)
  if config not in NAMES:
    raise ValueError("Unsupported hotspot workload")
  source = workspace / manifest["source_root"]
  for kind in ("config", "reference", "implementation", "registry"):
    path = workspace / case[f"{kind}_file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != case[f"{kind}_sha256"]:
      raise ValueError(f"Pinned {kind} source changed: {path}")
  if config == "gqa_bwd":
    forward = next(c for c in manifest["cases"] if c["config"] == "gqa_fwd")
    if hashlib.sha256((workspace / forward["reference_file"]).read_bytes()).hexdigest() != forward["reference_sha256"]:
      raise ValueError("Pinned GQA forward reference for saved state changed")
  old_task = prepare_base(destination, run_id, iterations)
  task_name = f"{NAMES[config]}-{iterations}iter"
  code = destination.resolve() / "workdir/claude-code"
  workload = code / "pk_workload"
  library = workload / "library"
  library.mkdir(parents=True)
  for name in ("pallas_kernels", "jax_ops"):
    shutil.copytree(source / name, library / name,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"))
  for path in [source / "pyproject.toml", *source.glob("LICENSE*")]:
    shutil.copy2(path, library / path.name)
  patches = apply_repeat_compat(library, workload) if config in ("gqa_fwd", "flash_attention") else []
  (workload / "source.py").write_text(standalone(case, workspace))
  (workload / "case.json").write_text(json.dumps(case, indent=2) + "\n")
  (workload / "contract.md").write_text(
    f"# {task_name}\n\nJAX semantic reference → generated Pallas, {iterations} iterations.\n"
    "Keep the complete API and input distribution. Original library is a fixed\n"
    "comparison, not iteration zero. JAX/JAXLIB 0.11.0, libtpu 0.0.47.\n"
    "Final evaluation checks three seeds and scale-aware relative L2; MLA also\n"
    "checks length boundaries, nonzero padding and unchanged input cache.\n"
    "All GQA gradients and KDA state outputs are included; KDA decode also\n"
    "checks a four-step rollout with independent state trajectories.\n"
    "Muon includes the complete optimizer step and both updated outputs;\n"
    "zero-parameter and zero-update probes guard orthogonalization and epsilon handling.\n"
    "It records balanced host synchronized timings and separate device traces.\n"
    "Host timings are screening evidence, not a device stable-win verdict.\n"
  )
  job = json.loads((code / "openai_runtime/examples/matmul_bias_relu.job.json").read_text())
  job["schema"] = "maxkernel.job/1"
  job["input"]["path"] = "source.py"
  (workload / "job.json").write_text(json.dumps(job, indent=2) + "\n")
  bundle_file = code.parent / "bundle.json"
  bundle = json.loads(bundle_file.read_text())
  bundle.update(kind="pk_agent_tuning", job_path="pk_workload/job.json",
                case_id=case["case_id"], source_commit=manifest["source_commit"],
                library_patches=patches,
                timing_scope="host synchronized screening; device traces retained")
  bundle["sha256"] = {str(p.relative_to(code)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sorted(code.rglob("*")) if p.is_file()}
  bundle_file.write_text(json.dumps(bundle, indent=2) + "\n")
  task = old_task.with_name(task_name + ".yaml")
  # Includes dependency installation, full pipeline and final independent evaluation.
  old_budget = 7200 if iterations == 1 else 14400
  budget = 14400 if iterations == 1 else 43200
  task.write_text(old_task.read_text().replace(
    f"MAXKERNEL_JOB_TIMEOUT: '{old_budget}'", f"MAXKERNEL_JOB_TIMEOUT: '{budget}'"
  ))
  old_task.unlink()
  return task


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--workspace", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--config", choices=tuple(NAMES), required=True)
  parser.add_argument("--run-id", required=True)
  parser.add_argument("--iterations", type=int, choices=(1, 5), default=5)
  args = parser.parse_args()
  print(prepare(args.workspace.resolve(), args.output, args.config, args.run_id,
                args.iterations))
