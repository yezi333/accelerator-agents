"""Independently recheck and measure the published, post-autotune candidate."""

import argparse
import hashlib
import itertools
import json
import sys
import time
import traceback
from pathlib import Path

from pk_adapters import adapt, get_runner, validation_inputs, verify_cache
from pk_preflight import compare, hardware, save


def load_source(path):
  source = path.read_bytes()
  namespace = {"__name__": "pk_evaluation_source", "__file__": str(path)}
  exec(compile(source, str(path), "exec"), namespace)
  return namespace


def check_kda_rollout(oracle, functions, args, target, tolerance, steps=4):
  """Each implementation feeds back its own state; never reset to oracle state."""
  import jax
  import numpy as np
  from jax_ops import run_reference_op

  states = {name: jax.device_put(args, target) for name in functions}
  rows = []
  for step in range(steps):
    expected = run_reference_op("kda_decode", oracle, *args)
    row = {"probe": f"rollout_{step + 1}"}
    for name, fn in functions.items():
      inputs = states[name]
      saved_state = np.array(inputs[-1], copy=True)
      actual = jax.block_until_ready(fn(*inputs))
      row[name] = compare(expected, actual, tolerance, scale_check=True)
      np.testing.assert_array_equal(np.asarray(inputs[-1]), saved_state)
      states[name] = (*inputs[:-1], actual[1])
    args = (*args[:-1], expected[1])
    rows.append(row)
  return rows


def benchmark(functions, args, directory):
  from device_timing import measure_device
  result = measure_device({name: functions[name] for name in ('library', 'agent')},
                          args, directory / 'device_traces')
  result['performance_baseline'] = 'pallaskernels'
  medians = {name: item['median_us'] for name, item in result['implementations'].items()}
  result['device_latency_us'] = medians
  result['library_over_agent'] = medians['library'] / medians['agent']
  result['interpretation'] = 'TPU full XLA module device latency; excludes host dispatch/queue/compile'
  return result


def evaluate(workload, candidate, output):
  import jax
  import jax.numpy as jnp
  import numpy as np

  sys.path.insert(0, str(workload / "library"))
  from jax_ops import run_reference_op
  from pallas_kernels.kernels.config_loader import load_kernel_config

  case = json.loads((workload / "case.json").read_text())
  report = {"case_id": case["case_id"], "status": "running", "stage": "hardware",
            "metrics_authority": "final_evaluation, not pre-autotune state.json"}
  output.mkdir(parents=True, exist_ok=True)
  save(output / "result.json", report)
  try:
    report["hardware"] = hardware()
    final_bytes = candidate.read_bytes()
    snapshot = output / "candidate.py"
    snapshot.write_bytes(final_bytes)
    report["candidate_sha256"] = hashlib.sha256(final_bytes).hexdigest()
    report["jax_source_sha256"] = hashlib.sha256((workload / "source.py").read_bytes()).hexdigest()
    report["stage"] = "load"
    generated = load_source(snapshot)["computation"]
    source = load_source(workload / "source.py")
    cfg = load_kernel_config(case["config"])
    library, _, oracle, make_inputs = adapt(get_runner(case, cfg), cfg)
    functions = {"jax": source["computation"], "library": library, "agent": generated}
    cpu, target = jax.devices("cpu")[0], jax.devices("tpu")[0]
    tolerance = cfg.get_tolerance(cfg.dtype)
    report["validation_scope"] = {
      "seeds": [0, 1, 2], "full_output_tree": True,
      "kda_decode_rollout_steps": 4 if case["kernel"] == "kda_decode" else 0,
      "long_horizon_rollout_validated": False,
    }
    compiled = {}
    checks = []
    first_args = None

    def check(label, args):
      nonlocal first_args
      expected = run_reference_op(case["kernel"], oracle, *args)
      target_args = jax.device_put(args, target)
      if not compiled:
        report["stage"] = "compile"
        save(output / "result.json", report)
        for name, fn in functions.items():
          with jax.default_device(target):
            lowered = jax.jit(lambda *xs: fn(*xs)).lower(*target_args)
            hlo = lowered.compiler_ir(dialect="hlo").as_hlo_text()
            (output / f"{name}_before_opt.hlo").write_text(hlo)
            assert "callback" not in hlo.lower(), f"{name}: host callback is forbidden"
            if name != "jax":
              assert 'custom_call_target="tpu_custom_call"' in hlo, f"{name}: no TPU Pallas call"
            compiled[name] = lowered.compile()
        first_args = target_args
      report["stage"] = "correctness"
      row = {"probe": label}
      for name, fn in compiled.items():
        actual = jax.block_until_ready(fn(*target_args))
        row[name] = compare(expected, actual, tolerance, scale_check=True)
        if case["kernel"] == "mla_decode":
          verify_cache(args, actual)
          np.testing.assert_array_equal(np.asarray(target_args[2]), np.asarray(args[2]))
        elif case["kernel"] in ("kda_fwd", "kda_decode"):
          np.testing.assert_array_equal(np.asarray(target_args[-1]), np.asarray(args[-1]))
        elif case["kernel"] == "muon":
          for before, after in zip(args, target_args, strict=True):
            np.testing.assert_array_equal(np.asarray(after), np.asarray(before))
      checks.append(row)
      report["checks"] = checks
      save(output / "result.json", report)

    for seed in (0, 1, 2):
      print(f"Final evaluation: seed {seed}", flush=True)
      with jax.default_device(cpu):
        args = make_inputs(jax.random.PRNGKey(seed))
        emitted = source["get_inputs"](seed)
      # Prevent a hand-written standalone workload from silently changing inputs.
      for left, right in zip(args, emitted, strict=True):
        np.testing.assert_array_equal(np.asarray(left), np.asarray(right))
      del emitted
      check(f"seed_{seed}", args)
    with jax.default_device(cpu):
      if case["kernel"] == "mla_decode":
        # Nonzero padding and old final row catch illegal clearing or output aliases.
        q, new, cache, lengths = args
        cache = cache.at[:, :, q.shape[-1]:].set(jnp.asarray(0.25, cache.dtype))
        cache = cache.at[:, -1, :q.shape[-1]].set(jnp.asarray(-0.125, cache.dtype))
        args = (q, new, cache, lengths)
      probes = list(validation_inputs(case["kernel"], args))
      if case["kernel"] == "gqa_fwd":
        probes.append(("larger_qk", (args[0] * 50, args[1] * 50, args[2])))
    for label, probe in probes:
      check(label, probe)
    if case["kernel"] == "kda_decode":
      report["stage"] = "state_rollout"
      save(output / "result.json", report)
      checks.extend(check_kda_rollout(oracle, compiled, args, target, tolerance))
      save(output / "result.json", report)
    report["stage"] = "measure"
    save(output / "result.json", report)
    report["timing"] = benchmark(compiled, first_args, output)
    assert candidate.read_bytes() == final_bytes, "Candidate changed during final evaluation"
    report.update(status="passed", stage="done")
  except Exception as exc:
    report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    (output / "traceback.txt").write_text(traceback.format_exc())
  save(output / "result.json", report)
  print(json.dumps(report, indent=2), flush=True)
  return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--workload", type=Path, required=True)
  parser.add_argument("--candidate", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  options = parser.parse_args()
  sys.exit(evaluate(options.workload.resolve(), options.candidate.resolve(), options.output.resolve()))
