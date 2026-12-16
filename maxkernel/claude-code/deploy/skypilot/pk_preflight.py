"""Check one config through its registry; never interpret TPU performance."""

import argparse
import hashlib
import importlib.metadata
import json
import sys
import time
import traceback
from functools import partial
from pathlib import Path


def save(path, value):
  temporary = path.with_suffix(path.suffix + ".tmp")
  temporary.write_text(json.dumps(value, indent=2) + "\n")
  temporary.replace(path)


def hardware():
  import jax

  versions = {p: importlib.metadata.version(p) for p in ("jax", "jaxlib", "libtpu")}
  assert versions == {"jax": "0.11.0", "jaxlib": "0.11.0", "libtpu": "0.0.47"}, versions
  devices = jax.devices()
  assert len(devices) == 1 and devices[0].platform == "tpu", devices
  assert "v6" in devices[0].device_kind.lower(), devices
  assert sys.version_info[:2] == (3, 12), sys.version
  return {"versions": versions, "python": sys.version,
          "devices": [str(d) for d in devices],
          "device_kind": devices[0].device_kind}


def compare(expected, actual, tolerance, softmax=False, scale_check=False):
  import jax
  import numpy as np

  assert jax.tree.structure(expected) == jax.tree.structure(actual), "Output tree differs"
  metrics = []
  for reference, candidate in zip(jax.tree.leaves(expected), jax.tree.leaves(actual)):
    a, b = np.asarray(reference), np.asarray(candidate)
    assert a.shape == b.shape, "Output shape differs"
    assert a.dtype == b.dtype, "Output dtype differs"
    af, bf = a.astype(np.float32), b.astype(np.float32)
    assert np.isfinite(af).all() and np.isfinite(bf).all(), "Non-finite output"
    np.testing.assert_allclose(bf, af, **tolerance)
    norm = float(np.linalg.norm(af))
    relative_l2 = float(np.linalg.norm(bf - af)) / max(norm, 1e-30)
    rms = norm / max(af.size, 1) ** 0.5
    if scale_check and norm > 0 and tolerance["atol"] > 0.1 * rms:
      assert relative_l2 <= max(tolerance["rtol"], 0.05), "Scale-aware relative L2"
    if softmax:
      assert (bf >= 0).all(), "Negative softmax output"
      assert np.max(np.abs(bf.sum(axis=-1) - 1)) <= 0.01, "Softmax row sum"
      assert relative_l2 <= 0.05, "Softmax relative L2"
    metrics.append({"shape": list(a.shape), "dtype": str(a.dtype),
                    "max_abs_error": float(np.max(np.abs(bf - af))),
                    "relative_l2": relative_l2})
  return metrics


def check_case(case, directory, cpu_only=False):
  import jax
  import numpy as np
  from jax_ops import run_reference_op
  from pallas_kernels.kernels.config_loader import load_kernel_config

  report = {"case_id": case["case_id"], "config": case["config"],
            "status": "running", "stage": "registry", "seeds": [],
            "performance_claim": False}
  save(directory / "result.json", report)
  try:
    cfg = load_kernel_config(case["config"])
    from pk_adapters import get_runner
    runner = get_runner(case, cfg)
    assert len(runner.reference_fn) == 1, "Only single-trace cases supported"
    from pk_adapters import adapt, validation_inputs, verify_cache
    library, reference, oracle, make_inputs = adapt(runner, cfg)
    hotspot = case.get("selection_id", "").startswith("H")
    report["validation_scope"] = {
      "seeds": [0, 1, 2], "shape": cfg.shape,
      "scale_aware_check": hotspot, "long_horizon_rollout_validated": False,
    }
    validate = partial(compare, softmax=case["kernel"] == "softmax_fwd",
                       scale_check=hotspot)
    tolerance = cfg.get_tolerance(cfg.dtype)
    cpu = jax.devices("cpu")[0]
    target = cpu if cpu_only else jax.devices("tpu")[0]
    if not cpu_only:
      report["hardware"] = hardware()
    library_compiled = reference_compiled = first_args = None
    for seed in (0, 1, 2):
      print(f"{cfg.name}: seed {seed}, building CPU reference", flush=True)
      report["stage"] = "inputs_and_cpu_reference"
      save(directory / "result.json", report)
      with jax.default_device(cpu):
        args = make_inputs(jax.random.PRNGKey(seed))
      expected = run_reference_op(case["kernel"], oracle, *args)
      # A local CPU check validates imports/contracts, never TPU eligibility.
      if cpu_only:
        cpu_baseline = run_reference_op(case["kernel"], reference, *args)
        metrics = validate(expected, cpu_baseline, tolerance)
        if case["kernel"] == "mla_decode":
          verify_cache(args, cpu_baseline)
        report["seeds"].append({"seed": seed, "cpu_contract": metrics})
        continue
      target_args = jax.device_put(args, target)
      if library_compiled is None:
        print(f"{cfg.name}: compiling TPU library and JAX baseline", flush=True)
        report["stage"] = "compile"
        save(directory / "result.json", report)
        with jax.default_device(target):
          start = time.perf_counter()
          lowered = jax.jit(lambda *xs: library(*xs)).lower(*target_args)
          hlo = lowered.compiler_ir(dialect="hlo").as_hlo_text()
          (directory / "library_before_opt.hlo").write_text(hlo)
          assert 'custom_call_target="tpu_custom_call"' in hlo, "No TPU Pallas custom call"
          report["library_hlo_sha256"] = hashlib.sha256(hlo.encode()).hexdigest()
          report["library_custom_call_count"] = hlo.count('custom_call_target="tpu_custom_call"')
          library_compiled = lowered.compile()
          report["library_compile_seconds"] = time.perf_counter() - start
          start = time.perf_counter()
          reference_lowered = jax.jit(reference).lower(*target_args)
          reference_hlo = reference_lowered.compiler_ir(dialect="hlo").as_hlo_text()
          (directory / "jax_before_opt.hlo").write_text(reference_hlo)
          assert "callback" not in reference_hlo.lower(), "Host callback in TPU JAX baseline"
          reference_compiled = reference_lowered.compile()
          report["jax_compile_seconds"] = time.perf_counter() - start
          first_args = target_args
      report["stage"] = "correctness"
      save(directory / "result.json", report)
      actual = jax.block_until_ready(library_compiled(*target_args))
      jax_output = jax.block_until_ready(reference_compiled(*target_args))
      report["seeds"].append({
        "seed": seed,
        "library_vs_cpu": validate(expected, actual, tolerance),
        "jax_tpu_vs_cpu": validate(expected, jax_output, tolerance),
      })
      if case["kernel"] == "mla_decode":
        verify_cache(args, actual)
        verify_cache(args, jax_output)
        # Outer jit does not donate inputs; repeated timing must see the same cache.
        np.testing.assert_array_equal(np.asarray(target_args[2]), np.asarray(args[2]))
      save(directory / "result.json", report)
    if not cpu_only:
      print(f"{cfg.name}: checking boundaries and state/cache outputs", flush=True)
      report["stage"] = "boundary_checks"
      report["boundary_checks"] = []
      save(directory / "result.json", report)
      with jax.default_device(cpu):
        probes = list(validation_inputs(case["kernel"], args))
      for label, probe in probes:
        expected = run_reference_op(case["kernel"], oracle, *probe)
        target_probe = jax.device_put(probe, target)
        actual = jax.block_until_ready(library_compiled(*target_probe))
        jax_output = jax.block_until_ready(reference_compiled(*target_probe))
        report["boundary_checks"].append({"name": label,
          "library_vs_cpu": validate(expected, actual, tolerance),
          "jax_tpu_vs_cpu": validate(expected, jax_output, tolerance)})
        if case["kernel"] == "mla_decode":
          verify_cache(probe, actual)
          verify_cache(probe, jax_output)
          np.testing.assert_array_equal(np.asarray(target_probe[2]), np.asarray(probe[2]))
      if case["kernel"] == "kda_decode":
        # A short rollout checks state handoff; long-horizon validation is separate.
        cpu_args = args
        library_args = jax.device_put(args, target)
        baseline_args = jax.device_put(args, target)
        for step in range(4):
          expected = run_reference_op(case["kernel"], oracle, *cpu_args)
          actual = jax.block_until_ready(library_compiled(*library_args))
          jax_output = jax.block_until_ready(reference_compiled(*baseline_args))
          report["boundary_checks"].append({"name": f"rollout_{step + 1}",
            "library_vs_cpu": validate(expected, actual, tolerance),
            "jax_tpu_vs_cpu": validate(expected, jax_output, tolerance)})
          cpu_args = (*cpu_args[:-1], expected[1])
          library_args = (*library_args[:-1], actual[1])
          baseline_args = (*baseline_args[:-1], jax_output[1])
      report["stage"] = "warm_timing"
      print(f"{cfg.name}: warm timing (diagnostic only)", flush=True)
      save(directory / "result.json", report)
      functions = {"jax": reference_compiled, "library": library_compiled}
      calibration = []
      for fn in functions.values():
        for _ in range(10):
          jax.block_until_ready(fn(*first_args))
        start = time.perf_counter()
        jax.block_until_ready(fn(*first_args))
        calibration.append(time.perf_counter() - start)
      count = min(100, max(1, int(0.05 / max(calibration)))) if hotspot else 100
      report["timing"] = {"calls_per_window": count, "windows": 10,
                          "synchronize_each_call": hotspot,
                          "calibration_seconds": calibration}
      samples = {key: [] for key in functions}
      for window in range(10):
        order = ("jax", "library") if window % 2 == 0 else ("library", "jax")
        for name in order:
          fn = functions[name]
          start = time.perf_counter()
          for _ in range(count):
            value = fn(*first_args)
            if hotspot:
              jax.block_until_ready(value)
          jax.block_until_ready(value)
          samples[name].append((time.perf_counter() - start) * 1e6 / count)
      report["host_synchronized_us" if hotspot else "host_amortized_us"] = {
        name: {"samples": values, "median": float(np.median(values))}
        for name, values in samples.items()
      }
    report["stage"] = "done"
    report["status"] = "cpu_reference_validated" if cpu_only else "eligible"
  except Exception as error:
    report["status"] = "failed"
    report["error"] = f"{type(error).__name__}: {error}"
    (directory / "traceback.txt").write_text(traceback.format_exc())
  save(directory / "result.json", report)
  print(f"{case['config']}: {report['status']}", flush=True)
  return 1 if report["status"] == "failed" else 0


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--library", type=Path, required=True)
  parser.add_argument("--manifest", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--config")
  parser.add_argument("--hardware", action="store_true")
  parser.add_argument("--cpu-reference-only", action="store_true")
  options = parser.parse_args()
  sys.path.insert(0, str(options.library.resolve()))
  options.output.mkdir(parents=True, exist_ok=True)
  if options.hardware:
    save(options.output / "hardware.json", hardware())
    sys.exit(0)
  data = json.loads(options.manifest.read_text())
  selected = next(c for c in data["cases"] if c["config"] == options.config)
  sys.exit(check_case(selected, options.output, options.cpu_reference_only))
