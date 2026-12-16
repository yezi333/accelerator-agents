"""Snapshot one candidate and evaluate all hardware gates in one allocation."""
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def prepare_candidate(requests, candidate, timeout):
  candidate = Path(candidate).resolve()
  if not candidate.is_relative_to(requests.run):
    raise ValueError('Candidate must belong to this run')
  if not isinstance(timeout, int) or isinstance(timeout, bool) or timeout <= 0:
    raise ValueError('Candidate timeout must be a positive integer')
  harness = requests.run / 'test_kernel.py'
  source, test = candidate.read_bytes(), harness.read_bytes()
  from pallas_baseline import workload_sources, identity as baseline_identity
  baseline_files = workload_sources(requests.run)
  identity = {
      'candidate_path': str(candidate),
      'candidate_sha256': hashlib.sha256(source).hexdigest(),
      'harness_sha256': hashlib.sha256(test).hexdigest(),
      'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      'timing_metric': 'tpu_device_module_v1',
      'device_timing_sha256': hashlib.sha256((ROOT / 'tools/device_timing.py').read_bytes()).hexdigest(),
      'performance_baseline': 'pallaskernels' if baseline_files else 'provided_base',
      'baseline_sha256': baseline_identity(baseline_files) if baseline_files else None,
  }
  evidence = None
  if (requests.run / 'iteration_evidence_policy.json').exists():
    sys.path.insert(0, str(ROOT / 'tools'))
    from iteration_evidence import model
    evidence = model(candidate.parent, candidate)
    identity['roofline_sha256'] = evidence['plan_sha256']
  version = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
  directory = candidate.parent / 'hardware_evaluations' / version
  for state_file in requests.root.glob('*/state.json'):
    state = json.loads(state_file.read_text())
    if state['status'] in ('completed', 'failed', 'cancelled'):
      continue
    previous = state_file.parent / 'upload/candidate_identity.json'
    if previous.exists() and json.loads(previous.read_text()) == identity:
      return state['request_id'], Path(state.get('output_dir', directory))
    raise RuntimeError(f'Outstanding hardware request {state["request_id"]}; '
                       'reconcile it with --check_job before evaluating another version')
  directory.mkdir(parents=True, exist_ok=True)
  if evidence is not None:
    from iteration_evidence import write
    write(directory / 'roofline.json', evidence)
  for name, data in [('candidate.py', source), ('test_kernel.py', test)]:
    path = directory / name
    if path.exists() and path.read_bytes() != data:
      raise ValueError('Candidate snapshot was modified: ' + str(path))
    path.write_bytes(data)
  sys.path.insert(0, str(ROOT / 'tools'))
  from assemble_test_run import assemble
  assembled = directory / 'test_run.py'
  assemble(str(directory / 'test_kernel.py'), str(directory / 'candidate.py'), str(assembled))
  code = assembled.read_text()
  # Reuse the exact harness input builder and binding (including training-step
  # composition), never a candidate's possibly reduced/smoke get_inputs().
  prelude = (
      'import jax\n'
      f'_ns = {{"__name__": "candidate_batch_snapshot"}}\n'
      f'exec(compile({code!r}, "candidate_test_run.py", "exec"), _ns)\n'
      '_raw = _ns["get_inputs"]()\n'
      '_configs = _raw if isinstance(_raw, list) else [_raw]\n'
      'if not _configs:\n  raise ValueError("No workload configurations")\n'
      f'print("CANDIDATE_SHA256: {identity["candidate_sha256"]}", flush=True)\n'
  )
  compile_code = prelude + '''
for index, (dynamic, static) in enumerate(_configs):
  args = tuple(dynamic) + tuple(static)
  static_argnums = tuple(range(len(dynamic), len(args)))
  jax.jit(_ns['opt_computation'], static_argnums=static_argnums).lower(*args).compile()
  print(f'COMPILED_CONFIG: {index}', flush=True)
print('COMPILATION: True', flush=True)
'''
  profile_code = prelude + '''
compiled = []
for dynamic, static in _configs:
  args = tuple(dynamic) + tuple(static)
  static_argnums = tuple(range(len(dynamic), len(args)))
  fn = jax.jit(_ns['opt_computation'], static_argnums=static_argnums).lower(*args).compile()
  for _ in range(5):
    jax.block_until_ready(fn(*dynamic))
  compiled.append((fn, tuple(dynamic)))
options = jax.profiler.ProfileOptions()
options.python_tracer_level = 0
options.host_tracer_level = 2
options.advanced_configuration = {'tpu_trace_mode': 'TRACE_COMPUTE_AND_SYNC'}
jax.profiler.start_trace('profile', profiler_options=options)
try:
  for index, (fn, args) in enumerate(compiled):
    for step in range(3):
      with jax.profiler.StepTraceAnnotation(f'candidate_config_{index}', step_num=step):
        jax.block_until_ready(fn(*args))
finally:
  jax.profiler.stop_trace()
print(f'PROFILE_CALLS: {3 * len(compiled)}', flush=True)
print('PROFILE: True', flush=True)
'''
  (directory / 'compile.py').write_text(compile_code)
  (directory / 'profile_kernel.py').write_text(profile_code)
  metadata = directory / 'candidate_identity.json'
  metadata.write_text(json.dumps(identity, indent=2) + '\n')
  stages = [
      {'action': 'compilation_test', 'payload': {'code': compile_code, 'timeout': timeout}},
      {'action': 'correctness_test', 'payload': {'code': code, 'timeout': timeout}},
      {'action': 'profile', 'payload': {'code': profile_code, 'timeout': timeout}},
  ]
  request_id = requests.prepare(stages, f'{candidate.parent.name}-candidate-eval', {
      'candidate_identity.json': metadata,
      'candidate.py': directory / 'candidate.py',
      'test_kernel.py': directory / 'test_kernel.py',
  })
  return request_id, directory


def evaluation_summary(directory, result):
  """Bind measurements and per-stage failures to the immutable source snapshot."""
  identity = directory / 'upload/candidate_identity.json'
  if not identity.exists():
    return None
  summary = json.loads(identity.read_text())
  summary.update(request_id=result['request_id'], worker_error=result.get('worker_error'),
                 stages=[], timing=None, passed=False)
  for item in result.get('results', []):
    stage = {key: item.get(key) for key in ('action', 'exit_code', 'output', 'error')}
    summary['stages'].append(stage)
    if item['action'] == 'profile':
      calls = re.search(r'^PROFILE_CALLS: ([1-9][0-9]*)$', item.get('output', ''), re.M)
      if calls:
        summary['expected_profile_calls'] = int(calls[1])
    if item['action'] == 'correctness_test' and item['exit_code'] == 0:
      output = item.get('output', '')
      if re.search(r'^CORRECTNESS: True\s*$', output, re.M):
        metric = ('tpu_device_module_v1' if re.search(
            r'^TIMING_METRIC: tpu_device_module_v1\s*$', output, re.M) else 'host_legacy')
        timing = {'metric': metric}
        for label, field in [('BASE_TIME', 'base_time_ms'), ('RESULT_TIME', 'optimized_time_ms'),
                             ('SPEEDUP', 'speedup')]:
          match = re.search(r'^' + label + r': ([0-9.eE+-]+)(?: ms)?\s*$', output, re.M)
          if match:
            timing[field] = float(match[1])
        if len(timing) == 4 and (summary.get('timing_metric') != 'tpu_device_module_v1'
                                 or metric == 'tpu_device_module_v1'):
          baseline = ('pallaskernels' if re.search(
              r'^PERFORMANCE_BASELINE: pallaskernels\s*$', output, re.M) else 'provided_base')
          if summary.get('performance_baseline') == 'pallaskernels' and baseline != 'pallaskernels':
            continue
          timing['performance_baseline'] = baseline
          summary['timing'] = timing
  summary['passed'] = (
      not summary['worker_error'] and summary['timing'] is not None
      and [s['action'] for s in summary['stages']] == ['compilation_test', 'correctness_test', 'profile']
      and all(s['exit_code'] == 0 for s in summary['stages'])
      and bool(result['results'][-1].get('trace_tar_b64')))
  return summary
