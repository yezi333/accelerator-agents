"""Finite TPU-only worker: execute a request, publish results, then exit."""
import asyncio
import base64
import hashlib
import io
import json
import os
import sys
import tarfile
import tempfile
import time
from pathlib import Path

from demand_wire import frames


def portable_traces(encoded):
  from portable_profile import export
  with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(encoded)), mode='r:gz') as archive:
      archive.extractall(root, filter='data')
    for path in root.rglob('*.xplane.pb'):
      export(path)
    result = io.BytesIO()
    with tarfile.open(fileobj=result, mode='w:gz') as archive:
      for path in sorted(root.iterdir()):
        archive.add(path, arcname=path.name)
    return base64.b64encode(result.getvalue()).decode()


async def execute(request, root, output):
  # The worker does not import/start an LLM runtime or require an LLM credential.
  for key in ('OPENAI_API_KEY', 'ANTHROPIC_API_KEY'):
    os.environ.pop(key, None)
  os.environ['MAXKERNEL_PLATFORM_RUN_ID'] = request['request_id']
  os.environ['JAX_PLATFORMS'] = 'tpu,cpu'
  if (root / 'pk_workload/case.json').exists():
    os.environ['MAXKERNEL_WORKLOAD_ROOT'] = str(root / 'pk_workload')
    os.environ['MAXKERNEL_PERFORMANCE_BASELINE'] = 'pallaskernels'
    os.environ['PYTHONPATH'] = str(root) + os.pathsep + os.environ.get('PYTHONPATH', '')
  sys.path.insert(0, str(root))
  from server import tpu_server
  tpu_server.PLATFORM_RUN_ID = request['request_id']
  # Discover hardware in a short-lived child. Initializing JAX in this parent
  # would retain the TPU lock and prevent candidate subprocesses from running.
  probe = await tpu_server._execute_code_internal(tpu_server.CodeRequest(
      code="import json, jax\nd = jax.devices('tpu')\n"
           "assert len(d) == 1 and 'v6' in d[0].device_kind.lower(), d\n"
           "print(json.dumps({'device_kind':d[0].device_kind,'device_count':len(d),'jax':jax.__version__}))\n",
      timeout=60), 'hardware_probe')
  if probe.exit_code:
    raise RuntimeError('TPU hardware probe failed: ' + str(probe.error))
  hardware = json.loads(probe.output.strip().splitlines()[-1])
  results = []
  for index, stage in enumerate(request['stages']):
    action = stage['action']
    print(f"[hardware] stage {index + 1}/{len(request['stages'])}: {action}", flush=True)
    if action == 'final_evaluation':
      if index != len(request['stages']) - 1:
        raise ValueError('Final evaluation must be the last hardware stage')
      from pk_evaluate import evaluate
      directory = output / 'final_evaluation'
      code = evaluate(root / 'pk_workload', root / 'candidate.py', directory)
      from portable_profile import export
      export_errors = []
      for path in directory.rglob('*.xplane.pb'):
        try:
          export(path)
        except Exception as exc:
          export_errors.append({'trace': str(path.relative_to(directory)), 'error': str(exc)})
      (directory / 'portable_export.json').write_text(json.dumps({'errors': export_errors}))
      buffer = io.BytesIO()
      with tarfile.open(fileobj=buffer, mode='w:gz') as archive:
        archive.add(directory, arcname='final_evaluation')
      result = {'exit_code': code or int(bool(export_errors)),
                'output': (directory / 'result.json').read_text(),
                'error': json.dumps(export_errors) if export_errors else None,
                'artifacts_tar_b64': base64.b64encode(buffer.getvalue()).decode()}
    elif action == 'autotune':
      payload = tpu_server.AutotuneRequest(**stage['payload'])
      result = (await tpu_server._execute_autotune_internal(payload)).model_dump()
    elif action in ('compilation_test', 'correctness_test', 'performance_test', 'profile'):
      payload = tpu_server.CodeRequest(**stage['payload'])
      result = (await tpu_server._execute_code_internal(payload, action)).model_dump()
    else:
      raise ValueError('Unsupported hardware action: ' + action)
    if result.get('trace_tar_b64'):
      try:
        result['trace_tar_b64'] = portable_traces(result['trace_tar_b64'])
      except Exception as exc:
        # Retain raw traces and original stdout even if Linux export fails.
        result['error'] = (result.get('error') or '') + f'\nPortable profile export failed: {exc}'
        result['exit_code'] = result['exit_code'] or 1
    results.append({'action': action, **result})
    # Fail fast; later measurements must not run after a failed prerequisite.
    if result['exit_code']:
      break
  return {'request_id': request['request_id'], 'hardware': hardware, 'results': results}


def main():
  root = Path(__file__).resolve().parent
  request = json.loads((root / 'request.json').read_text())
  for relative, expected in request['sha256'].items():
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
      raise ValueError('Worker upload checksum mismatch: ' + relative)
  output = Path(os.environ['TPU_OUTPUT_DIR'])
  output.mkdir(parents=True, exist_ok=True)
  started = time.monotonic()
  try:
    # Also covers imports/hardware discovery/final evaluation, not only subprocess timeouts.
    import signal
    def expired(signum, frame):
      raise TimeoutError('Hardware worker execution budget exhausted')
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(request['execution_timeout_seconds'])
    result = asyncio.run(execute(request, root, output))
  except Exception as exc:
    result = {'request_id': request['request_id'], 'results': [],
              'worker_error': f'{type(exc).__name__}: {exc}'}
  finally:
    signal.alarm(0)
  result['execution_seconds'] = time.monotonic() - started
  (output / 'result.json').write_text(json.dumps(result) + '\n')
  for line in frames(result, request['request_id']):
    print(line, flush=True)
  # Publish diagnostics first, then reflect workload failure in the platform
  # status too. A successful transport is not a successful compilation/test.
  results = result.get('results', [])
  ok = (not result.get('worker_error')
        and [item['action'] for item in results] == [stage['action'] for stage in request['stages']]
        and bool(results) and all(item['exit_code'] == 0 for item in results))
  return 0 if ok else 1


if __name__ == '__main__':
  raise SystemExit(main())
