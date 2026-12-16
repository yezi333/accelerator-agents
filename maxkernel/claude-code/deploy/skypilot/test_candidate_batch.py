"""Candidate identity, single-allocation gates, and resume safety."""
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demand_worker
from candidate_batch import prepare_candidate, evaluation_summary
from on_demand import Requests, save


@pytest.fixture
def candidate(tmp_path):
  run = tmp_path / 'run'
  path = run / 'iter1/optimized.py'
  path.parent.mkdir(parents=True)
  path.write_text('def computation(x, scale): return x * scale\n'
                  'def get_inputs(): raise AssertionError("candidate smoke inputs must not run")\n')
  (run / 'test_kernel.py').write_text(
      '_base_ns = {}\ndef get_inputs(): return [([7], [3])]\n'
      'def benchmark(*args): return 999\n'
      'def main():\n  assert opt_computation(7, 3) == 21\n')
  return Requests(run), path


def test_one_request_for_all_gates_and_resume_blocks_other_versions(candidate):
  requests, path = candidate
  rid, output = prepare_candidate(requests, path, 180)
  packet = json.loads((requests.directory(rid) / 'upload/request.json').read_text())
  assert [s['action'] for s in packet['stages']] == ['compilation_test', 'correctness_test', 'profile']
  assert packet['execution_timeout_seconds'] == 3 * 180 + 180
  calls = []
  def bridge(directory, action, args, **kwargs):
    calls.append(action)
    return {'request_id': 'sdk1'} if action == 'launch' else {'job_id': 25}
  with mock.patch('on_demand.bridge', side_effect=bridge):
    requests.submit(rid)
    again, directory = prepare_candidate(requests, path, 180)
    assert (again, directory) == (rid, output)
    requests.submit(again)
  assert calls == ['launch', 'resolve']
  path.write_text('def computation(x, scale): return x + scale\n')
  with pytest.raises(RuntimeError, match='Outstanding hardware request'):
    prepare_candidate(requests, path, 180)
  state_file = requests.directory(rid) / 'state.json'
  state = json.loads(state_file.read_text());state['status'] = 'completed';save(state_file, state)
  changed, changed_dir = prepare_candidate(requests, path, 180)
  assert changed != rid and changed_dir != output
  assert (output / 'candidate.py').read_text() != path.read_text()


def test_compilation_and_profile_use_full_harness_inputs_and_static_args(candidate, monkeypatch):
  requests, path = candidate
  _, directory = prepare_candidate(requests, path, 180)
  calls = []
  class Jit:
    def __init__(self, fn, static_argnums):
      self.fn, self.static_argnums = fn, static_argnums
    def lower(self, *args):
      assert args == (7, 3) and self.static_argnums == (1,)
      calls.append('lower')
      self.args = args
      return self
    def compile(self):
      return lambda x: self.fn(x, self.args[1])
  profiler = SimpleNamespace(ProfileOptions=SimpleNamespace,
      start_trace=lambda *a, **kw: calls.append('start'),
      stop_trace=lambda: calls.append('stop'),
      StepTraceAnnotation=lambda *a, **kw: mock.MagicMock())
  fake = SimpleNamespace(jit=Jit, block_until_ready=lambda x: calls.append(('ready', x)),
                         profiler=profiler)
  monkeypatch.setitem(sys.modules, 'jax', fake)
  exec((directory / 'compile.py').read_text(), {})
  exec((directory / 'profile_kernel.py').read_text(), {})
  assert calls.count('lower') == 2
  assert calls.count(('ready', 21)) == 8
  assert calls.count('start') == calls.count('stop') == 1
  assert calls.index('start') > calls.index(('ready', 21))


@pytest.mark.parametrize('failure', ['compilation_test', 'correctness_test', None])
def test_remote_stages_stop_before_invalid_measurements(candidate, monkeypatch, failure):
  requests, path = candidate
  rid, output = prepare_candidate(requests, path, 180)
  packet = json.loads((requests.directory(rid) / 'upload/request.json').read_text())
  actions = []
  async def execute(payload, action):
    actions.append(action)
    result = {'exit_code': int(action == failure), 'output': '{}', 'error': None}
    return SimpleNamespace(**result, model_dump=lambda: result)
  server = SimpleNamespace(CodeRequest=lambda **kw: kw, _execute_code_internal=execute)
  monkeypatch.setitem(sys.modules, 'server', SimpleNamespace(tpu_server=server))
  monkeypatch.setenv('MAXKERNEL_PLATFORM_RUN_ID', 'isolated')
  monkeypatch.setenv('JAX_PLATFORMS', 'cpu')
  result = asyncio.run(demand_worker.execute(packet, output, output))
  expected = ['compilation_test', 'correctness_test', 'profile']
  if failure:
    expected = expected[:expected.index(failure) + 1]
  assert actions == ['hardware_probe', *expected]
  assert [r['action'] for r in result['results']] == expected


def test_summary_needs_correctness_timing_and_profile_and_keeps_identity(candidate):
  requests, path = candidate
  rid, _ = prepare_candidate(requests, path, 180)
  result = {'request_id': rid, 'results': [
      {'action': 'compilation_test', 'exit_code': 0},
      {'action': 'correctness_test', 'exit_code': 0,
       'output': 'TIMING_METRIC: tpu_device_module_v1\nCORRECTNESS: True\nBASE_TIME: 2.0 ms\nRESULT_TIME: 1.0 ms\nSPEEDUP: 2.0\n'},
      {'action': 'profile', 'exit_code': 0, 'trace_tar_b64': 'test-trace'},
  ]}
  summary = evaluation_summary(requests.directory(rid), result)
  assert summary['passed'] and summary['timing']['optimized_time_ms'] == 1.0
  assert summary['timing']['metric'] == 'tpu_device_module_v1'
  output = result['results'][1]['output']
  result['results'][1]['output'] = output.replace('TIMING_METRIC: tpu_device_module_v1\n', '')
  assert not evaluation_summary(requests.directory(rid), result)['passed']
  result['results'][1]['output'] = output
  path.write_text('def computation(x, scale): return x\n')
  assert evaluation_summary(requests.directory(rid), result)['candidate_sha256'] == summary['candidate_sha256']
  result['results'][-1]['trace_tar_b64'] = None
  assert not evaluation_summary(requests.directory(rid), result)['passed']
  result['results'][-1]['trace_tar_b64'] = 'test-trace'
  result['results'][1]['output'] = 'CORRECTNESS: False\n'
  assert not evaluation_summary(requests.directory(rid), result)['passed']
