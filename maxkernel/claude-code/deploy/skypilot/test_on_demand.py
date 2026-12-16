"""Offline lifecycle tests: no cloud allocation and no model API calls."""
import asyncio
import base64
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demand_worker
from demand_wire import decode, frames
from on_demand import Requests, clean_env, client, extract, save


@pytest.fixture
def requests(tmp_path):
  return Requests(tmp_path / 'kernel-run')


def request(requests, code="print('correct')"):
  return requests.prepare([{'action': 'correctness_test',
                            'payload': {'code': code, 'timeout': 180}}], 'iter2-correctness')


def test_transport_detects_missing_corrupt_and_wrong_request():
  result = {'request_id': 'abc', 'results': [{'exit_code': 0, 'output': 'correct'}]}
  lines = list(frames(result, 'abc'))
  prefixed = '\n'.join('(worker, pid=1) ' + line for line in lines)
  assert decode(prefixed, 'abc') == result
  assert decode(prefixed + '\n' + prefixed, 'abc') == result
  with pytest.raises(ValueError):
    decode('\n'.join(lines[:1] + lines[2:]), 'abc')
  with pytest.raises(ValueError):
    decode(prefixed.replace('CHUNK 0 ', 'CHUNK 0 AAAA'), 'abc')
  with pytest.raises(ValueError):
    decode(prefixed, 'wrong')


def test_upload_excludes_agent_secrets_and_deduplicates(requests, monkeypatch):
  monkeypatch.setenv('OPENAI_API_KEY', 'test-not-for-upload')
  monkeypatch.setenv('ANTHROPIC_API_KEY', 'second-secret')
  rid = request(requests)
  assert request(requests) == rid
  assert request(requests, "print('changed')") != rid
  directory = requests.directory(rid)
  for p in (directory / 'upload').rglob('*'):
    if p.is_file():
      assert 'test-not-for-upload' not in p.read_text()
      assert 'second-secret' not in p.read_text()
  assert not (directory / 'upload/codex_cli').exists()
  assert 'OPENAI_API_KEY' not in clean_env()
  envs = json.loads((directory / 'task.yaml').read_text())['envs']
  assert set(envs) == {'MAXKERNEL_DEMAND_CACHE_ROOT'}
  assert envs['MAXKERNEL_DEMAND_CACHE_ROOT'].startswith('/tmp/maxkernel-demand/')
  assert (directory / 'upload/.skyignore').is_file()
  with mock.patch('on_demand.bridge') as bridge:
    assert json.loads((directory / 'state.json').read_text())['status'] == 'prepared'
    bridge.assert_not_called()


def test_launch_poll_download_resume_is_one_job(requests, tmp_path):
  rid = request(requests)
  result = {'request_id': rid, 'hardware': {'device_kind': 'TPU v6 lite'},
            'results': [{'action': 'correctness_test', 'exit_code': 0, 'output': 'CORRECTNESS: True'}]}
  logs = tmp_path / 'run.log'
  logs.write_text('\n'.join(frames(result, rid)))
  calls = []
  statuses = iter(['PENDING', 'RUNNING', 'SUCCEEDED'])
  def bridge(directory, action, args, **kwargs):
    calls.append(action)
    return {'launch': lambda: {'request_id': 'sdk-123'},
            'resolve': lambda: {'job_id': 456},
            'status': lambda: {'statuses': [next(statuses)]},
            'logs': lambda: {'paths': [str(logs)]}}[action]()
  with mock.patch('on_demand.bridge', side_effect=bridge):
    assert requests.submit(rid)['job_id'] == 456
    assert Requests(requests.run).submit(rid)['job_id'] == 456
    assert requests.status(rid)['status'] == 'queued'
    assert requests.status(rid)['status'] == 'running'
    assert requests.status(rid)['status'] == 'completed'
    assert requests.result(rid, requests.run) == 0
    assert requests.status(rid)['status'] == 'completed'
  assert calls.count('launch') == calls.count('resolve') == 1


def test_uncertain_submission_is_never_repeated(requests):
  rid = request(requests)
  with mock.patch('on_demand.bridge', side_effect=subprocess.TimeoutExpired('sky', 600)) as bridge:
    with pytest.raises(RuntimeError, match='uncertain'):
      requests.submit(rid)
    with pytest.raises(RuntimeError, match='Uncertain'):
      Requests(requests.run).submit(rid)
    assert bridge.call_count == 1


def test_persisted_sdk_request_can_resolve_after_restart(requests):
  rid = request(requests)
  directory = requests.directory(rid)
  state = json.loads((directory / 'state.json').read_text())
  state['status'] = 'submitting'
  save(directory / 'state.json', state)
  save(directory / 'bridge-launch-output.json', {'request_id': 'persisted-sdk-id'})
  with mock.patch('on_demand.bridge', return_value={'job_id': 99}) as bridge:
    assert requests.submit(rid)['job_id'] == 99
    assert bridge.call_args.args[1] == 'resolve'


def test_cancel_is_scoped_and_cancelled_job_needs_no_result(requests):
  rid = request(requests)
  directory = requests.directory(rid)
  state = json.loads((directory / 'state.json').read_text())
  state.update(status='queued', job_id=12)
  save(directory / 'state.json', state)
  with mock.patch('on_demand.bridge', side_effect=[{}, {'statuses': ['CANCELLED']}]) as bridge:
    assert requests.cancel(rid)['status'] == 'cancelling'
    assert bridge.call_args.args[2] == {'job_id': 12}
    assert requests.status(rid)['status'] == 'cancelled'
  args = SimpleNamespace(run_dir=str(requests.run), add_tpu=None, queue=False, cancel_job='__ALL__')
  with pytest.raises(ValueError, match='explicit'):
    client(args)
  with pytest.raises(ValueError):
    requests.cancel('sky_' + '0' * 24)


def test_missing_result_is_retried_without_resubmission(requests, tmp_path):
  rid = request(requests)
  directory = requests.directory(rid)
  state = json.loads((directory / 'state.json').read_text())
  state.update(status='queued', job_id=12)
  save(directory / 'state.json', state)
  log = tmp_path / 'partial.log'
  log.write_text('worker has not flushed results')
  with mock.patch('on_demand.bridge', side_effect=[{'statuses': ['SUCCEEDED']}, {'paths': [str(log)]}]):
    with pytest.raises(RuntimeError, match='Incomplete'):
      requests.status(rid)
  assert not (directory / 'result.json').exists()
  assert json.loads((directory / 'state.json').read_text())['job_id'] == 12


@pytest.mark.parametrize('matching', [True, False])
def test_completed_job_can_use_persistent_result_file(requests, tmp_path, matching):
  rid = request(requests)
  directory = requests.directory(rid)
  state = json.loads((directory / 'state.json').read_text())
  state.update(status='queued', job_id=12)
  save(directory / 'state.json', state)
  action = json.loads((directory / 'upload/request.json').read_text())['stages'][0]['action']
  downloaded = tmp_path / 'persistent.json'
  save(downloaded, {'request_id': rid if matching else 'another-request',
                    'results': [{'action': action, 'exit_code': 0, 'output': ''}]})
  with mock.patch('on_demand.bridge', side_effect=[{'statuses': ['SUCCEEDED']},
      {'paths': [], 'result_path': str(downloaded)}]):
    if matching:
      assert requests.status(rid)['status'] == 'completed'
    else:
      with pytest.raises(RuntimeError, match='another request'):
        requests.status(rid)


def test_platform_success_does_not_hide_all_failed_autotune_trials(requests, tmp_path):
  rid = requests.prepare([{'action': 'autotune', 'payload': {
      'code_template': 'def benchmark(*args): return 1\n', 'search_space': {}, 'timeout': 60}}], 'sweep')
  directory = requests.directory(rid)
  state = json.loads((directory / 'state.json').read_text())
  state.update(status='queued', job_id=299)
  save(directory / 'state.json', state)
  downloaded = tmp_path / 'failed-trials.json'
  save(downloaded, {'request_id': rid, 'results': [{'action': 'autotune', 'exit_code': 0,
      'output': json.dumps({'all_results': [{'cfg': {}, 'exit_code': 1, 'output': 'ERROR'}]})}]})
  with mock.patch('on_demand.bridge', side_effect=[{'statuses': ['SUCCEEDED']},
      {'paths': [], 'result_path': str(downloaded)}]):
    assert requests.status(rid)['status'] == 'failed'


def test_platform_setup_failure_is_not_a_success_or_auto_retry(requests, tmp_path):
  rid = request(requests)
  directory = requests.directory(rid)
  state = json.loads((directory / 'state.json').read_text())
  state.update(status='queued', job_id=12)
  save(directory / 'state.json', state)
  log = tmp_path / 'setup.log'
  log.write_text('pip failed')
  with mock.patch('on_demand.bridge', side_effect=[{'statuses': ['FAILED_SETUP']}, {'paths': [str(log)]}]):
    assert requests.status(rid)['status'] == 'failed'
  with pytest.raises(RuntimeError, match='Platform job failed'):
    requests.result(rid, requests.run)


@pytest.mark.parametrize('name,link', [('../escape', False), ('/absolute', False), ('link', True)])
def test_artifact_traversal_and_links_rejected(tmp_path, name, link):
  buffer = io.BytesIO()
  with tarfile.open(fileobj=buffer, mode='w:gz') as archive:
    entry = tarfile.TarInfo(name)
    if link:
      entry.type, entry.linkname = tarfile.SYMTYPE, '/tmp/escape'
    archive.addfile(entry)
  with pytest.raises(ValueError):
    extract(base64.b64encode(buffer.getvalue()), tmp_path)


def test_queue_does_not_allocate_hardware(requests):
  args = SimpleNamespace(run_dir=str(requests.run), add_tpu=None, queue=True)
  with mock.patch('on_demand.bridge') as bridge:
    assert client(args) == 0
    bridge.assert_not_called()


def test_wait_timeout_retains_remote_job(requests):
  rid = request(requests)
  with mock.patch.object(requests, 'submit') as submit:
    with pytest.raises(TimeoutError, match='remote job retained'):
      requests.wait(rid, 0)
    submit.assert_called_once_with(rid)


def test_worker_stops_after_failed_gate_and_strips_llm_key(tmp_path, monkeypatch):
  calls = []
  class Response:
    def __init__(self, code, output):
      self.exit_code, self.output, self.error = code, output, None
    def model_dump(self):
      return {'exit_code': self.exit_code, 'output': self.output, 'error': None}
  async def execute(payload, name):
    calls.append(name)
    assert 'OPENAI_API_KEY' not in os.environ
    if name == 'hardware_probe':
      return Response(0, '{"device_kind":"TPU v6 lite","device_count":1}')
    return Response(1, 'compile failed')
  server = SimpleNamespace(CodeRequest=lambda **kw: kw, _execute_code_internal=execute)
  monkeypatch.setitem(sys.modules, 'server', SimpleNamespace(tpu_server=server))
  monkeypatch.setenv('OPENAI_API_KEY', 'local-only')
  monkeypatch.setenv('MAXKERNEL_PLATFORM_RUN_ID', 'test-isolated')
  monkeypatch.setenv('JAX_PLATFORMS', 'cpu')
  packet = {'request_id': 'test', 'stages': [
    {'action': 'compilation_test', 'payload': {'code': 'invalid'}},
    {'action': 'profile', 'payload': {'code': 'never executed'}}]}
  result = asyncio.run(demand_worker.execute(packet, tmp_path, tmp_path))
  assert calls == ['hardware_probe', 'compilation_test']
  assert result['results'][0]['exit_code'] == 1


@pytest.mark.parametrize('outcome,expected_exit', [
  ({'results': [{'action': 'compilation_test', 'exit_code': 0}]}, 0),
  ({'results': [{'action': 'compilation_test', 'exit_code': 1, 'error': 'lowering failed'}]}, 1),
  ({'results': []}, 1),
  ({'results': [{'action': 'profile', 'exit_code': 0}]}, 1),
  (RuntimeError('probe failed'), 1),
])
def test_worker_publishes_results_before_returning_platform_exit(tmp_path, monkeypatch, capsys,
                                                               outcome, expected_exit):
  import signal
  request_id = 'worker-exit-test'
  save(tmp_path / 'request.json', {'request_id': request_id, 'sha256': {},
       'execution_timeout_seconds': 60, 'stages': [{'action': 'compilation_test'}]})
  monkeypatch.setattr(demand_worker, '__file__', str(tmp_path / 'demand_worker.py'))
  monkeypatch.setenv('TPU_OUTPUT_DIR', str(tmp_path / 'output'))
  monkeypatch.setattr(signal, 'signal', mock.Mock())
  monkeypatch.setattr(signal, 'alarm', mock.Mock())
  async def execute(*args):
    if isinstance(outcome, Exception):
      raise outcome
    return {'request_id': request_id, **outcome}
  monkeypatch.setattr(demand_worker, 'execute', execute)
  assert demand_worker.main() == expected_exit
  persisted = json.loads((tmp_path / 'output/result.json').read_text())
  assert decode(capsys.readouterr().out, request_id) == persisted
  if isinstance(outcome, Exception):
    assert 'probe failed' in persisted['worker_error']
  else:
    assert persisted['results'] == outcome['results']


def test_final_evaluation_upload_pins_candidate_and_all_workload_files(requests, tmp_path):
  candidate = tmp_path / 'candidate.py'
  candidate.write_text('def computation(x): return x')
  rid = requests.prepare([{'action': 'final_evaluation', 'payload': {'timeout': 1800}}],
                         'final', {'candidate.py': candidate})
  data = json.loads((requests.directory(rid) / 'upload/request.json').read_text())
  assert 'candidate.py' in data['sha256']
  candidate.write_text('def computation(x): return x + 1')
  assert requests.prepare(data['stages'], 'final', {'candidate.py': candidate}) != rid
