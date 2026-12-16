"""Local orchestration and portable profile tests; no API/TPU access."""
import gzip
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import tomllib

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import local_agent
import portable_profile
import run_local_batch
import sky_bridge
import xplane_loader
from on_demand import Requests, save


def test_client_cli_queue_routes_without_starting_tpu_server(tmp_path):
  root = Path(__file__).resolve().parents[2]
  result = subprocess.run([sys.executable, str(root / 'tools/tpu_client.py'), '--queue',
                           '--run_dir', str(tmp_path)], capture_output=True, text=True,
      env={**os.environ, 'MAXKERNEL_TPU_BACKEND': 'skypilot',
           'MAXKERNEL_SKYPILOT_PYTHON': '/must-not-be-called'}, timeout=5)
  assert result.returncode == 0, result.stderr
  assert json.loads(result.stdout) == []


def test_portable_profile_roundtrip_without_native_mac_extension(tmp_path, monkeypatch):
  pb = tmp_path / 'host.xplane.pb'
  pb.write_bytes(b'opaque test XSpace')
  events = [
    {'ph': 'M', 'pid': 1, 'name': 'process_name', 'args': {'name': '/device:TPU:0'}},
    {'ph': 'M', 'pid': 1, 'tid': 2, 'name': 'thread_name', 'args': {'name': 'XLA Modules'}},
    {'ph': 'X', 'pid': 1, 'tid': 2, 'name': 'jit_computation', 'ts': 900, 'dur': 99,
     'args': {'device_offset_ps': '123456000', 'device_duration_ps': '245400000'}},
  ]
  def convert(paths, tool, options):
    if tool == 'graph_viewer':
      return b'HloModule jit_computation', None
    return json.dumps({'traceEvents': events} if tool == 'trace_viewer' else {'mxu': 42}), None
  def names(paths):
    (pb.parent / 'jit_computation.hlo_proto.pb').write_bytes(b'HLO')
    return ['trace_viewer', 'graph_viewer']
  native = SimpleNamespace(xspace_to_tool_data=convert, xspace_to_tool_names=names)
  monkeypatch.setitem(sys.modules, 'xprof', SimpleNamespace())
  monkeypatch.setitem(sys.modules, 'xprof.convert', SimpleNamespace(raw_to_tool_data=native))
  portable_profile.export(pb)
  # After remote export, no native xprof installation is available locally.
  monkeypatch.setitem(sys.modules, 'xprof.convert', None)
  assert portable_profile.hlo_modules(pb) == ['jit_computation']
  text, _ = portable_profile.xspace_to_tool_data([str(pb)], 'graph_viewer',
      {'graph_viewer_options': {'module_name': 'jit_computation', 'type': 'long_txt'}})
  assert text == 'HloModule jit_computation'
  assert 'not raw XPlane' in portable_profile.manifest(pb)['planes_source']
  db = xplane_loader.load_into_sqlite(str(pb))
  # Device picoseconds survive export -> nanoseconds -> SQL picoseconds.
  assert db.execute('select offset_ps, duration_ps from events').fetchone() == (123456000, 245400000)
  db.close()
  pb.write_bytes(b'changed trace')
  with pytest.raises(ValueError, match='SHA256'):
    portable_profile.planes(pb)


def test_on_demand_roles_keep_full_workflow_and_sdk_access(tmp_path, monkeypatch):
  from codex_cli.prepare import prepare
  monkeypatch.setenv('MAXKERNEL_TPU_BACKEND', 'skypilot')
  home, metadata = prepare(tmp_path, Path(sys.executable), sandbox='workspace-write')
  config = tomllib.loads((home / 'config.toml').read_text())
  assert config['sandbox_workspace_write']['network_access'] is True
  assert str(Path.home() / '.sky') in config['sandbox_workspace_write']['writable_roots']
  for name in metadata['agents']:
    role = tomllib.loads((home / 'agents' / (name + '.toml')).read_text())
    assert 'Hardware execution policy' in role['developer_instructions']
    assert 'registered role: ' + name in role['developer_instructions']
    original = (home / 'agents' / (name + '.md')).read_text().split('---', 2)[2].lstrip()
    assert original in role['developer_instructions']


@pytest.mark.parametrize('valid,expected', [(False, 1), (True, 0)])
def test_completed_resume_checks_candidate_before_final_job(tmp_path, monkeypatch, valid, expected):
  monkeypatch.setattr(local_agent, 'ROOT', tmp_path)
  run = tmp_path / 'workspace/flash_attention'
  (run / 'codex_host').mkdir(parents=True)
  save(run / 'on_demand.json', {'prepared': True, 'job': 'saved.json', 'workload': str(tmp_path)})
  save(run / 'codex_host/status.json', {'status': 'completed'})
  monkeypatch.setattr(sys, 'argv', ['local_agent', '--resume', '--run-dir', str(run),
                                  '--sky-python', sys.executable])
  monkeypatch.delenv('OPENAI_API_KEY', raising=False)
  with mock.patch('openai_runtime.__main__.inspect_result', return_value={
      'status': 'completed', 'has_valid_candidate': valid}), \
      mock.patch('local_agent.final_evaluation', return_value=0) as final, \
      mock.patch('local_agent.subprocess.call') as agent:
    assert local_agent.main() == expected
    assert final.call_count == int(valid)
    agent.assert_not_called()


def test_batch_resume_and_hash_check(tmp_path, monkeypatch):
  monkeypatch.setattr(run_local_batch, 'ROOT', tmp_path)
  root = tmp_path / 'workspace/batch'
  run = root / 'flash_attention'
  run.mkdir(parents=True)
  save(run / 'on_demand.json', {'prepared': True})
  workload = tmp_path / 'bundle/case/pk_workload'
  workload.mkdir(parents=True)
  job = workload / 'job.json'
  job.write_text('{}')
  batch = tmp_path / 'bundle/batch.json'
  save(batch, {'cases': [{'config': 'flash_attention', 'code': 'case'}],
               'sha256': {'case/pk_workload/job.json': hashlib.sha256(b'{}').hexdigest()}})
  sky_python = tmp_path / 'sky-venv/bin/python'
  sky_python.parent.mkdir(parents=True)
  sky_python.symlink_to(sys.executable)
  monkeypatch.setattr(sys, 'argv', ['batch', '--batch', str(batch), '--run-root', str(root),
                                  '--sky-python', str(sky_python), '--prepare-only'])
  with mock.patch('run_local_batch.subprocess.call', return_value=0) as call:
    assert run_local_batch.main() == 0
    assert '--resume' in call.call_args.args[0]
    assert '--prepare-only' in call.call_args.args[0]
    assert '--job' not in call.call_args.args[0]
    command = call.call_args.args[0]
    assert command[command.index('--sky-python') + 1] == str(sky_python)
    job.write_text('{"changed":true}')
    with pytest.raises(SystemExit):
      run_local_batch.main()
    assert call.call_count == 1


def test_local_resume_preserves_sky_virtualenv_interpreter(tmp_path, monkeypatch):
  monkeypatch.setattr(local_agent, 'ROOT', tmp_path)
  monkeypatch.setenv('MAXKERNEL_SKYPILOT_PYTHON', 'test-isolated')
  run = tmp_path / 'workspace/kernel'
  run.mkdir(parents=True)
  save(run / 'on_demand.json', {'prepared': True, 'job': 'saved.json', 'workload': None})
  sky_python = tmp_path / 'sky-venv/bin/python'
  sky_python.parent.mkdir(parents=True)
  sky_python.symlink_to(sys.executable)
  monkeypatch.setattr(sys, 'argv', ['agent', '--run-dir', str(run), '--resume',
      '--sky-python', str(sky_python), '--prepare-only'])
  with mock.patch('local_agent.subprocess.call') as call:
    assert local_agent.main() == 0
    call.assert_not_called()
  assert os.environ['MAXKERNEL_SKYPILOT_PYTHON'] == str(sky_python)


def test_partial_multistage_result_is_failure_even_when_platform_succeeded(tmp_path):
  from demand_wire import frames
  requests = Requests(tmp_path)
  rid = requests.prepare([{'action': a, 'payload': {'code': 'pass'}}
      for a in ('compilation_test', 'correctness_test')], 'version1')
  state_path = requests.directory(rid) / 'state.json'
  state = json.loads(state_path.read_text())
  state.update(status='queued', job_id=123)
  save(state_path, state)
  log = tmp_path / 'task.log.gz'
  with gzip.open(log, 'wt') as target:
    target.write('\n'.join(frames({'request_id': rid, 'results': [
      {'action': 'compilation_test', 'exit_code': 0}]}, rid)))
  with mock.patch('on_demand.bridge', side_effect=[{'statuses': ['SUCCEEDED']}, {'paths': [str(log)]}]):
    assert requests.status(rid)['status'] == 'failed'


@pytest.mark.parametrize(('operation', 'file_status'), [
    ('launch', None), ('resolve', None), ('status', None),
    ('logs', 200), ('logs', 404), ('cancel', None)])
def test_sky_bridge_contract(tmp_path, monkeypatch, operation, file_status):
  args = {'yaml': 'task.yaml', 'name': 'test-flash-iter2', 'pool': 'shared-v6e',
          'request_id': 'sdk-request', 'job_id': 55, 'directory': str(tmp_path)}
  source, output = tmp_path / 'input.json', tmp_path / 'output.json'
  save(source, args)
  jobs = SimpleNamespace(launch=mock.Mock(return_value='sdk-request'),
      queue=mock.Mock(return_value='status-request'), cancel=mock.Mock(return_value='cancel-request'),
      tail_logs=mock.Mock())
  results = {'sdk-request': ([55], None), 'status-request': [
    {'status': SimpleNamespace(value='RUNNING'), 'job_name': args['name']}], 'cancel-request': None}
  fake = SimpleNamespace(Task=SimpleNamespace(from_yaml=lambda p: p), jobs=jobs, get=results.get)
  monkeypatch.setitem(sys.modules, 'sky', fake)
  download = mock.Mock()
  common = SimpleNamespace(FILE_UPLOAD_LOGS_DIR='~/sky_logs/file_uploads',
                           download_logs_from_api_server=download)
  monkeypatch.setitem(sys.modules, 'sky.client', SimpleNamespace(common=common))
  response = mock.Mock(status_code=file_status)
  response.iter_content.return_value = [b'{"request_id":', b'"test-result"}']
  file_request = mock.Mock(return_value=response)
  monkeypatch.setitem(sys.modules, 'sky.server', SimpleNamespace(
      common=SimpleNamespace(make_authenticated_request=file_request)))
  monkeypatch.setattr(sys, 'argv', ['bridge', operation, str(source), str(output)])
  sky_bridge.main()
  assert common.FILE_UPLOAD_LOGS_DIR == str(tmp_path / 'sky_logs/file_uploads')
  common.download_logs_from_api_server(['remote/log'])
  download.assert_called_once_with(['remote/log'], local_machine_prefix=str(tmp_path / 'sky_logs'))
  assert output.is_file()
  if operation == 'launch':
    jobs.launch.assert_called_once_with('task.yaml', name=args['name'], pool='shared-v6e')
  if operation == 'cancel':
    jobs.cancel.assert_called_once_with(job_ids=[55])
  if operation == 'logs':
    file_request.assert_called_once_with(
        'GET', '/tpu/jobs/55/files/result.json', stream=True, timeout=(15, 180))
    response.close.assert_called_once()
    if file_status == 200:
      result_file = tmp_path / 'job-55-result.json'
      assert json.loads(output.read_text()) == {'paths': [], 'result_path': str(result_file)}
      assert json.loads(result_file.read_text()) == {'request_id': 'test-result'}
      assert not result_file.with_suffix('.partial').exists()
      jobs.tail_logs.assert_not_called()
    else:
      assert json.loads(output.read_text()) == {'paths': [str(tmp_path / 'job-55.log')]}
      call = jobs.tail_logs.call_args.kwargs
      assert call['job_id'] == 55 and call['follow'] is False
      assert call['controller'] is False and 'tail' not in call
