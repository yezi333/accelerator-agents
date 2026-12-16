"""Persistent, run-scoped hardware requests; no TPU allocation while agents think."""
import base64
import fcntl
import getpass
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from demand_wire import decode

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TERMINAL = {'SUCCEEDED', 'FAILED', 'FAILED_SETUP', 'FAILED_PRECHECKS',
            'FAILED_NO_RESOURCE', 'FAILED_CONTROLLER', 'CANCELLED'}


def save(path, value):
  temporary = path.with_suffix('.tmp')
  temporary.write_text(json.dumps(value, indent=2) + '\n')
  temporary.replace(path)


def clean_env():
  return {k: v for k, v in os.environ.items()
          if k not in ('OPENAI_API_KEY', 'ANTHROPIC_API_KEY')}


def bridge(directory, operation, args, timeout=180):
  source = directory / f'bridge-{operation}-input.json'
  target = directory / f'bridge-{operation}-output.json'
  save(source, args)
  target.unlink(missing_ok=True)
  python = os.environ.get('MAXKERNEL_SKYPILOT_PYTHON', sys.executable)
  with (directory / f'bridge-{operation}.log').open('a') as log:
    subprocess.run([python, str(HERE / 'sky_bridge.py'), operation, str(source), str(target)],
                   env=clean_env(), stdout=log, stderr=log, check=True, timeout=timeout)
  return json.loads(target.read_text())


def extract(encoded, destination):
  destination = Path(destination).resolve()
  destination.mkdir(parents=True, exist_ok=True)
  with tarfile.open(fileobj=io.BytesIO(base64.b64decode(encoded)), mode='r:gz') as archive:
    for member in archive.getmembers():
      if not (member.isfile() or member.isdir()):
        raise ValueError('Only regular files/directories allowed in hardware artifacts')
      if not (destination / member.name).resolve().is_relative_to(destination):
        raise ValueError('Artifact path escapes destination')
    archive.extractall(destination, filter='data')


class Requests:
  def __init__(self, run):
    self.run = Path(run).resolve()
    self.root = self.run / 'hardware_requests'
    self.root.mkdir(parents=True, exist_ok=True)

  def directory(self, request_id):
    if not re.fullmatch(r'sky_[0-9a-f]{24}', request_id):
      raise ValueError('Invalid hardware request ID')
    path = self.root / request_id
    if not (path / 'state.json').is_file():
      raise ValueError('Request does not belong to this local run')
    return path

  def prepare(self, stages, label, extra_files=None):
    if not stages:
      raise ValueError('At least one hardware stage is required')
    # Framework sweeps must use the same device-only scorer as candidate gates.
    stages = json.loads(json.dumps(stages))
    for stage in stages:
      if stage['action'] == 'autotune':
        sys.path.insert(0, str(ROOT / 'tools'))
        from assemble_test_harness import with_device_timing
        stage['payload']['code_template'] = with_device_timing(stage['payload']['code_template'])
    for stage in stages:
      if stage['action'] not in ('compilation_test', 'correctness_test', 'performance_test',
                                  'profile', 'autotune', 'final_evaluation'):
        raise ValueError('Unknown hardware action')
      for key in ('timeout', 'total_timeout'):
        value = stage['payload'].get(key, 600)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
          raise ValueError('Hardware timeouts must be positive integers')
    sources = {name: HERE / name for name in (
      'demand_worker.py', 'demand_wire.py', 'demand-requirements.txt', 'setup_demand.sh')}
    sources['server/tpu_server.py'] = ROOT / 'server/tpu_server.py'
    sources['portable_profile.py'] = ROOT / 'tools/portable_profile.py'
    sources['device_timing.py'] = ROOT / 'tools/device_timing.py'
    from pallas_baseline import workload_sources
    sources.update(workload_sources(self.run))
    sources.update(extra_files or {})
    for name in sources:
      if Path(name).is_absolute() or '..' in Path(name).parts:
        raise ValueError('Invalid uploaded dependency path')
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in sources.items()}
    content = {'stages': stages, 'sha256': hashes, 'label': label}
    digest = hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
    request_id = 'sky_' + digest[:24]
    directory = self.root / request_id
    directory.mkdir(exist_ok=True)
    with (directory / 'lock').open('a') as lock:
      fcntl.flock(lock, fcntl.LOCK_EX)
      if (directory / 'state.json').exists():
        return request_id
      upload = directory / 'upload'
      upload.mkdir(exist_ok=True)
      # This is an explicit dependency snapshot. Do not let the SDK inspect
      # the enclosing repository's git metadata from the agent sandbox.
      (upload / '.skyignore').write_text('.git/\n__pycache__/\n')
      for name, source in sources.items():
        target = upload / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
      budget = sum(stage['payload'].get('total_timeout', stage['payload'].get('timeout', 600))
                   for stage in stages) + 180
      content.update(request_id=request_id, execution_timeout_seconds=budget)
      save(upload / 'request.json', content)
      user = re.sub('[^a-zA-Z0-9_-]', '-', os.environ.get('USERNAME', getpass.getuser()))
      name = re.sub('[^a-zA-Z0-9-]', '-', f'{user}-{self.run.name}-{label}')[:50]
      name = name.rstrip('-') + '-' + digest[:12]
      task = {'name': name, 'resources': {'accelerators': 'tpu-v6e-1', 'use_spot': False},
              'workdir': str(upload), 'run': f'timeout {budget + 3600} bash setup_demand.sh'}
      task['envs'] = {'MAXKERNEL_DEMAND_CACHE_ROOT': f'/tmp/maxkernel-demand/{user}'}
      # JSON is valid YAML; upload contains only worker dependencies and request code.
      save(directory / 'task.yaml', task)
      save(directory / 'state.json', {'request_id': request_id, 'name': name,
           'status': 'prepared', 'created_at': time.time(), 'label': label,
           'payload_sha256': digest, 'execution_timeout_seconds': budget})
    return request_id

  def submit(self, request_id):
    directory = self.directory(request_id)
    with (directory / 'lock').open('a') as lock:
      fcntl.flock(lock, fcntl.LOCK_EX)
      state = json.loads((directory / 'state.json').read_text())
      if state['status'] == 'prepared':
        state.update(status='submitting', submitted_at=time.time())
        save(directory / 'state.json', state)
        try:
          reply = bridge(directory, 'launch', {'yaml': str(directory / 'task.yaml'),
              'name': state['name'], 'pool': os.environ.get('MAXKERNEL_SKYPILOT_POOL', 'shared-v6e')},
              timeout=600)
          state.update(sky_request_id=reply['request_id'], status='submitted')
          save(directory / 'state.json', state)
        except Exception:
          # A transport failure does not prove that the server rejected the launch.
          # Keep the intent and unique name. Never submit it again implicitly.
          raise RuntimeError(f'Submission outcome uncertain for {state["name"]}; '
                             'check platform queue and use --adopt-job. No resubmission.') from None
      if state['status'] == 'submitting':
        reply = directory / 'bridge-launch-output.json'
        if reply.exists():
          state.update(sky_request_id=json.loads(reply.read_text())['request_id'], status='submitted')
        else:
          raise RuntimeError('Uncertain submission: reconcile saved job name; do not resubmit')
      if 'job_id' not in state:
        reply = bridge(directory, 'resolve', {'request_id': state['sky_request_id']}, timeout=600)
        state.update(job_id=reply['job_id'], status='queued')
      save(directory / 'state.json', state)
      return state

  def status(self, request_id):
    directory = self.directory(request_id)
    with (directory / 'lock').open('a') as lock:
      fcntl.flock(lock, fcntl.LOCK_EX)
      state = json.loads((directory / 'state.json').read_text())
      if state.get('status') in ('completed', 'failed', 'cancelled'):
        return state
      if 'job_id' not in state:
        return state
      statuses = bridge(directory, 'status', {'job_id': state['job_id']})['statuses']
      if not statuses:
        raise RuntimeError('Platform returned no task status; retain existing request')
      state['platform_statuses'] = statuses
      state['checked_at'] = time.time()
      if all(s == 'CANCELLED' for s in statuses):
        state.update(status='cancelled', finished_at=time.time())
        save(directory / 'state.json', state)
        return state
      if 'RUNNING' in statuses and 'first_observed_running_at' not in state:
        state['first_observed_running_at'] = time.time()
      if all(s in TERMINAL for s in statuses):
        # Even a failed worker may have published useful structured diagnostics.
        downloaded = bridge(directory, 'logs', {'job_id': state['job_id'],
                       'directory': str(directory / 'logs')}, timeout=300)
        paths = downloaded['paths']
        files = []
        for name in paths:
          path = Path(name).expanduser()
          files.extend([path] if path.is_file() else [p for p in path.rglob('*') if p.is_file()])
        def read_log(path):
          if path.suffix == '.gz':
            with gzip.open(path, 'rt', errors='replace') as source:
              return source.read()
          return path.read_text(errors='replace')
        text = '\n'.join(read_log(path) for path in files)
        try:
          if downloaded.get('result_path'):
            result = json.loads(Path(downloaded['result_path']).read_text())
            if result.get('request_id') != request_id:
              raise ValueError('Downloaded result belongs to another request')
          else:
            result = decode(text, request_id)
        except ValueError as exc:
          if any(s != 'SUCCEEDED' for s in statuses):
            save(directory / 'result.json', {'request_id': request_id, 'results': [],
                 'worker_error': 'Platform job failed before publishing a complete result: '
                                 + ','.join(statuses)})
            state.update(status='failed', finished_at=time.time())
            save(directory / 'state.json', state)
            return state
          # Retriable log-fetch failure: keep platform ID and do not cache an empty success.
          save(directory / 'state.json', state)
          raise RuntimeError(str(exc) + '; see downloaded logs / TPU_OUTPUT_DIR/result.json') from None
        save(directory / 'result.json', result)
        expected = json.loads((directory / 'upload/request.json').read_text())['stages']
        ok = (not result.get('worker_error')
              and [x['action'] for x in result.get('results', [])] == [x['action'] for x in expected]
              and all(x['exit_code'] == 0 for x in result['results']))
        for stage_result in result.get('results', []):
          if stage_result['action'] == 'autotune' and stage_result['exit_code'] == 0:
            trials = json.loads(stage_result.get('output') or '{}').get('all_results', [])
            ok = ok and any(t.get('exit_code') == 0 and 'CORRECTNESS: True' in t.get('output', '')
                            for t in trials)
        from candidate_batch import evaluation_summary
        summary = evaluation_summary(directory, result)
        if summary is not None:
          ok = ok and summary['passed']
        state.update(status='completed' if ok and all(s == 'SUCCEEDED' for s in statuses) else 'failed',
                     finished_at=time.time())
      else:
        state['status'] = 'running' if 'RUNNING' in statuses else 'queued'
      save(directory / 'state.json', state)
      return state

  def wait(self, request_id, wait_seconds):
    self.submit(request_id)
    deadline = time.monotonic() + wait_seconds
    failures = 0
    while time.monotonic() < deadline:
      try:
        state = self.status(request_id)
        failures = 0
      except (subprocess.SubprocessError, OSError, RuntimeError) as exc:
        failures += 1
        print(f'[hardware] status/download retry {failures}: {type(exc).__name__}', flush=True)
        if failures >= 5:
          raise RuntimeError(f'Status unavailable; resume --check_job {request_id}. '
                             'Existing remote job is retained; no resubmission.') from None
        time.sleep(5)
        continue
      print(f'[hardware] {request_id} platform_job={state["job_id"]} '
            f'status={state["status"]} elapsed_since_submit={time.time()-state["submitted_at"]:.0f}s', flush=True)
      if state['status'] in ('completed', 'failed', 'cancelled'):
        return state
      time.sleep(min(30, max(0, deadline - time.monotonic())))
    raise TimeoutError(f'Local queue/wait budget reached; remote job retained. '
                       f'Resume --check_job {request_id}, or explicitly cancel this request.')

  def cancel(self, request_id):
    directory = self.directory(request_id)
    with (directory / 'lock').open('a') as lock:
      fcntl.flock(lock, fcntl.LOCK_EX)
      state = json.loads((directory / 'state.json').read_text())
      if state['status'] in ('completed', 'failed', 'cancelled'):
        return state
      if 'job_id' not in state:
        raise ValueError('Resolve/adopt platform ID before cancelling an uncertain submission')
      bridge(directory, 'cancel', {'job_id': state['job_id']})
      state['status'] = 'cancelling'
      save(directory / 'state.json', state)
      return state

  def result(self, request_id, destination):
    directory = self.directory(request_id)
    result = json.loads((directory / 'result.json').read_text())
    from candidate_batch import evaluation_summary
    summary = evaluation_summary(directory, result)
    if summary is not None:
      Path(destination).mkdir(parents=True, exist_ok=True)
      save(Path(destination) / 'candidate_evaluation.json', summary)
      print('Candidate evaluation:', Path(destination) / 'candidate_evaluation.json')
      print('Candidate SHA256:', summary['candidate_sha256'])
    if result.get('worker_error'):
      raise RuntimeError(result['worker_error'])
    print('Hardware:', json.dumps(result.get('hardware', {})))
    if result.get('hardware'):
      save(self.run / 'tpu_config.json', {'mode': 'skypilot', 'tpu_version': 'TPU v6e',
           'tpu_spec': result['hardware'], 'tpu_spec_verified': True})
    for item in result['results']:
      if item.get('trace_tar_b64'):
        profile = Path(destination) / 'profile'
        extract(item['trace_tar_b64'], profile)
        if summary is not None and item['action'] == 'profile':
          sys.path.insert(0, str(ROOT / 'tools'))
          from analyze_trace import analyze_trace
          captures = sorted(profile.rglob('*.xplane.pb'))
          diagnosis = {'candidate_sha256': summary['candidate_sha256'],
                       'request_id': request_id, 'status': 'unavailable'}
          try:
            if len(captures) != 1:
              raise ValueError(f'Expected one candidate profile, found {len(captures)}')
            diagnosis.update(analyze_trace(captures[0], summary.get('expected_profile_calls')))
            diagnosis['status'] = 'observed'
          except (OSError, ValueError, KeyError, ImportError) as exc:
            diagnosis['reason'] = str(exc)
          save(Path(destination) / 'diagnosis.json', diagnosis)
        print('Profile Directory:', profile)
        for path in sorted(profile.rglob('*.xplane.pb')):
          print('Local XPlane Trace File:', path)
      if item.get('artifacts_tar_b64'):
        extract(item['artifacts_tar_b64'], destination)
      print(f'Action: {item["action"]}\nExit Code: {item["exit_code"]}')
      if item.get('error'):
        print('STDERR:\n' + item['error'])
      print('STDOUT:\n' + item.get('output', ''))
    if summary is not None and not summary['passed']:
      return 1
    return 0 if result['results'] and all(x['exit_code'] == 0 for x in result['results']) else 1


def client(args):
  run = args.run_dir or os.environ.get('MAXKERNEL_LOCAL_RUN_DIR')
  if not run:
    raise ValueError('On-demand backend requires --run_dir or MAXKERNEL_LOCAL_RUN_DIR')
  requests = Requests(run)
  if args.add_tpu:
    raise ValueError('SkyPilot pool selection uses MAXKERNEL_SKYPILOT_POOL')
  if args.queue:
    print(json.dumps([json.loads(p.read_text()) for p in requests.root.glob('*/state.json')], indent=2))
    return 0
  if args.cancel_job:
    if args.cancel_job == '__ALL__':
      raise ValueError('On-demand cancellation requires an explicit request ID; no global cancellation')
    print(json.dumps(requests.cancel(args.cancel_job), indent=2))
    return 0
  if args.check_job:
    request_id = args.check_job
    requests.submit(request_id)
    state = requests.status(request_id)
  else:
    if not args.action or not args.code_file:
      raise ValueError('Specify hardware action and code_file')
    path = Path(args.code_file).resolve()
    code = path.read_text()
    default_output = path.parent
    if args.action == 'evaluate_candidate':
      from candidate_batch import prepare_candidate
      request_id, default_output = prepare_candidate(requests, path, args.timeout)
    elif args.action == 'autotune':
      payload = json.loads(code)
      payload.setdefault('timeout', 120)
      payload.setdefault('total_timeout', max(args.timeout, 1800))
    else:
      payload = {'code': code, 'timeout': max(args.timeout, 180)}
    if args.action != 'evaluate_candidate':
      label = f'{path.parent.name}-{args.action}'
      request_id = requests.prepare([{'action': args.action, 'payload': payload}], label)
    directory = requests.directory(request_id)
    with (directory / 'lock').open('a') as lock:
      fcntl.flock(lock, fcntl.LOCK_EX)
      state = json.loads((directory / 'state.json').read_text())
      state['output_dir'] = str(Path(args.output_dir or default_output).resolve())
      save(directory / 'state.json', state)
    state = requests.submit(request_id) if args.submit_only else requests.wait(
      request_id, int(os.environ.get('MAXKERNEL_SKYPILOT_WAIT_SECONDS', '86400')))
  print(f'Job ID: {request_id}\nStatus: {state["status"]}\nPlatform Job ID: {state.get("job_id")}')
  if state['status'] in ('completed', 'failed') and (requests.directory(request_id) / 'result.json').exists():
    destination = args.output_dir or state.get('output_dir', run)
    code = requests.result(request_id, destination)
    return code if state['status'] == 'completed' else 1
  if state['status'] == 'cancelled':
    return 1
  return 0  # Queued/running is not a failed hardware execution.


if __name__ == '__main__':
  import argparse
  parser = argparse.ArgumentParser(description='Reconcile an interrupted on-demand launch')
  parser.add_argument('--run-dir', type=Path, required=True)
  parser.add_argument('--request-id', required=True)
  parser.add_argument('--adopt-job', type=int, required=True)
  options = parser.parse_args()
  requests = Requests(options.run_dir)
  directory = requests.directory(options.request_id)
  with (directory / 'lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    state = json.loads((directory / 'state.json').read_text())
    if state['status'] != 'submitting' or 'job_id' in state:
      raise ValueError('Only an unresolved submission may adopt a platform job')
    platform = bridge(directory, 'status', {'job_id': options.adopt_job})
    if state['name'] not in platform['names']:
      raise ValueError('Platform job name does not match this saved submission')
    state.update(job_id=options.adopt_job, status='queued')
    save(directory / 'state.json', state)
  print('Bound existing job; no new job submitted.')
