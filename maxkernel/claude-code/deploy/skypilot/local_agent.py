"""Run Codex on the local CPU host, dispatching finite TPU jobs on demand."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from on_demand import HERE, ROOT, Requests, save


def final_evaluation(run, workload):
  files = {'candidate.py': run / 'optimized.py'}
  for name in ('pk_evaluate.py', 'pk_adapters.py', 'pk_preflight.py'):
    files[name] = HERE / name
  for path in workload.rglob('*'):
    if path.is_file() and '__pycache__' not in path.parts and not path.name.startswith('.'):
      files['pk_workload/' + str(path.relative_to(workload))] = path
  requests = Requests(run)
  request_id = requests.prepare([{'action': 'final_evaluation', 'payload': {'timeout': 1800}}],
                                'final-evaluation', files)
  state = requests.wait(request_id, int(os.environ.get('MAXKERNEL_SKYPILOT_WAIT_SECONDS', '86400')))
  if state['status'] == 'cancelled':
    return 1
  code = requests.result(request_id, run)
  return code if state['status'] == 'completed' else 1


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--job', type=Path)
  parser.add_argument('--run-dir', type=Path, required=True)
  parser.add_argument('--sky-python', type=Path, required=True,
                      help='Python in the already logged-in launch_tpu/.venv')
  parser.add_argument('--codex', default='codex')
  parser.add_argument('--workload', type=Path, help='pk_workload directory for final three-way evaluation')
  parser.add_argument('--prepare-only', action='store_true')
  parser.add_argument('--resume', action='store_true')
  parser.add_argument('--reply-file', type=Path)
  args = parser.parse_args()
  run = args.run_dir.expanduser().resolve()
  if not run.is_relative_to(ROOT / 'workspace'):
    parser.error('run-dir must be under ' + str(ROOT / 'workspace'))
  if not args.sky_python.expanduser().is_file():
    parser.error('SkyPilot Python does not exist')
  # Persist transport settings without secrets, so resume never silently changes input.
  config_path = run / 'on_demand.json'
  if args.resume:
    config = json.loads(config_path.read_text())
    if args.job or args.workload:
      parser.error('Resume uses saved job/workload; do not replace them')
  else:
    if not args.job:
      parser.error('--job is required for a new run')
    config = {'job': str(args.job.resolve()),
              'workload': str(args.workload.resolve()) if args.workload else None}
  os.environ.update(MAXKERNEL_TPU_BACKEND='skypilot', MAXKERNEL_LOCAL_RUN_DIR=str(run),
                    # Resolving a venv's Python symlink discards its site-packages.
                    MAXKERNEL_SKYPILOT_PYTHON=str(args.sky_python.expanduser().absolute()))
  # The model runs on CPU. Remote workers set up their own isolated TPU runtime.
  os.environ['JAX_PLATFORMS'] = 'cpu'
  command = [sys.executable, '-m', 'codex_cli', '--run-dir', str(run), '--codex', args.codex,
             '--python', sys.executable, '--tpu-version', 'TPU v6e']
  if not args.resume or not config.get('prepared'):
    prepare = ['--resume'] if args.resume else ['--job', config['job']]
    code = subprocess.call(command + prepare + ['--dry-run'], cwd=ROOT)
    if (run / 'codex_host/request.json').exists():
      config['prepared'] = code == 0
      save(config_path, config)
    if code:
      return code
    save(run / 'tpu_config.json', {'mode': 'skypilot', 'tpu_version': 'TPU v6e',
                                  'tpu_spec_verified': False})
  if not args.resume:
    save(run / 'iteration_evidence_policy.json', {'version': 1})
  if args.prepare_only:
    print('Local agent prepared; no model API call and no TPU allocation.')
    return 0
  save(run / 'performance_policy.json', {
      'metric': 'tpu_device_module_v1', 'unit': 'us',
      'performance_baseline': 'pallaskernels',
      'ranking': 'device latency only', 'host_fallback': False})
  status_path = run / 'codex_host/status.json'
  status = json.loads(status_path.read_text()) if status_path.exists() else {}
  if status.get('status') != 'completed':
    if not os.environ.get('OPENAI_API_KEY'):
      parser.error('Set OPENAI_API_KEY in the local Terminal session')
    resume = command + ['--resume']
    if args.reply_file:
      resume += ['--reply-file', str(args.reply_file.resolve())]
    code = subprocess.call(resume, cwd=ROOT)
    if code:
      return code
  sys.path.insert(0, str(ROOT))
  from openai_runtime.__main__ import inspect_result
  checked = inspect_result(run)
  if checked['status'] != 'completed' or not checked.get('has_valid_candidate'):
    print('No completed, validated candidate; hardware final evaluation was not launched.', file=sys.stderr)
    return 1
  if config['workload']:
    return final_evaluation(run, Path(config['workload']))
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
