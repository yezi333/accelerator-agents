"""Run a hotspot batch locally; only hardware requests enter the TPU queue."""
import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from on_demand import HERE, ROOT, save


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--batch', type=Path, required=True, help='Prepared workdir/batch.json')
  parser.add_argument('--run-root', type=Path, required=True)
  parser.add_argument('--sky-python', type=Path, required=True)
  parser.add_argument('--codex', default='codex')
  parser.add_argument('--prepare-only', action='store_true')
  parser.add_argument('--kernels', nargs='+', help='Optional subset of the prepared batch')
  args = parser.parse_args()
  batch_file = args.batch.resolve()
  manifest = json.loads(batch_file.read_text())
  cases = manifest['cases']
  if args.kernels:
    if set(args.kernels) - {c['config'] for c in cases}:
      parser.error('Unknown kernels in batch selection')
    cases = [c for c in cases if c['config'] in args.kernels]
  # Validate exactly the workload files consumed by the new local runner.
  # Legacy uploaded agent/tool copies are deliberately not executed.
  for case in cases:
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', case['config']):
      parser.error('Invalid kernel identifier')
    workload = (batch_file.parent / case['code'] / 'pk_workload').resolve()
    if not workload.is_relative_to(batch_file.parent) or not workload.is_dir():
      parser.error('Invalid workload path')
    prefix = str(workload.relative_to(batch_file.parent)) + '/'
    for relative in manifest.get('sha256', {}):
      if relative.startswith(prefix) and not (batch_file.parent / relative).is_file():
        parser.error('Missing workload file: ' + relative)
    for path in workload.rglob('*'):
      if not path.is_file() or '__pycache__' in path.parts or path.name.startswith('.'):
        continue
      key = str(path.relative_to(batch_file.parent))
      if hashlib.sha256(path.read_bytes()).hexdigest() != manifest.get('sha256', {}).get(key):
        parser.error('Workload checksum mismatch: ' + key)
  run_root = args.run_root.resolve()
  if not run_root.is_relative_to(ROOT / 'workspace'):
    parser.error('run-root must be under ' + str(ROOT / 'workspace'))
  run_root.mkdir(parents=True, exist_ok=True)
  with (run_root / 'local-batch.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    results = []
    for case in cases:
      run = run_root / case['config']
      code = (batch_file.parent / case['code']).resolve()
      if not code.is_relative_to(batch_file.parent):
        raise ValueError('Batch code path escapes bundle')
      command = [sys.executable, str(HERE / 'local_agent.py'), '--run-dir', str(run),
                 '--sky-python', str(args.sky_python.expanduser().absolute()), '--codex', args.codex]
      if (run / 'on_demand.json').exists():
        command += ['--resume']
      else:
        command += ['--job', str(code / 'pk_workload/job.json'),
                    '--workload', str(code / 'pk_workload')]
      if args.prepare_only:
        command += ['--prepare-only']
      entry = {'kernel': case['config'], 'run_dir': str(run), 'status': 'running'}
      save(run_root / 'batch-status.json', {'cases': results + [entry]})
      print(f'[local batch] {case["config"]}', flush=True)
      result = subprocess.call(command, cwd=ROOT, env=os.environ.copy())
      entry.update(exit_code=result, status='prepared' if args.prepare_only and not result
                   else 'completed' if not result else 'needs_input' if result == 2 else 'failed')
      results.append(entry)
      save(run_root / 'batch-status.json', {'cases': results})
      if result in (2, 130) or result < 0:
        return result if result > 0 else 130
    return 0 if all(r['exit_code'] == 0 for r in results) else 1


if __name__ == '__main__':
  raise SystemExit(main())
