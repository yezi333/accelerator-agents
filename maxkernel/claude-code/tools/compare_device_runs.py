"""Compare matched, completed on-demand runs using their final device measurements."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def summary(run):
  final = run / 'final_evaluation'
  result = json.loads((final / 'result.json').read_text())
  timing = result['timing']
  if (result['status'] != 'passed' or timing.get('metric') != 'tpu_device_module_v1'
      or timing.get('performance_baseline') != 'pallaskernels' or timing.get('unit') != 'us'):
    raise ValueError(f'Missing validated final device comparison in {final}')
  if hashlib.sha256((final / 'candidate.py').read_bytes()).hexdigest() != result['candidate_sha256']:
    raise ValueError(f'Candidate hash mismatch in {final}')
  medians = timing['device_latency_us']
  if any(not math.isfinite(medians[key]) or medians[key] <= 0 for key in ('agent', 'library')):
    raise ValueError(f'Invalid device median in {final}')
  hardware = result['hardware']
  state = json.loads((run / 'state.json').read_text())
  match = dict(case=result['case_id'], workload=result['jax_source_sha256'],
               device=hardware['device_kind'], devices=len(hardware['devices']),
               versions=hardware['versions'], validation=result['validation_scope'],
               iterations=state['max_iterations'])
  return match, dict(run=str(run), candidate=result['candidate_sha256'],
                     agent_us=medians['agent'], library_us=medians['library'],
                     library_speedup=medians['library']/medians['agent'],
                     hardware_requests=len(list((run/'hardware_requests').glob('*/state.json'))))


def compare(control, trial):
  setup, first = summary(control)
  other, second = summary(trial)
  if setup != other:
    raise ValueError('Incompatible runs: ' + ', '.join(k for k in setup if setup[k] != other[k]))
  return dict(setup=setup, control=first, trial=second,
              control_over_trial_device_time=first['agent_us']/second['agent_us'])


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('control', type=Path)
  parser.add_argument('trial', type=Path)
  args = parser.parse_args()
  print(json.dumps(compare(args.control, args.trial), indent=2))
