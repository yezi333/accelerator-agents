"""Recompute per-case analytical roofs and bind decisions to candidate evidence."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile


def digest(path):
  return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
  return json.loads(path.read_text())


def write(path, value):
  with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as f:
    json.dump(value, f, indent=2, allow_nan=False)
    f.write('\n')
  os.replace(f.name, path)


def text(obj, key):
  if not isinstance(obj.get(key), str) or not obj[key].strip():
    raise ValueError(f'Missing {key}')
  return obj[key]


def roof(case):
  for key in ('workload', 'traffic_assumptions', 'hardware_source'):
    text(case, key)
  for key in ('flops', 'minimum_bytes', 'estimated_bytes', 'peak_flops_s', 'bandwidth_bytes_s'):
    value = case[key]
    if value is None:
      continue
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
      raise ValueError(f'Invalid {key}')
    if not value and key in ('peak_flops_s', 'bandwidth_bytes_s'):
      raise ValueError(f'Zero {key}')
  minimum, estimated = case['minimum_bytes'], case['estimated_bytes']
  if None not in (minimum, estimated) and estimated < minimum:
    raise ValueError('Estimated HBM traffic below compulsory traffic')
  def time_us(work, rate):
    return None if work is None or rate is None else work / rate * 1e6
  intensity = case['flops'] / estimated if case['flops'] is not None and estimated else None
  ridge = (case['peak_flops_s'] / case['bandwidth_bytes_s']
           if case['peak_flops_s'] and case['bandwidth_bytes_s'] else None)
  return dict(case, modeled_flops_per_byte=intensity, ridge_flops_per_byte=ridge,
              compute_us=time_us(case['flops'], case['peak_flops_s']),
              compulsory_hbm_us=time_us(minimum, case['bandwidth_bytes_s']),
              modeled_hbm_us=time_us(estimated, case['bandwidth_bytes_s']))


def model(iteration, candidate):
  plan = read(iteration / 'roofline.json')
  if not isinstance(plan['cases'], list) or not plan['cases']:
    raise ValueError('Provide one roofline entry per workload')
  for key in ('hypothesis', 'prediction', 'control', 'next_action'):
    text(plan, key)
  run = iteration.parent
  n = int(iteration.name.removeprefix('iter'))
  if n > 1:
    previous = run / f'iter{n-1}' / 'decision.json'
    if plan.get('previous_decision_sha256') != digest(previous):
      raise ValueError('Plan must reference the current previous decision')
  return dict(plan, cases=[roof(case) for case in plan['cases']],
              candidate_sha256=digest(candidate), harness_sha256=digest(run / 'test_kernel.py'),
              plan_sha256=digest(iteration / 'roofline.json'))


def close(iteration):
  outcome = read(iteration / 'verdict.json')
  for key in ('evidence', 'next_action'):
    text(outcome, key)
  if outcome.get('verdict') not in ('supported', 'refuted', 'inconclusive'):
    raise ValueError('Unknown hypothesis verdict')
  evaluation = outcome.get('evaluation')
  if evaluation is None:
    if outcome['verdict'] != 'inconclusive':
      raise ValueError('Missing hardware evaluation requires inconclusive verdict')
    entry = dict(outcome, iteration=iteration.name, timing=None)
  else:
    folder = (iteration / evaluation).resolve()
    if folder.parent != (iteration / 'hardware_evaluations').resolve():
      raise ValueError('Evaluation must belong to this iteration')
    data = read(folder / 'candidate_evaluation.json')
    inputs = model(iteration, iteration / 'optimized.py')
    snapshot = read(folder / 'roofline.json')
    if (inputs != snapshot or data['candidate_sha256'] != inputs['candidate_sha256']
        or data['harness_sha256'] != inputs['harness_sha256']):
      raise ValueError('Stale model, candidate or workload evidence')
    diagnosis_path = folder / 'diagnosis.json'
    diagnosis = read(diagnosis_path) if diagnosis_path.exists() else {}
    if diagnosis and (diagnosis.get('request_id') != data['request_id']
                      or diagnosis.get('candidate_sha256') != inputs['candidate_sha256']):
      raise ValueError('Diagnosis belongs to a different evaluation')
    if not data['passed'] and outcome['verdict'] != 'inconclusive':
      raise ValueError('Failed evaluation requires inconclusive verdict')
    entry = dict(outcome, iteration=iteration.name, request_id=data['request_id'],
                 timing=data['timing'] if data['passed'] else None, model=inputs,
                 diagnosis_status=diagnosis.get('status', 'unavailable'),
                 trace_sha256=diagnosis.get('trace_sha256'))
  write(iteration / 'decision.json', entry)
  return entry


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('iteration', type=Path)
  args = parser.parse_args()
  print(json.dumps(close(args.iteration), indent=2))
