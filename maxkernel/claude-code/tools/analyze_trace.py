"""Describe visible SyncWait and scope intervals inside complete TPU calls."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
import sys

import portable_profile


def union_length(intervals):
  total = 0
  end = -math.inf
  for left, right in sorted(intervals):
    total += max(0, right - max(left, end))
    end = max(end, right)
  return total


def interval(event):
  # Compare all tracks in the trace-viewer clock domain (microseconds).
  left, duration = event['ts'], event['dur']
  if not math.isfinite(left) or not math.isfinite(duration) or duration <= 0:
    raise ValueError('Invalid complete-event interval')
  return left, left + duration


def diagnose(trace, expected_calls=None, counter_pattern=None):
  events = trace['traceEvents']
  metadata = [e for e in events if e.get('ph') == 'M']
  devices = {e['pid'] for e in metadata if e.get('name') == 'process_name'
             and e['args']['name'].startswith('/device:TPU:')}
  if len(devices) != 1:
    raise ValueError('Select a capture from one TPU device')
  tracks = {e['tid']: e['args']['name'] for e in metadata
            if e['pid'] in devices and e.get('name') == 'thread_name'}
  module_tracks = [tid for tid, name in tracks.items() if name == 'XLA Modules']
  if len(module_tracks) != 1:
    raise ValueError('Ambiguous XLA Modules track')
  device_events = [e for e in events if e.get('pid') in devices]
  if any(e.get('tid') in module_tracks and e.get('ph') in ('B', 'E')
         for e in device_events):
    raise ValueError('Incomplete or unsupported module boundaries')
  modules = sorted((interval(e), e['name']) for e in device_events
                   if e.get('tid') == module_tracks[0] and e.get('ph') == 'X')
  if not modules or (expected_calls is not None and len(modules) != expected_calls):
    raise ValueError('Incomplete module population')
  if any(a[0][1] > b[0][0] for a, b in zip(modules, modules[1:])):
    raise ValueError('Overlapping module calls')
  waits, scopes, counters = [], [], {}
  counter_names = set()
  selected = re.compile(counter_pattern, re.I) if counter_pattern else None
  for e in device_events:
    name, track = e.get('name', ''), tracks.get(e.get('tid'), '')
    args = e.get('args', {})
    if 'counter_value' in args:
      key = (track, name, args.get('performance_counter_id'))
      counter_names.add(key)
      if not selected or not selected.search(name):
        continue
      counter = counters.setdefault(key, dict(name=name, track=track,
          id=key[2], description=args.get('performance_counter_description'),
          unit=args.get('unit'), sets=args.get('performance_counter_sets'),
          scope='device capture', samples=[]))
      counter['samples'].append([e.get('ts'), args['counter_value']])
    elif e.get('ph') == 'X' and e.get('dur', 0) > 0:
      if 'SyncWait' in name and 'Sync' in track:
        waits.append(interval(e))
      elif track == 'Framework Name Scope':
        scopes.append((interval(e), name))
  rows = []
  for (left, right), module in modules:
    visible = [(max(left, a), min(right, b)) for a, b in waits if a < right and b > left]
    duration = right - left
    by_name = {}
    partial = set()
    for (a, b), name in scopes:
      if a < right and b > left:
        if a < left or b > right:
          partial.add(name)
        by_name.setdefault(name, []).append((max(left, a), min(right, b)))
    rows.append(dict(module=module, start_us=left, duration_us=duration,
        sync_wait_coverage=union_length(visible)/duration if waits else None,
        scope_union_us={k:union_length(v) for k,v in by_name.items()},
        clipped_scopes=sorted(partial)))
  return dict(calls=rows, counters=list(counters.values()), counter_timestamp_unit='us',
              counter_series_available=len(counter_names), counter_filter=counter_pattern,
              coverage='visible intervals only', expected_calls=expected_calls)


def analyze_trace(path, expected_calls=None, counter_pattern=None):
  data, _ = portable_profile.xspace_to_tool_data([str(path)], 'trace_viewer', {})
  report = diagnose(json.loads(data), expected_calls, counter_pattern)
  report['trace_sha256'] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
  return report


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('xplane_path', type=Path)
  parser.add_argument('--expected-calls', type=int)
  parser.add_argument('--counter', help='Include matching raw counter series (regular expression)')
  args = parser.parse_args()
  try:
    print(json.dumps(analyze_trace(args.xplane_path, args.expected_calls, args.counter)))
  except (OSError, ValueError, KeyError, ImportError) as exc:
    sys.exit(str(exc))
