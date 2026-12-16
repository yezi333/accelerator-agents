"""CPU-portable XProf exports, bound to the original XPlane by SHA256.

Linux workers export native converter outputs once. A Mac can query/render them
without importing XProf's platform-specific C++ extension. Original pb survives.
"""
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace


def sidecar(path):
  return Path(str(path) + '.portable')


def manifest(path):
  folder = sidecar(path)
  if not (folder / 'manifest.json').exists():
    return None
  data = json.loads((folder / 'manifest.json').read_text())
  if data['xplane_sha256'] != hashlib.sha256(Path(path).read_bytes()).hexdigest():
    raise ValueError('Portable profile does not match XPlane SHA256')
  return data


def xspace_to_tool_data(paths, tool, options):
  if len(paths) == 1:
    path = paths[0]
    data = manifest(path)
    if data:
      folder = sidecar(path)
      if tool in ('trace_viewer', 'overview_page'):
        with gzip.open(folder / (tool + '.json.gz'), 'rt') as source:
          return source.read(), None
      if tool == 'graph_viewer':
        opts = options['graph_viewer_options']
        key = opts['module_name'] + ':' + opts.get('type', 'short_txt')
        return (folder / data['hlo'][key]).read_text(), None
  from xprof.convert import raw_to_tool_data
  return raw_to_tool_data.xspace_to_tool_data(paths, tool, options)


def xspace_to_tool_names(paths):
  if len(paths) == 1 and manifest(paths[0]):
    return ['trace_viewer', 'overview_page', 'graph_viewer']
  from xprof.convert import raw_to_tool_data
  return raw_to_tool_data.xspace_to_tool_names(paths)


def hlo_modules(path):
  data = manifest(path)
  return sorted({key.rsplit(':', 1)[0] for key in data['hlo']}) if data else None


def planes(path):
  data = manifest(path)
  if not data:
    return None
  with gzip.open(sidecar(path) / 'planes.json.gz', 'rt') as source:
    rows = json.load(source)
  return [SimpleNamespace(name=p['name'], stats={}, lines=[
    SimpleNamespace(name=line['name'], events=[SimpleNamespace(**e) for e in line['events']])
    for line in p['lines']]) for p in rows]


def export(path):
  """Runs on the Linux hardware worker; no model call and no additional TPU run."""
  from xprof.convert import raw_to_tool_data
  path = Path(path)
  folder = sidecar(path)
  folder.mkdir(exist_ok=True)
  metadata = {'xplane_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'hlo': {}}
  outputs = {}
  for tool in ('trace_viewer', 'overview_page'):
    value, _ = raw_to_tool_data.xspace_to_tool_data([str(path)], tool, {})
    value = value.decode() if isinstance(value, bytes) else value
    outputs[tool] = json.loads(value)
    with gzip.open(folder / (tool + '.json.gz'), 'wt') as target:
      target.write(value)
  # Prefer the native reader to preserve the original XPlane event population.
  try:
    from xprof import profile_data
    parsed = profile_data.ProfileData.from_file(str(path))
    plane_rows = [{'name': p.name, 'lines': [{'name': line.name, 'events': [
      {'name': e.name, 'start_ns': e.start_ns, 'duration_ns': e.duration_ns}
      for e in line.events]} for line in p.lines]} for p in parsed.planes]
    metadata['planes_source'] = 'native ProfileData'
  except ImportError:
    # OSS builds may expose only the converter. Preserve its event population
    # and explicitly label this view; no fabricated hardware counters.
    events = outputs['trace_viewer']['traceEvents']
    processes = {e['pid']: {'name': e['args']['name'], 'lines': {}}
                 for e in events if e.get('name') == 'process_name' and e.get('ph') == 'M'}
    for e in events:
      if e.get('name') == 'thread_name' and e.get('ph') == 'M' and e['pid'] in processes:
        processes[e['pid']]['lines'][e['tid']] = {'name': e['args']['name'], 'events': []}
    for e in events:
      if e.get('ph') != 'X' or e.get('pid') not in processes:
        continue
      line = processes[e['pid']]['lines'].setdefault(e['tid'], {'name': str(e['tid']), 'events': []})
      args = e.get('args', {})
      line['events'].append({'name': e['name'],
        'start_ns': int(args['device_offset_ps']) / 1000 if 'device_offset_ps' in args else e['ts'] * 1000,
        'duration_ns': int(args['device_duration_ps']) / 1000 if 'device_duration_ps' in args else e['dur'] * 1000})
    plane_rows = [{'name': p['name'], 'lines': list(p['lines'].values())} for p in processes.values()]
    metadata['planes_source'] = 'native trace_viewer converted events; not raw XPlane event population'
  with gzip.open(folder / 'planes.json.gz', 'wt') as target:
    json.dump(plane_rows, target)
  raw_to_tool_data.xspace_to_tool_names([str(path)])
  for proto in path.parent.glob('*.hlo_proto.pb'):
    module = proto.name.removesuffix('.hlo_proto.pb')
    for kind in ('short_txt', 'long_txt'):
      value, _ = raw_to_tool_data.xspace_to_tool_data([str(path)], 'graph_viewer',
        {'graph_viewer_options': {'type': kind, 'module_name': module}})
      name = hashlib.sha256((module + kind).encode()).hexdigest()[:16] + '.hlo.txt'
      (folder / name).write_text(value.decode() if isinstance(value, bytes) else value)
      metadata['hlo'][module + ':' + kind] = name
  (folder / 'manifest.json').write_text(json.dumps(metadata, indent=2))
