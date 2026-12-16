"""TPU device latency from complete XLA module events; never host-clock fallback.

One compiled function call must produce exactly one module event on one TPU.
Reject ambiguous/missing/truncated captures instead of adding overlapping ops.
"""
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import uuid

METRIC = 'tpu_device_module_v1'


def parse_trace(trace, expected_calls):
    events = trace['traceEvents']
    devices = {e['pid'] for e in events if e.get('ph') == 'M'
               and e.get('name') == 'process_name'
               and e.get('args', {}).get('name', '').startswith('/device:TPU:')}
    if len(devices) != 1:
        raise ValueError(f'Device timing requires one TPU trace plane, found {len(devices)}')
    tracks = {(e['pid'], e['tid']) for e in events if e.get('ph') == 'M'
              and e.get('name') == 'thread_name' and e['pid'] in devices
              and e.get('args', {}).get('name') == 'XLA Modules'}
    modules = [e for e in events if e.get('ph') == 'X'
               and (e.get('pid'), e.get('tid')) in tracks]
    if len(tracks) != 1 or len(modules) != expected_calls or expected_calls < 1:
        raise ValueError(f'Incomplete/ambiguous device capture: {len(modules)} modules, '
                         f'expected {expected_calls}, tracks={len(tracks)}')
    if len({e['name'] for e in modules}) != 1:
        raise ValueError('Multiple compiled modules in one timing capture')
    rows = []
    for event in modules:
        args = event.get('args', {})
        # Native device picoseconds, not host timestamps or Chrome event rounding.
        start = int(args['device_offset_ps'])
        duration = int(args['device_duration_ps'])
        if duration <= 0:
            raise ValueError('Non-positive device duration')
        rows.append((start, duration))
    rows.sort()
    if any(a[0] + a[1] > b[0] for a, b in zip(rows, rows[1:])):
        raise ValueError('Overlapping/duplicate module calls in synchronized capture')
    samples = [duration / 1e6 for _, duration in rows]
    return {'metric': METRIC, 'unit': 'us', 'module': modules[0]['name'],
            'samples_us': samples, 'median_us': statistics.median(samples),
            'min_us': min(samples), 'max_us': max(samples), 'calls': len(samples)}


def read_capture(directory, expected_calls):
    paths = list(Path(directory).rglob('*.xplane.pb'))
    if len(paths) != 1:
        raise ValueError(f'Expected one XPlane in {directory}, found {len(paths)}')
    path = paths[0]
    portable = Path(str(path) + '.portable')
    if (portable / 'trace_viewer.json.gz').exists():
        manifest = json.loads((portable / 'manifest.json').read_text())
        if manifest['xplane_sha256'] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError('XPlane portable trace checksum mismatch')
        with gzip.open(portable / 'trace_viewer.json.gz', 'rt') as source:
            trace = json.load(source)
    else:
        from xprof.convert import raw_to_tool_data
        value, _ = raw_to_tool_data.xspace_to_tool_data([str(path)], 'trace_viewer', {})
        trace = json.loads(value)
    report = parse_trace(trace, expected_calls)
    report.update(xplane=str(path), xplane_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (Path(directory) / 'device_timing.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def measure_device(functions, args, directory, num_runs=10, num_warmups=5, captures=2):
    """Measure already-compiled full calls, isolated by implementation/capture."""
    import jax
    if len(jax.devices('tpu')) != 1 or num_runs < 1 or captures < 1:
        raise ValueError('Device timing requires one TPU and positive sample counts')
    directory = Path(directory)
    results = {name: [] for name in functions}
    for fn in functions.values():
        for _ in range(num_warmups):
            jax.block_until_ready(fn(*args))
    names = list(functions)
    for capture in range(captures):
        for name in names if capture % 2 == 0 else reversed(names):
            path = directory / f'capture{capture}-{name}'
            options = jax.profiler.ProfileOptions()
            options.python_tracer_level = 0
            options.host_tracer_level = 2
            options.advanced_configuration = {'tpu_trace_mode': 'TRACE_COMPUTE_AND_SYNC'}
            jax.profiler.start_trace(str(path), profiler_options=options)
            try:
                for step in range(num_runs):
                    with jax.profiler.StepTraceAnnotation(f'device_timing_{name}', step_num=step):
                        jax.block_until_ready(functions[name](*args))
            finally:
                jax.profiler.stop_trace()
            results[name].append(read_capture(path, num_runs))
    summary = {'metric': METRIC, 'unit': 'us', 'implementations': {}}
    for name, records in results.items():
        samples = [sample for record in records for sample in record['samples_us']]
        summary['implementations'][name] = {'median_us': statistics.median(samples),
            'min_us': min(samples), 'max_us': max(samples), 'samples_us': samples,
            'captures': records}
    (directory / 'device_timing.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def benchmark_device(func, args, static_argnums, num_runs=10, num_warmups=5):
    """Harness-compatible benchmark; returned seconds contain device time only."""
    import jax
    compiled = jax.jit(func, static_argnums=static_argnums).lower(*args).compile()
    dynamic = tuple(arg for index, arg in enumerate(args) if index not in static_argnums)
    result = measure_device({'call': compiled}, dynamic,
                            Path('device_profiles') / uuid.uuid4().hex,
                            num_runs=num_runs, num_warmups=num_warmups)
    print('TIMING_METRIC: ' + METRIC, flush=True)
    print('DEVICE_TIMING: ' + json.dumps(result), flush=True)
    seconds = result['implementations']['call']['median_us'] / 1e6
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('Invalid device latency')
    return seconds
