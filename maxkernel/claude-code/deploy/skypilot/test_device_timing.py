"""Device metrics must exclude host/child ops and reject incomplete evidence."""
import copy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from device_timing import parse_trace, METRIC
from assemble_test_harness import with_device_timing


def trace():
    return {'traceEvents': [
        {'ph': 'M', 'name': 'process_name', 'pid': 3, 'args': {'name': '/device:TPU:0'}},
        {'ph': 'M', 'name': 'thread_name', 'pid': 3, 'tid': 2, 'args': {'name': 'XLA Modules'}},
        {'ph': 'X', 'pid': 3, 'tid': 2, 'name': 'jit_full_call', 'dur': 99999,
         'args': {'device_offset_ps': '100000000', 'device_duration_ps': '10000000'}},
        {'ph': 'X', 'pid': 3, 'tid': 2, 'name': 'jit_full_call', 'dur': 99999,
         'args': {'device_offset_ps': '200000000', 'device_duration_ps': '12000000'}},
        {'ph': 'X', 'pid': 3, 'tid': 8, 'name': 'overlapping_child', 'dur': 50000},
        {'ph': 'X', 'pid': 700, 'tid': 2, 'name': 'host_step', 'dur': 900000},
    ]}


def test_device_picoseconds_only_and_full_module_not_child_sum():
    result = parse_trace(trace(), 2)
    assert result['metric'] == METRIC
    assert result['samples_us'] == [10, 12] and result['median_us'] == 11


@pytest.mark.parametrize('failure', ['missing', 'extra', 'overlap', 'duration', 'module', 'multi_device'])
def test_reject_ambiguous_or_missing_device_evidence(failure):
    data = trace()
    events = data['traceEvents']
    if failure == 'missing': events.pop(2)
    if failure == 'extra': events.append(copy.deepcopy(events[2]))
    if failure == 'overlap': events[3]['args']['device_offset_ps'] = '105000000'
    if failure == 'duration': del events[2]['args']['device_duration_ps']
    if failure == 'module': events[3]['name'] = 'another_module'
    if failure == 'multi_device':
        events.append({'ph': 'M', 'name': 'process_name', 'pid': 4, 'args': {'name': '/device:TPU:1'}})
    with pytest.raises((ValueError, KeyError)):
        parse_trace(data, 2)


def test_upgrade_preserves_workload_and_tolerances_and_is_idempotent():
    source = 'ATOL = 0.123\ndef benchmark(*args):\n  return 123\ndef main(): pass\n'
    upgraded = with_device_timing(source)
    assert 'ATOL = 0.123' in upgraded and 'return 123' not in upgraded
    assert with_device_timing(upgraded) == upgraded
    compile(upgraded, 'upgraded_harness', 'exec')


def test_capture_reader_requires_hash_match(tmp_path):
    import gzip
    from device_timing import read_capture
    pb = tmp_path / 'capture.xplane.pb'; pb.write_bytes(b'evidence')
    portable = Path(str(pb) + '.portable'); portable.mkdir()
    (portable / 'manifest.json').write_text(json.dumps({'xplane_sha256': 'wrong'}))
    with gzip.open(portable / 'trace_viewer.json.gz', 'wt') as out: json.dump(trace(), out)
    with pytest.raises(ValueError, match='checksum'):
        read_capture(tmp_path, 2)


def test_xprof_second_return_value_is_mime_type_not_error(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from device_timing import read_capture
    (tmp_path / 'capture.xplane.pb').write_bytes(b'test-native-trace')
    converter = SimpleNamespace(xspace_to_tool_data=lambda *args: (json.dumps(trace()), 'application/json'))
    monkeypatch.setitem(sys.modules, 'xprof', SimpleNamespace())
    monkeypatch.setitem(sys.modules, 'xprof.convert', SimpleNamespace(raw_to_tool_data=converter))
    assert read_capture(tmp_path, 2)['median_us'] == 11


def test_autotune_rejects_faster_host_trial_and_legacy_cached_winner():
    from select_best_config import select_best
    def trial(value, device):
        return {'cfg': {'TILE': value}, 'exit_code': 0,
                'output': ('TIMING_METRIC: tpu_device_module_v1\n' if device else '')
                          + 'PERFORMANCE_BASELINE: pallaskernels\n'
                          + f'CORRECTNESS: True\nPERF_METRICS: {value}\n'}
    result = select_best({'all_results': [trial(0.1, False), trial(0.2, True), trial(0.3, True)]})
    assert result['best_config'] == {'TILE': 0.2}
    assert result['timing_metric'] == METRIC and len(result['rejected_results']) == 1
    with pytest.raises(ValueError, match='remeasurement'):
        select_best({'best_config': {'TILE': 1}, 'best_time_ms': 0.01})


def test_device_policy_excludes_legacy_history_from_final_winner(tmp_path):
    from openai_runtime.__main__ import inspect_result
    (tmp_path / 'performance_policy.json').write_text(json.dumps({'metric': METRIC}))
    (tmp_path / 'state.json').write_text(json.dumps({'iteration': 1, 'max_iterations': 5,
        'history': [{'iteration': 1, 'compile_ok': True, 'test_ok': True,
                     'optimized_time_ms': 0.1, 'timing_metric': 'host_legacy'}]}))
    assert not inspect_result(tmp_path)['has_valid_candidate']
