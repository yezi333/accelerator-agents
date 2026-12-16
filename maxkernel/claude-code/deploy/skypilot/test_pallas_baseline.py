"""Performance dispatch must actually call Pallas while correctness stays JAX."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from assemble_test_harness import with_device_timing
from pallas_baseline import workload_sources, identity


def test_baseline_rebinding_changes_timed_function_only(monkeypatch, capsys):
    source = ('ATOL=0.01\nRTOL=0.01\n'
              'def base_computation(x): return x+1\n'
              'def opt_computation(x): return x+2\n'
              'def scale_check(*args): return True, None\n'
              'def benchmark(*args): raise AssertionError("legacy benchmark")\n')
    namespace = {}
    exec(with_device_timing(source), namespace)
    library = lambda x: x + 3
    validate = Mock()
    monkeypatch.setitem(sys.modules, 'pallas_baseline', SimpleNamespace(
        load_library=lambda: library, validate_library=validate))
    monkeypatch.setenv('MAXKERNEL_PERFORMANCE_BASELINE', 'pallaskernels')
    timed = []
    def measure(fn, args, *other):
        timed.append(fn)
        return fn(*args)
    namespace['_device_timing_ns']['benchmark_device'] = measure
    assert namespace['benchmark'](namespace['base_computation'], (1,), ()) == 4
    assert namespace['benchmark'](namespace['opt_computation'], (1,), ()) == 3
    assert timed == [library, namespace['opt_computation']]
    assert namespace['base_computation'](1) == 2
    validate.assert_called_once()
    assert validate.call_args.args[1] is namespace['base_computation']
    assert 'PERFORMANCE_BASELINE: pallaskernels' in capsys.readouterr().out


def test_pinned_library_changes_invalidate_baseline_identity(tmp_path):
    run = tmp_path / 'run'; run.mkdir()
    workload = tmp_path / 'workload'; workload.mkdir()
    (workload / 'case.json').write_text('{}')
    code = workload / 'library/kernel.py'; code.parent.mkdir(); code.write_text('version=1')
    (run / 'on_demand.json').write_text(json.dumps({'workload': str(workload)}))
    sources = workload_sources(run)
    before = identity(sources)
    assert sources['pk_workload/library/kernel.py'] == code
    code.write_text('version=2')
    assert identity(sources) != before


def test_jax_based_device_trial_cannot_win_library_comparison():
    from select_best_config import select_best
    trial = {'cfg': {'TILE': 1}, 'exit_code': 0,
             'output': 'TIMING_METRIC: tpu_device_module_v1\nCORRECTNESS: True\nPERF_METRICS: 0.01\n'}
    library = {**trial, 'cfg': {'TILE': 2}, 'output': trial['output'].replace('0.01', '0.02')
               + 'PERFORMANCE_BASELINE: pallaskernels\n'}
    result = select_best({'all_results': [trial, library]})
    assert result['best_config'] == {'TILE': 2}
    assert result['performance_baseline'] == 'pallaskernels'


def test_unhashable_registry_runner_is_wrapped_without_changing_outputs():
    from dataclasses import dataclass
    import pytest
    from pallas_baseline import as_function
    @dataclass(frozen=True)
    class Runner:
        config: dict
        def __call__(self, value):
            return value * self.config['scale'], value + self.config['bias']
    runner = Runner({'scale': 3, 'bias': 2})
    with pytest.raises(TypeError, match='unhashable'):
        hash(runner)
    wrapped = as_function(runner)
    assert isinstance(hash(wrapped), int)
    assert wrapped(7) == runner(7) == (21, 9)
