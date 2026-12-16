import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'tools'))
from analyze_trace import diagnose
from iteration_evidence import close, digest, model, roof, write
from candidate_batch import prepare_candidate
from diagnostic_profile import generate
from on_demand import Requests


def test_window_union_and_unknowns():
  def track(i, name):
    return dict(ph='M', name='thread_name', tid=i, pid=0, args={'name': name})
  def event(i, name, start, duration):
    return dict(ph='X', tid=i, pid=0, name=name, ts=start, dur=duration)
  events = [event(2, 'mod', 100, 20), event(2, 'mod', 180, 20),
            event(3, 'SyncWait:1', 97, 10), event(3, 'SyncWait:2', 104, 4),
            event(3, 'SyncWait:3', 135, 15), track(2, 'XLA Modules'),
            track(3, 'Tensor Core Sync Flag'), track(5, 'Framework Name Scope'),
            event(5, 'outer', 100, 18), event(5, 'inner', 102, 5),
            dict(ph='M', name='process_name', pid=0, args={'name':'/device:TPU:0'})]
  calls = diagnose({'traceEvents': events}, 2)['calls']
  assert [c['sync_wait_coverage'] for c in calls] == [.4, 0.]
  assert calls[0]['scope_union_us'] == {'outer':18, 'inner':5}
  with pytest.raises(ValueError, match='Incomplete'):
    diagnose({'traceEvents': events}, 3)
  with pytest.raises(ValueError, match='Overlapping'):
    diagnose({'traceEvents': events + [event(2, 'mod', 190, 20)]})


def test_decision_chain_and_profile_copy(tmp_path):
  run = tmp_path / 'run'
  iteration = run / 'iter1'
  iteration.mkdir(parents=True)
  candidate = iteration / 'optimized.py'
  candidate.write_text('def computation(x): return x\n')
  harness = run / 'test_kernel.py'
  harness.write_text('_base_ns = {}\ndef get_inputs(): return [([7], [])]\n'
                     'def benchmark(*args): return 0\ndef main(): pass\n')
  write(run / 'iteration_evidence_policy.json', {'version':1})
  case = dict(workload='test', hardware_source='fixture', traffic_assumptions='one read',
              flops=100, minimum_bytes=32, estimated_bytes=64,
              peak_flops_s=100e6, bandwidth_bytes_s=32e6)
  plan = dict(cases=[case], hypothesis='reuse', prediction='fewer reads',
              control='base', next_action='change tile')
  write(iteration / 'roofline.json', plan)
  request, version = prepare_candidate(Requests(run), candidate, 180)
  assert roof(case)['modeled_hbm_us'] == 2
  write(version / 'candidate_evaluation.json', dict(request_id=request,
        timing={'optimized_time_ms':1}, candidate_sha256=digest(candidate),
        harness_sha256=digest(harness), passed=True))
  write(iteration / 'verdict.json', dict(evaluation=str(version.relative_to(iteration)),
        verdict='inconclusive', evidence='missing read counts', next_action='collect counters'))
  generate(version, candidate, iteration / 'diagnostic', True)
  assert 'LIBTPU_INIT_ARGS' in (iteration / 'diagnostic/profile_kernel.py').read_text()
  assert 'LIBTPU_INIT_ARGS' not in (version / 'profile_kernel.py').read_text()
  close(iteration)
  candidate.write_text('def computation(x): return x + 1\n')
  with pytest.raises(ValueError, match='Stale'):
    close(iteration)
  second = run / 'iter2'
  second.mkdir()
  write(second / 'roofline.json', plan)
  with pytest.raises(ValueError, match='previous decision'):
    model(second,candidate)
  plan['previous_decision_sha256'] = digest(iteration/'decision.json')
  write(second / 'roofline.json', plan)
  assert model(second,candidate)['previous_decision_sha256'] == plan['previous_decision_sha256']


@pytest.mark.parametrize('partitions', [1, 2, 4])
def test_split_kv_merge_and_cache_on_cpu(partitions):
  import jax
  import jax.numpy as jnp
  import numpy as np
  from pk_adapters import mla_decode_jax
  sys.path.insert(0, str(HERE.parents[1] / 'reference/examples'))
  from mla_decode_split_kv import split_kv_decode

  keys = jax.random.split(jax.random.key(22), 3)
  q, new, cache = [jax.random.normal(key, shape).astype(jnp.bfloat16)
                   for key, shape in zip(keys, [(4, 2, 8), (4, 8), (4, 16, 12)])]
  lengths = jnp.array([0, 1, 9, 19])
  kwargs = dict(lkv_dim=4, sm_scale=.35)
  want, updated = mla_decode_jax(q, new, cache, lengths, **kwargs)
  actual, result_cache = split_kv_decode(q, new, cache, lengths, **kwargs,
                                         partitions=partitions, tile=4, interpret=True)
  np.testing.assert_allclose(actual.astype(float), want.astype(float), atol=.01, rtol=.01)
  np.testing.assert_array_equal(result_cache, updated)

def test_split_kv_lowers_for_real_workload_on_tpu():
  import jax
  import jax.numpy as jnp
  sys.path.insert(0, str(HERE.parents[1] / 'reference/examples'))
  from mla_decode_split_kv import computation
  spec = jax.ShapeDtypeStruct
  traced = jax.jit(computation).trace(
      spec((8, 16, 576), jnp.bfloat16), spec((8, 576), jnp.bfloat16),
      spec((8, 16384, 640), jnp.bfloat16), spec((8,), jnp.int32))
  assert 'tpu_custom_call' in traced.lower(lowering_platforms=('tpu',)).as_text()
