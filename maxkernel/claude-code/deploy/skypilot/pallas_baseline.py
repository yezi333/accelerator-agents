"""Load the uploaded original PallasKernels implementation as performance base."""
import hashlib
import json
import os
from pathlib import Path
import sys


def workload_sources(run):
    config = Path(run) / 'on_demand.json'
    if not config.exists():
        return {}
    workload = json.loads(config.read_text()).get('workload')
    if not workload:
        return {}
    workload = Path(workload)
    sources = {'pk_adapters.py': Path(__file__).with_name('pk_adapters.py'),
               'pallas_baseline.py': Path(__file__)}
    for path in workload.rglob('*'):
        relative = path.relative_to(workload)
        if path.is_file() and not any(part.startswith('.') or part == '__pycache__' for part in relative.parts):
            sources['pk_workload/' + str(relative)] = path
    if 'pk_workload/case.json' not in sources:
        raise ValueError('Pinned Pallas workload is missing case.json')
    return sources


def identity(sources):
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest()
              for name, path in sources.items()}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def as_function(library):
    # Some registry runners are frozen dataclasses whose generated hash tries
    # to hash their dict-valued config. JAX keys jit by callable identity: use
    # an ordinary closure, as the independent final evaluator already does.
    def computation(*args):
        return library(*args)
    return computation


def load_library():
    workload = Path(os.environ['MAXKERNEL_WORKLOAD_ROOT'])
    sys.path.insert(0, str(workload / 'library'))
    from pk_adapters import adapt, get_runner
    from pallas_kernels.kernels.config_loader import load_kernel_config
    case = json.loads((workload / 'case.json').read_text())
    config_file = workload / 'library/pallas_kernels/configs' / (case['config'] + '.yaml')
    if hashlib.sha256(config_file.read_bytes()).hexdigest() != case['config_sha256']:
        raise ValueError('Original Pallas configuration checksum mismatch')
    cfg = load_kernel_config(case['config'])
    library, _, _, _ = adapt(get_runner(case, cfg), cfg)
    return as_function(library)


def validate_library(library, reference, args, static_argnums, atol, rtol, scale_check):
    """Correctness stays tied to JAX; also validate the timed library call."""
    import jax
    import numpy as np
    expected = jax.device_get(jax.block_until_ready(jax.jit(reference, static_argnums=static_argnums)(*args)))
    lowered = jax.jit(library, static_argnums=static_argnums).lower(*args)
    hlo = lowered.compiler_ir(dialect='hlo').as_hlo_text()
    if 'custom_call_target="tpu_custom_call"' not in hlo or 'callback' in hlo.lower():
        raise ValueError('Performance baseline must execute TPU Pallas custom calls')
    dynamic = tuple(arg for i, arg in enumerate(args) if i not in static_argnums)
    actual = jax.device_get(jax.block_until_ready(lowered.compile()(*dynamic)))
    if jax.tree_util.tree_structure(expected) != jax.tree_util.tree_structure(actual):
        raise ValueError('Library output tree differs from correctness reference')
    for ref, out in zip(jax.tree_util.tree_leaves(expected), jax.tree_util.tree_leaves(actual)):
        if ref.shape != out.shape or ref.dtype != out.dtype:
            raise ValueError('Library output shape/dtype mismatch')
        np.testing.assert_allclose(out, ref, atol=atol, rtol=rtol)
        if not scale_check(ref, out)[0]:
            raise ValueError('Library output fails scale-aware correctness')
