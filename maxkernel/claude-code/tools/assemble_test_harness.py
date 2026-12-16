#!/usr/bin/env python3
"""Deterministically assembles the shared test harness (run ONCE per run).

Replaces asking an LLM to hand-copy `test_harness_template.py` and hand-rename
the base kernel's entry point. Two problems with that: (1) an LLM told to
"copy this verbatim" is still generating tokens, not guaranteeing byte-for-byte
fidelity -- the same class of risk the upstream PR eliminated by moving this
substitution into a real tool function (`write_test_file_tool_fn`) instead of
an LLM-authored pytest file; (2) if the base kernel's `computation` is simply
renamed to `base_computation` while its internal `kernel` helper keeps its
original name, and the optimized kernel is later concatenated into the same
file with its own module-level `kernel` (mandated by `implement_kernel_agent.md`
for every kernel), the second `kernel` definition silently overwrites the
first in the shared module namespace -- so `base_computation()` would end up
calling the *optimized* kernel's inner logic at test time, invalidating every
correctness check.

This script avoids both by:
  - copying `test_harness_template.py` byte-for-byte (real file I/O).
  - embedding the base kernel's source as a string constant and running it
    through `exec()` into its OWN dict namespace, exactly like Python's
    `import` does for separate modules -- so `base_computation` and the later
    `opt_computation` (bound the same way by `assemble_test_run.py`) can never
    collide on an internal helper name, no matter what either kernel calls its
    helpers.
  - only ever touching ATOL/RTOL via a regex substitution on those two known
    constant-assignment lines -- never rewriting correctness/benchmark logic.
"""

import argparse
import ast
import re
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).parent
TEMPLATE_PATH = TOOLS_DIR / "test_harness_template.py"


def with_device_timing(source):
  """Replace only the framework benchmark, preserving inputs and tolerances.

  Also upgrades existing assembled harnesses at dispatch time. Embed the helper
  so standalone hardware/autotune scripts do not depend on remote import paths.
  """
  tree = ast.parse(source)
  functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
               and node.name == 'benchmark']
  if len(functions) != 1:
    raise ValueError('Expected exactly one framework benchmark function')
  node = functions[0]
  helper = (TOOLS_DIR / 'device_timing.py').read_text()
  replacement = (f'_device_timing_ns = {{}}\n'
                 f'exec(compile({helper!r}, "device_timing.py", "exec"), _device_timing_ns)\n'
                 'def benchmark(func, args, static_argnums, num_runs=10, num_warmups=5):\n'
                 '  import os\n'
                 '  if os.environ.get("MAXKERNEL_PERFORMANCE_BASELINE") == "pallaskernels":\n'
                 '    if func is base_computation:\n'
                 '      from pallas_baseline import load_library, validate_library\n'
                 '      library = load_library()\n'
                 '      validate_library(library, base_computation, args, static_argnums, ATOL, RTOL, scale_check)\n'
                 '      func = library\n'
                 '    print("PERFORMANCE_BASELINE: pallaskernels", flush=True)\n'
                 '  return _device_timing_ns["benchmark_device"](\n'
                 '      func, args, static_argnums, num_runs, num_warmups)\n')
  lines = source.splitlines(keepends=True)
  start = node.lineno - 1
  if start >= 2 and lines[start - 2].strip() == '_device_timing_ns = {}':
    start -= 2
  return ''.join(lines[:start]) + replacement + ''.join(lines[node.end_lineno:])


def assemble(
  base_kernel_path: str,
  get_inputs_path: str,
  output_path: str,
  atol: float = 1e-2,
  rtol: float = 1e-2,
) -> None:
  base_kernel_src = Path(base_kernel_path).read_text()
  # `computation` may be defined (`def computation(...)`) or bound to an
  # existing function (`computation = workload`). Both leave a module-level
  # `computation` for the exec'd namespace below, so accept either; only a
  # source with neither can fail to bind.
  if not re.search(
    r"^(?:def\s+computation\b|computation\s*=)", base_kernel_src, re.M
  ):
    raise ValueError(
      f"{base_kernel_path} has no module-level `computation` function -- "
      "cannot bind it as base_computation."
    )

  get_inputs_src = Path(get_inputs_path).read_text()
  if "def get_inputs" not in get_inputs_src:
    raise ValueError(f"{get_inputs_path} has no `get_inputs()` function.")

  template_src = with_device_timing(TEMPLATE_PATH.read_text())
  template_src = re.sub(
    r"^ATOL = .*$", f"ATOL = {atol!r}", template_src, count=1, flags=re.M
  )
  template_src = re.sub(
    r"^RTOL = .*$", f"RTOL = {rtol!r}", template_src, count=1, flags=re.M
  )

  base_kernel_literal = repr(base_kernel_src)

  parts = [
    template_src,
    "",
    "# =====================================================================",
    f"# Base kernel, embedded verbatim from {base_kernel_path}.",
    (
      "# Executed into its own namespace (like a separate module import) so its"
    ),
    "# internal helpers (e.g. `kernel`) can never collide with the optimized",
    (
      "# kernel's helpers of the same name -- see this script's module"
      " docstring."
    ),
    "# =====================================================================",
    f"_BASE_KERNEL_SRC = {base_kernel_literal}",
    "_base_ns = {}",
    "exec(compile(_BASE_KERNEL_SRC, "
    + repr(str(base_kernel_path))
    + ", 'exec'), _base_ns)",
    "base_computation = _base_ns['computation']",
    "",
    "# =====================================================================",
    (
      "# get_inputs(), authored by generate_test_file_agent from"
      f" {get_inputs_path}."
    ),
    "# This is the only LLM-authored part of this file.",
    "# =====================================================================",
    get_inputs_src,
  ]

  Path(output_path).write_text("\n".join(parts))
  print(f"Assembled shared test harness at {output_path}")


def main():
  parser = argparse.ArgumentParser(
    description="Assemble the shared test harness (run once per run)."
  )
  parser.add_argument("base_kernel_path")
  parser.add_argument("get_inputs_path")
  parser.add_argument("output_path")
  parser.add_argument("--atol", type=float, default=1e-2)
  parser.add_argument("--rtol", type=float, default=1e-2)
  args = parser.parse_args()

  try:
    assemble(
      args.base_kernel_path,
      args.get_inputs_path,
      args.output_path,
      atol=args.atol,
      rtol=args.rtol,
    )
  except Exception as e:  # pylint: disable=broad-except
    print(f"Failed to assemble test harness: {e}", file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
  main()
