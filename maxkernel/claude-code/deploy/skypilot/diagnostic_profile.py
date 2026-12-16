"""Build a profile-only script for an instrumented copy of a validated candidate."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

from candidate_batch import ROOT


def generate(evaluation, copy, output, custom):
  sys.path.insert(0, str(ROOT / 'tools'))
  from assemble_test_run import assemble
  summary = json.loads((evaluation / 'candidate_evaluation.json').read_text())
  if not summary['passed']:
    raise ValueError('Choose an evaluation with a validated control')
  for filename, key in [('candidate.py', 'candidate_sha256'), ('test_kernel.py', 'harness_sha256')]:
    if hashlib.sha256((evaluation / filename).read_bytes()).hexdigest() != summary[key]:
      raise ValueError('Snapshot changed: ' + filename)
  script = (evaluation / 'profile_kernel.py').read_text()
  original = (evaluation / 'test_run.py').read_text()
  if script.count(repr(original)) != 1:
    raise ValueError('Unknown candidate profile script format')
  output.mkdir(parents=True, exist_ok=False)
  assembled = output / 'diagnostic_test_run.py'
  assemble(str(evaluation / 'test_kernel.py'), str(copy), str(assembled))
  prefix = ''
  if custom:
    flags = '--xla_xprof_enable_custom_call_tracing=true --xla_xprof_register_llo_debug_info=true'
    prefix = f'import os\nos.environ["LIBTPU_INIT_ARGS"] = os.environ.get("LIBTPU_INIT_ARGS", "") + " {flags}"\n'
  result = prefix + script.replace(repr(original), repr(assembled.read_text()))
  ast.parse(result)
  (output / 'profile_kernel.py').write_text(result)
  metadata = dict(control_request=summary['request_id'], control_sha256=summary['candidate_sha256'],
                  diagnostic_sha256=hashlib.sha256(copy.read_bytes()).hexdigest(),
                  harness_sha256=summary['harness_sha256'], custom_call_tracing=custom)
  (output / 'diagnostic_identity.json').write_text(json.dumps(metadata, indent=2))


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('evaluation', type=Path)
  parser.add_argument('instrumented_copy', type=Path)
  parser.add_argument('output_directory', type=Path)
  parser.add_argument('--custom-call-tracing', action='store_true')
  args = parser.parse_args()
  generate(args.evaluation, args.instrumented_copy, args.output_directory, args.custom_call_tracing)
