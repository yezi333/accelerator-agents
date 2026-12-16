"""Explicit, recorded source migrations for the pinned library snapshot."""

import ast
import difflib
import hashlib


def migrate_repeat(source, expected_count):
  """Replace the pinned rank-2, axis-1 tile-repeat calls without changing math."""
  calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)
           and isinstance(n.func, ast.Attribute) and n.func.attr == "repeat"
           and isinstance(n.func.value, ast.Name) and n.func.value.id == "pltpu"]
  if len(calls) != expected_count:
    raise ValueError("Unexpected repeat call count; review source before patching")
  for call in calls:
    if len(call.args) == 3 and not call.keywords:
      axis = call.args[2]
    elif len(call.args) == 2 and len(call.keywords) == 1 and call.keywords[0].arg == "axis":
      axis = call.keywords[0].value
    else:
      raise ValueError("Unexpected repeat signature")
    if not isinstance(axis, ast.Constant) or axis.value != 1:
      raise ValueError("Only the verified rank-2 axis-1 calls can be migrated")
  original = source
  for call in calls:
    old = ast.get_source_segment(original, call)
    value = ast.get_source_segment(original, call.args[0])
    repeats = ast.get_source_segment(original, call.args[1])
    source = source.replace(old, f"jnp.tile({value}, (1, {repeats}))", 1)
  ast.parse(source)
  return source


def apply_repeat_compat(library, bundle):
  updates = []
  for name, count in (("flash_attention", 4), ("gqa_fwd", 3)):
    path = library / "pallas_kernels/kernels" / f"{name}.py"
    before = path.read_text()
    after = migrate_repeat(before, count)
    updates.append((path, before, after, count))
  changes = []
  patch = []
  for path, before, after, count in updates:
    relative = str(path.relative_to(bundle))
    path.write_text(after)
    patch.extend(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                     fromfile=f"a/{relative}", tofile=f"b/{relative}"))
    changes.append({"path": relative, "replacements": count,
                    "before_sha256": hashlib.sha256(before.encode()).hexdigest(),
                    "after_sha256": hashlib.sha256(after.encode()).hexdigest()})
  patch_dir = bundle / "compatibility"
  patch_dir.mkdir()
  (patch_dir / "jax011-repeat.patch").write_text("".join(patch))
  return [{"name": "jax011-repeat-to-tile", "files": changes,
           "patch": "compatibility/jax011-repeat.patch",
           "reason": "JAX 0.11 removed pltpu.repeat; old semantics are jnp.tile"}]
