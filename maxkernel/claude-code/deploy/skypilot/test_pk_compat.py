"""Regression checks for the tile semantics of the removed TPU repeat API."""

import unittest

import jax.numpy as jnp
import numpy as np
from pk_compat import migrate_repeat


class RepeatMigrationTests(unittest.TestCase):
  def test_preserves_block_repetition_not_element_repetition(self):
    source = "def f(x):\n  return pltpu.repeat(x, 3, axis=1)\n"
    migrated = migrate_repeat(source, 1)
    namespace = {"jnp": jnp}
    exec(migrated, namespace)
    x = jnp.array([[1, 2, 3], [4, 5, 6]])
    result = np.array(namespace["f"](x))
    np.testing.assert_array_equal(result, np.tile(np.array(x), (1, 3)))
    self.assertFalse(np.array_equal(result, np.repeat(np.array(x), 3, axis=1)))

  def test_positional_axis_and_singleton_broadcast(self):
    source = "def f(x):\n  return pltpu.repeat(x, 128, 1)\n"
    namespace = {"jnp": jnp}
    exec(migrate_repeat(source, 1), namespace)
    x = jnp.array([[3.0], [7.0]])
    np.testing.assert_array_equal(namespace["f"](x), np.tile(np.array(x), (1, 128)))

  def test_changed_source_is_rejected(self):
    with self.assertRaisesRegex(ValueError, "call count"):
      migrate_repeat("def f(x): return x", 1)
    with self.assertRaisesRegex(ValueError, "axis-1"):
      migrate_repeat("def f(x): return pltpu.repeat(x, 2, 0)", 1)


if __name__ == "__main__":
  unittest.main()
