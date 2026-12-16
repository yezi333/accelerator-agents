"""Adapt the shared pip requirements to uv's per-package CPU torch routing."""

import argparse
from pathlib import Path

CPU_INDEX = "--extra-index-url https://download.pytorch.org/whl/cpu"


def prepare(source, destination):
  lines = source.read_text().splitlines()
  if sum(line.strip() == CPU_INDEX for line in lines) != 1:
    raise ValueError("Expected exactly one PyTorch CPU extra-index directive")
  destination.write_text(
    "# Install using uv --torch-backend cpu. Package requirements are unchanged.\n"
    + "\n".join(line for line in lines if line.strip() != CPU_INDEX)
    + "\n"
  )


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("source", type=Path)
  parser.add_argument("destination", type=Path)
  args = parser.parse_args()
  prepare(args.source, args.destination)
