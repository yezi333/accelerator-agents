"""Build an upload bundle and task YAML; never submit or read credentials."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIRECTORIES = (
  "agents",
  "skill",
  "reference",
  "wiki",
  "tools",
  "server",
  "hooks",
  "codex_cli",
  "openai_runtime",
  "deploy",
  "docs",
)


def prepare(destination, run_id, iterations):
  if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", run_id):
    raise ValueError(
      "run-id must be 1–80 letters, digits, hyphens or underscores"
    )
  if iterations not in (1, 5):
    raise ValueError("Use 1 smoke iteration or 5 full iterations")
  destination = destination.resolve()
  destination.mkdir(parents=True, exist_ok=False)
  bundle = destination / "workdir"
  code = bundle / "claude-code"
  code.mkdir(parents=True)
  ignore = shutil.ignore_patterns(
    "__pycache__",
    "*.pyc",
    ".DS_Store",
    ".env",
    ".env.*",
    ".venv",
    ".pytest_cache",
    "node_modules",
    "workspace",
    ".git",
  )
  for name in DIRECTORIES:
    shutil.copytree(ROOT / name, code / name, ignore=ignore)
  for name in (
    "install.py",
    "requirements.txt",
    "pyproject.toml",
    ".gitignore",
  ):
    shutil.copy2(ROOT / name, code / name)
  job_path = code / "openai_runtime/examples/matmul_bias_relu.job.json"
  job = json.loads(job_path.read_text())
  job["name"] = run_id
  job["loop"]["max_iterations"] = iterations
  job_path.write_text(json.dumps(job, indent=2) + "\n")
  commit = subprocess.check_output(
    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
  ).strip()
  files = {
    str(p.relative_to(code)): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted(code.rglob("*"))
    if p.is_file()
  }
  (bundle / "bundle.json").write_text(
    json.dumps(
      {
        "run_id": run_id,
        "iterations": iterations,
        "git_commit": commit,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sha256": files,
      },
      indent=2,
    )
    + "\n"
  )
  (bundle / ".skyignore").write_text(".git/\n__pycache__/\n*.pyc\n.DS_Store\n")
  # JSON quoted strings are valid YAML. Absolute workdir avoids cwd ambiguity.
  # skypilot-job derives the displayed job name from the YAML filename.
  task = destination / f"maxkernel-codex-matmul-bias-relu-{iterations}iter.yaml"
  task.write_text(
    "resources:\n  accelerators: tpu-v6e-1\n  use_spot: false\n\n"
    f"workdir: {json.dumps(str(bundle))}\n\n"
    "envs:\n"
    "  OPENAI_BASE_URL: https://agent.infiscale-tech.com/v1\n"
    "  MAXKERNEL_MODEL: gpt-5.6-sol\n"
    "  MAXKERNEL_REASONING_EFFORT: high\n"
    "  MAXKERNEL_API_TIMEOUT: '360'\n"
    "  MAXKERNEL_API_MAX_RETRIES: '2'\n"
    f"  MAXKERNEL_JOB_TIMEOUT: '{7200 if iterations == 1 else 14400}'\n\n"
    "run: |\n  set -euo pipefail\n"
    "  python3 -u claude-code/deploy/skypilot/run_job.py\n"
  )
  return task


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", required=True, type=Path)
  parser.add_argument("--run-id", required=True)
  parser.add_argument("--iterations", type=int, choices=(1, 5), default=1)
  args = parser.parse_args()
  print(prepare(args.output, args.run_id, args.iterations))
