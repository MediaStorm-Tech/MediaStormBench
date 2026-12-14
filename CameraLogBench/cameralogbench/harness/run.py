"""Launch Harbor jobs on generated CameraLogBench tasks using official vendor APIs.

    # 1. Verify every task with Harbor's oracle agent (must score 1.00)
    python -m cameralogbench.harness.run --work-dir runs/harness/charts --oracle

    # 2. Evaluate a model with its native coding/agent harness
    export OPENAI_API_KEY=...
    python -m cameralogbench.harness.run --work-dir runs/harness/charts \
        --harness codex --model openai/gpt-6.3-astra --tier open -n 4

Supported harnesses and required environment variables:
    claude-code       ANTHROPIC_API_KEY  (optional: ANTHROPIC_BASE_URL)
    codex             OPENAI_API_KEY     (optional: OPENAI_BASE_URL)
    antigravity-cli   GEMINI_API_KEY     (optional: GEMINI_BASE_URL)
    qwen-code         QWEN_API_KEY       + QWEN_BASE_URL (OpenAI-compatible endpoint)
    kimi-code         KIMI_API_KEY       + KIMI_BASE_URL (OpenAI-compatible endpoint)
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from cameralogbench._io import read_jsonl
from cameralogbench.harness.tasks import TIERS

HARNESSES: dict[str, dict[str, Any]] = {
    "claude-code": {
        "agent": "claude-code",
        "model": "anthropic/claude-opus-5-5",
        "key_env": "ANTHROPIC_API_KEY",
        "base_env": "ANTHROPIC_BASE_URL",
        "effort": True,
    },
    "codex": {
        "agent": "codex",
        "model": "openai/gpt-6.3-astra",
        "key_env": "OPENAI_API_KEY",
        "base_env": "OPENAI_BASE_URL",
        "effort": True,
    },
    "antigravity-cli": {
        "agent": "antigravity-cli",
        "model": "gemini/gemini-4-carbon",
        "key_env": "GEMINI_API_KEY",
        "base_env": "GEMINI_BASE_URL",
        "kwargs": ["skip_install=true"],
        "effort": True,
    },
    "qwen-code": {
        "agent": "qwen-coder",
        "model": "openai/qwen4-max",
        "key_env": "QWEN_API_KEY",
        "base_env": "QWEN_BASE_URL",
        "env": ["ENABLE_WEB_SEARCH=false"],
        "effort": False,
    },
    "kimi-code": {
        "agent": "kimi-code",
        "model": "openai/kimi-k3.1-pro",
        "key_env": "KIMI_API_KEY",
        "base_env": "KIMI_BASE_URL",
        "env": ["KIMI_MODEL_CAPABILITIES=image_in,thinking"],
        "effort": False,
    },
}


def find_harbor() -> str:
    exe = shutil.which("harbor")
    if not exe:
        raise SystemExit("`harbor` CLI not found on PATH. Install Harbor first: pip install harbor")
    return exe


def build_command(work_dir: Path, tier: str, harness: str | None, model: str | None,
                  n_concurrent: int, task_names: list[str], effort: str,
                  timeout_multiplier: float, agent_version: str | None, oracle: bool) -> list[str]:
    tasks_dir = work_dir / "tasks" / tier
    jobs_dir = work_dir / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    job_name = f"{'oracle' if oracle else harness}__{tier}__{ts}"

    cmd = [
        find_harbor(), "run",
        "-p", str(tasks_dir),
        "-o", str(jobs_dir),
        "--job-name", job_name,
        "-n", str(n_concurrent),
    ]
    if timeout_multiplier != 1.0:
        cmd += ["--timeout-multiplier", str(timeout_multiplier)]
    for name in task_names:
        cmd += ["-t", name]

    if oracle:
        cmd += ["-a", "oracle"]
        return cmd

    spec = HARNESSES[harness]
    key_env = spec["key_env"]
    if not os.environ.get(key_env):
        raise SystemExit(f"Environment variable {key_env} is not set.")

    cmd += ["-a", spec["agent"], "-m", model or spec["model"]]
    if agent_version:
        cmd += ["--ak", f"version={agent_version}"]
    if spec.get("effort") and effort:
        cmd += ["--ak", f"reasoning_effort={effort}"]
    for kw in spec.get("kwargs", ()):
        cmd += ["--ak", kw]
    for ev in spec.get("env", ()):
        cmd += ["--ae", ev]
    base_url = os.environ.get(spec["base_env"], "").strip()
    if base_url:
        cmd += ["--ak", f"base_url={base_url}"]
    return cmd


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", type=Path, required=True, help="working directory created by harness.tasks make")
    ap.add_argument("--tier", default="open", choices=TIERS)
    ap.add_argument("--harness", choices=sorted(HARNESSES), help="agent harness to evaluate")
    ap.add_argument("--model", help="model id in <provider>/<model> format (overrides harness default)")
    ap.add_argument("--oracle", action="store_true", help="run Harbor's oracle agent to verify task setup")
    ap.add_argument("--items", nargs="*", help="optional clip IDs to restrict this run")
    ap.add_argument("-n", "--n-concurrent", type=int, default=4, help="parallel trials")
    ap.add_argument("--effort", default="high", help="reasoning effort for harnesses that support it")
    ap.add_argument("--timeout-multiplier", type=float, default=1.0, help="multiply task timeout (e.g. 2.0)")
    ap.add_argument("--agent-version", help="pin agent CLI version passed to Harbor")
    ap.add_argument("--dry-run", action="store_true", help="print the Harbor command without executing")
    a = ap.parse_args(argv)

    if not a.oracle and not a.harness:
        raise SystemExit("Pass either --oracle or --harness <name>.")

    manifest_path = a.work_dir / "tasks" / "manifest.jsonl"
    if not manifest_path.is_file():
        raise SystemExit(f"Missing manifest: {manifest_path}. Run `cameralogbench.harness.tasks make` first.")

    task_names: list[str] = []
    if a.items:
        wanted = set(a.items)
        rows = [r for r in read_jsonl(manifest_path) if r["tier"] == a.tier and r["clip_id"] in wanted]
        if not rows:
            raise SystemExit(f"No tasks matched --items {sorted(wanted)} under tier {a.tier}")
        task_names = [r["task_name"] for r in rows]

    cmd = build_command(a.work_dir, a.tier, a.harness, a.model, a.n_concurrent, task_names,
                        a.effort, a.timeout_multiplier, a.agent_version, a.oracle)
    if a.dry_run:
        print(" ".join(cmd))
        return
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main(sys.argv[1:])
