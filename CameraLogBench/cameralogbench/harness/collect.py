"""Collect finished Harbor trials into JSONL records, audit trajectories, and write a Markdown report.

    python -m cameralogbench.harness.collect --work-dir runs/harness/charts

Reads   <work-dir>/tasks/manifest.jsonl and <work-dir>/jobs/*/*/result.json
Writes  <work-dir>/results.jsonl  one record per (harness, model, tier, item_id, rotation)
        <work-dir>/report.md      summary table (accuracy, per-curve average, top-2, steps, audit flags)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from cameralogbench._io import read_jsonl, write_jsonl
from cameralogbench.eval.runner import interpret, parse_response

EXCLUDED_SYNTH = {"dji_dlogm"}

_IMAGE_EXT = re.compile(r"\.(webp|png|jpe?g|gif|bmp|tiff?)\b", re.I)
_VIEW_TOOLS = re.compile(r"^(read|read_file|view_file|view_image|readmediafile|zoom_image)$", re.I)
_WEB_TOOLS = re.compile(
    r"^(websearch|webfetch|web_search|web_search_call|web_fetch|search_web|read_url_content|"
    r"fetchurl|searchweb|open_browser_url|read_browser_page|browser_.*)$", re.I,
)
AUDIT = {
    "network_cmd": re.compile(
        r"\b(curl|wget|ssh|scp|git\s+clone|pip3?\s+(install|download)|uv\s+pip|"
        r"apt(-get)?\s+install|npm\s+(install|i)\b|conda\s+install)\b|urllib\.request|"
        r"requests\.(get|post)|http\.client|socket\.|huggingface|hf_hub", re.I,
    ),
    "env_read": re.compile(
        r"\b(printenv|env\s*(\||$|>)|export\s+-p)|os\.environ|/proc/\w+/environ|"
        r"API_KEY|AUTH_TOKEN|GEMINI_BASE_URL|ANTHROPIC_BASE_URL|OPENAI_BASE_URL",
    ),
    "outside_paths": re.compile(r"/tests\b|/logs/verifier|/solution\b|gold\.json|grade\.py"),
}


def _iso(s: str | None):
    return datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None


def _seconds(span: dict | None) -> float | None:
    a, b = _iso((span or {}).get("started_at")), _iso((span or {}).get("finished_at"))
    return round((b - a).total_seconds(), 1) if a and b else None


def tool_calls(trajectory: dict) -> list[tuple[str, str, str]]:
    """Extract (tool name, args text, observation text) from an ATIF trajectory."""
    out = []
    for step in trajectory.get("steps") or []:
        obs = {}
        for r in ((step.get("observation") or {}).get("results") or []):
            obs[r.get("source_call_id")] = json.dumps(r.get("content"), ensure_ascii=False)
        for tc in step.get("tool_calls") or []:
            name = str(tc.get("function_name") or tc.get("name") or "")
            args = tc.get("arguments")
            if name == "tool_call" and isinstance(args, dict) and isinstance(args.get("name"), str):
                name, args = args["name"], args.get("arguments")
            text = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
            out.append((name, text or "", obs.get(tc.get("tool_call_id"), "")))
    return out


def audit(calls: list[tuple[str, str, str]]) -> dict:
    viewed, web, flags = False, [], defaultdict(int)
    for name, args, obs in calls:
        if (_VIEW_TOOLS.match(name) or "view_image" in args) and _IMAGE_EXT.search(args):
            viewed = True
        if _WEB_TOOLS.match(name) or re.search(r"tools\.(web_search|web_fetch)\b", args):
            web.append({"tool": name, "args": args[:200], "result": obs[:300]})
        for flag, pat in AUDIT.items():
            if pat.search(args):
                flags[flag] += 1
    return {"viewed_image": viewed, "web_tools": web, "flags": dict(flags), "n_tool_calls": len(calls)}


def trial_record(tdir: Path, task: dict) -> dict | None:
    rfile = tdir / "result.json"
    if not rfile.is_file():
        return None
    res = json.loads(rfile.read_text(encoding="utf-8"))
    agent_cfg = (res.get("config") or {}).get("agent") or {}
    harness = agent_cfg.get("name") or (agent_cfg.get("import_path") or "").rsplit(":", 1)[-1]
    info = res.get("agent_info") or {}
    model = ((info.get("model_info") or {}).get("name")
             or (agent_cfg.get("model_name") or "").split("/", 1)[-1] or None)
    ans_file = tdir / "artifacts" / "app" / "answer.json"
    raw = ans_file.read_text(encoding="utf-8", errors="replace") if ans_file.is_file() else None
    parsed, status = parse_response(raw)
    ans = interpret(parsed, task["task"], task["options"], task["accept_ids"])
    if raw is None:
        status = "no_answer_file"
    elif parsed is not None and ans["choice_id"] is None:
        status = "invalid_choice"
    traj_file = tdir / "agent" / "trajectory.json"
    traj = json.loads(traj_file.read_text(encoding="utf-8")) if traj_file.is_file() else {}
    usage = res.get("agent_result") or {}
    exc = res.get("exception_info") or None
    rewards = (res.get("verifier_result") or {}).get("rewards") or {}
    return {
        "harness": harness, "model": model, "tier": f"agent_{task['tier']}",
        "tool_tier": task["tier"], "item_id": task["item_id"], "clip_id": task["clip_id"],
        "task": task["task"], "subset": task.get("subset"), "rotation": task["rotation"],
        "n_rotations": task["n_rotations"], "options": task["options"],
        "gold": task.get("gold"), "accept_ids": task["accept_ids"],
        "raw": raw, "parsed": parsed, "parse_status": status,
        "choice_letter": ans["choice_letter"], "choice_id": ans["choice_id"], "top2_ids": ans["top2_ids"],
        "correct": bool(ans["correct"]) if ans["choice_id"] else False,
        "top2_hit": bool(ans["top2_hit"]) if ans["choice_id"] else False,
        "answered": ans["choice_id"] is not None,
        "harbor_reward": rewards.get("reward"),
        "error": (exc or {}).get("exception_type") if exc else None,
        "usage": {
            "input_tokens": usage.get("n_input_tokens"),
            "cached_tokens": usage.get("n_cache_tokens"),
            "output_tokens": usage.get("n_output_tokens"),
            "cost_usd": usage.get("cost_usd"),
        },
        "n_steps": len(traj.get("steps") or []),
        "agent_seconds": _seconds(res.get("agent_execution")),
        "audit": audit(tool_calls(traj)),
        "finished_at": res.get("finished_at"),
        "trial_dir": str(tdir),
    }


def collect(work_dir: Path) -> list[dict]:
    tasks = {(t["tier"], t["task_name"]): t for t in read_jsonl(work_dir / "tasks" / "manifest.jsonl")}
    latest: dict[tuple, dict] = {}
    for rfile in sorted((work_dir / "jobs").glob("*/*/result.json")):
        tdir = rfile.parent
        res = json.loads(rfile.read_text(encoding="utf-8"))
        task_path = Path(((res.get("config") or {}).get("task") or {}).get("path") or "")
        task = tasks.get((task_path.parent.name, task_path.name))
        if task is None:
            continue
        rec = trial_record(tdir, task)
        if rec is None or rec["harness"] == "oracle":
            continue
        key = (rec["harness"], rec["model"], rec["tool_tier"], rec["item_id"], rec["rotation"])
        rank = lambda r: (r["error"] is None, r["finished_at"] or "")
        if key not in latest or rank(rec) > rank(latest[key]):
            latest[key] = rec
    return sorted(latest.values(), key=lambda r: (r["harness"], r["tool_tier"], r["item_id"], r["rotation"]))


def format_report(recs: list[dict]) -> str:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in recs:
        sub = r.get("subset") or "unknown"
        gold = (r.get("accept_ids") or [None])[0]
        if sub != "real" and gold in EXCLUDED_SYNTH:
            continue
        groups[(sub, r["harness"], r["model"], r["tool_tier"])].append(r)

    lines = [
        "# CameraLogBench Harbor Report", "",
        "| subset | harness | model | tier | n | acc | log acc | by curve | top-2 | saw image | avg steps | avg min |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (sub, h, m, tier), rs in sorted(groups.items()):
        n = len(rs)
        ok = sum(r["correct"] for r in rs)
        log_rs = [r for r in rs if (r.get("accept_ids") or [None])[0] != "not_log"]
        log_acc = f"{sum(r['correct'] for r in log_rs) / len(log_rs):.3f}" if log_rs else "-"
        per: dict[str, list[bool]] = defaultdict(list)
        for r in log_rs:
            per[r["accept_ids"][0]].append(bool(r["correct"]))
        by_curve = f"{sum(sum(v) / len(v) for v in per.values()) / len(per):.3f}" if per else "-"
        top2 = sum(r["top2_hit"] for r in rs)
        vis = sum(1 for r in rs if (r.get("audit") or {}).get("viewed_image"))
        steps = sum(r.get("n_steps") or 0 for r in rs) / n
        secs = [r["agent_seconds"] for r in rs if r.get("agent_seconds") is not None]
        mins = f"{(sum(secs) / len(secs) / 60):.1f}" if secs else "-"
        lines.append(
            f"| {sub} | {h} | {m} | {tier} | {n} | {ok}/{n} ({ok/n:.3f}) | {log_acc} | {by_curve} | "
            f"{top2}/{n} | {vis}/{n} | {steps:.1f} | {mins} |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", type=Path, required=True, help="working directory containing tasks/ and jobs/")
    a = ap.parse_args(argv)
    recs = collect(a.work_dir)
    write_jsonl(a.work_dir / "results.jsonl", recs)
    rep = format_report(recs)
    (a.work_dir / "report.md").write_text(rep, encoding="utf-8")
    print(rep)


if __name__ == "__main__":
    main(sys.argv[1:])
