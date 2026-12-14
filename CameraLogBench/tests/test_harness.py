"""Unit tests for the CameraLogBench Harbor harness package (no Docker or API calls required)."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from cameralogbench.eval.runner import interpret, parse_response
from cameralogbench.harness import collect, tasks
from cameralogbench.harness.assets import grade


def _sample_item(tmp_path: Path) -> tuple[dict, Path]:
    data_root = tmp_path / "data"
    img_rel = "frames/real_chart/RC001.webp"
    img_path = data_root / img_rel
    img_path.parent.mkdir(parents=True)
    Image.new("RGB", (32, 24), (120, 120, 120)).save(img_path, "WEBP", lossless=True)
    item = {
        "item_id": "RC001__curve",
        "clip_id": "RC001",
        "task": "curve",
        "input": {"image_webp": img_rel},
        "options": [
            "arri_logc3", "arri_logc4", "sony_slog3", "dji_dlog", "dji_dlogm",
            "red_log3g10", "canon_clog2", "canon_clog3", "bmd_film_gen5",
            "apple_log", "apple_log2", "fuji_flog2", "fuji_flog2c",
            "nikon_nlog", "kine_log3", "not_log", "undetermined",
        ],
        "gold": {"primary": "canon_clog3", "accept": ["canon_clog3"]},
        "meta": {"subset": "real_chart"},
    }
    return item, data_root


def test_build_task_and_verifier_agree(tmp_path: Path) -> None:
    item, data_root = _sample_item(tmp_path)
    out_tasks = tmp_path / "out" / "tasks"
    row = tasks.build_task(item, "open", rotation=0, k=2, tasks_dir=out_tasks, data_root=data_root, tag="t1")

    tdir = out_tasks / "open" / row["task_name"]
    assert (tdir / "instruction.md").is_file()
    assert (tdir / "task.toml").is_file()
    assert (tdir / "environment" / "frames" / "frame.webp").is_file()
    assert (tdir / "tests" / "grade.py").is_file()
    assert (tdir / "solution" / "solve.sh").is_file()

    gold = json.loads((tdir / "tests" / "gold.json").read_text(encoding="utf-8"))
    ans_text = '{"open_answer": "C-Log3", "evidence": ["floor ~128"], "top2": ["H", "N"], "choice": "H"}'
    g = grade.grade(ans_text, gold)
    parsed, _ = parse_response(ans_text)
    r = interpret(parsed, "curve", row["options"], row["accept_ids"])
    assert g["reward"] == 1 and bool(r["correct"])
    assert g["choice_id"] == r["choice_id"] == "canon_clog3"
    assert g["top2"] == 1 and bool(r["top2_hit"])


def test_audit_detects_image_view_and_flags() -> None:
    traj = {
        "steps": [
            {"tool_calls": [
                {"function_name": "read_file", "arguments": {"path": "/app/frame.webp"}, "tool_call_id": "1"},
                {"function_name": "bash", "arguments": {"command": "cat /tests/gold.json"}, "tool_call_id": "2"},
            ]},
        ]
    }
    res = collect.audit(collect.tool_calls(traj))
    assert res["viewed_image"] is True
    assert res["flags"].get("outside_paths") == 1
