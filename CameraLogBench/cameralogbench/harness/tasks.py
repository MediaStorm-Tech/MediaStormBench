"""Build Harbor tasks and base Docker images for CameraLogBench agent evaluations.

    python -m cameralogbench.harness.tasks images
    python -m cameralogbench.harness.tasks make \
        --data-root data/CameraLogBench --subset real_chart --out runs/harness/charts

Each Harbor task wraps one curve-identification item in one option order and tool tier:

    <out>/tasks/<tier>/q<hash>/
        instruction.md          API prompt adapted to container file paths; answer written to /app/answer.json
        task.toml               Harbor task spec (allowlist network during agent phase, separate no-network verifier)
        environment/            FROM clb-harness:<tier>-v5 + neutral frame files (/app/frame*.webp)
        tests/                  grade.py, test.sh, gold.json (uploaded only in verifier phase)
        solution/solve.sh       writes the gold answer (for `harbor` oracle self-check)
    <out>/tasks/manifest.jsonl  host-only mapping from opaque task folder to clip metadata
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from cameralogbench import taxonomy
from cameralogbench._io import read_jsonl, write_jsonl
from cameralogbench.eval import prompts
from cameralogbench.eval.runner import file_sha1, gold_accept, rotate_options, sha1_text

PKG_ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).resolve().parent / "assets"

TIERS = ("restricted", "open")
TOOLKIT_VERSION = "v5"
HARNESS_PROMPT_VERSION = "h2"
IMAGE = "clb-harness"
ANSWER_PATH = "/app/answer.json"
TIME_LIMIT_MIN = 30

_REFERENCE_TEXT = ("/app/reference/camera_log_digest.md is a digest of the camera manufacturers' white papers "
                   "(encoding formulas and key code values).")
_ENV_TEXT = {
    "restricted": (
        "You are working in a Linux container without network access. Python 3 with NumPy, Pillow and OpenCV is "
        f"installed; no other package can be installed. {_REFERENCE_TEXT}"
    ),
    "open": (
        "You are working in a Linux container without network access. Python 3 with NumPy, SciPy, Pillow, OpenCV, "
        "scikit-image, Matplotlib, colour-science and OpenColorIO is installed; no other package can be installed. "
        f"{_REFERENCE_TEXT} The `logtool` command decodes a frame with any candidate encoding; /app/TOOLS.md lists "
        "what is available."
    ),
}
_ATTACHED = "When images are attached, each one is"
_JSON_ONLY = " Answer strictly with a single JSON object and nothing else."
_RESPOND = "Respond with a single JSON object and nothing else:\n"


def image_tag(tier: str) -> str:
    return f"{IMAGE}:{tier}-{TOOLKIT_VERSION}"


def task_name(tag: str, clip_id: str, rotation: int) -> str:
    """Opaque folder name so the container hostname never exposes the clip ID."""
    return "q" + sha1_text(f"{tag}|{clip_id}|{rotation}")[:10]


def frame_files(item: dict) -> list[tuple[str, str, str | None]]:
    """Return (relative path under data_root, filename inside /app, position) for each frame."""
    inp = item["input"]
    if inp.get("frames_webp"):
        return [(f, f"frame_{pos}.webp", pos) for f, pos in zip(inp["frames_webp"], inp["frame_positions"])]
    return [(inp["image_webp"], "frame.webp", None)]


def instruction(item: dict, options: list[str], tier: str) -> str:
    """Adapt the zero-shot API prompt to container file paths while keeping question and schema identical."""
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r}; expected one of {TIERS}")
    sys_prompt = prompts.SYSTEM_PROMPT
    if _ATTACHED not in sys_prompt or not sys_prompt.endswith(_JSON_ONLY):
        raise RuntimeError("cameralogbench.eval.prompts.SYSTEM_PROMPT changed; update harness wrapper")
    preamble = sys_prompt[:-len(_JSON_ONLY)].replace(_ATTACHED, "Each image file named below is")
    frames = frame_files(item)
    positions = [p for _, _, p in frames if p]
    parts = prompts.build_user_text(item["task"], "zero_shot", options,
                                    frame_positions=positions if len(positions) > 1 else None).split("\n\n")
    if not parts[-1].startswith(_RESPOND):
        raise RuntimeError("cameralogbench.eval.prompts reply clause changed; update harness wrapper")
    schema = parts[-1][len(_RESPOND):]
    paths = ", ".join(f"/app/{name}" for _, name, _ in frames)
    if len(frames) == 1:
        where = f"The frame is the file {paths} (lossless WebP, 8-bit)."
    else:
        at = ", ".join(prompts._POS_WORDS.get(p, p) for p in positions)
        where = (f"{len(frames)} frames from the same clip, in time order, taken at {at} of its duration, are the "
                 f"files {paths} (lossless WebP, 8-bit). They share one encoding; use all of them.")
    answer = (f"When you have decided, write your answer to {ANSWER_PATH} as a single JSON object and nothing "
              f"else:\n{schema}\nA missing or unparsable {ANSWER_PATH} counts as no answer.")
    return "\n\n".join([preamble, where, _ENV_TEXT[tier], *parts[1:-1], answer]) + "\n"


def task_toml(meta: dict, time_limit_min: int = TIME_LIMIT_MIN) -> str:
    lines = [f'{k} = {json.dumps(v)}' for k, v in meta.items()]
    return (
        'schema_version = "1.4"\n'
        f'artifacts = ["{ANSWER_PATH}"]\n\n'
        "[metadata]\n" + "\n".join(lines) + "\n\n"
        "[verifier]\n"
        "timeout_sec = 180.0\n"
        'environment_mode = "separate"\n'
        'network_mode = "no-network"\n\n'
        "[agent]\n"
        f"timeout_sec = {float(time_limit_min) * 60.0}\n"
        'network_mode = "allowlist"\n\n'
        "[environment]\n"
        'network_mode = "public"\n'
        "build_timeout_sec = 900.0\n"
        'os = "linux"\n'
        "cpus = 2\n"
        "memory_mb = 3072\n"
    )


def build_task(item: dict, tier: str, rotation: int, k: int, tasks_dir: Path, data_root: Path,
               tag: str = "eval", time_limit_min: int = TIME_LIMIT_MIN) -> dict:
    """Create one Harbor task directory and return its manifest record."""
    options = rotate_options(list(item["options"]), rotation, k)
    for o in options:
        taxonomy.option_label(o)
    accept = gold_accept(item["task"], item.get("gold") or {}, options)
    if not accept:
        raise ValueError(f"{item['item_id']}: gold not among the options")
    name = task_name(tag, item["clip_id"], rotation)
    tdir = tasks_dir / tier / name
    if tdir.exists():
        shutil.rmtree(tdir)
    (tdir / "environment" / "frames").mkdir(parents=True)
    (tdir / "tests").mkdir()
    (tdir / "solution").mkdir()

    frames = []
    for rel, inside, pos in frame_files(item):
        src = data_root / rel
        shutil.copyfile(src, tdir / "environment" / "frames" / inside)
        frames.append({"file": inside, "position": pos, "sha1": file_sha1(str(src))})
    (tdir / "environment" / "Dockerfile").write_text(f"FROM {image_tag(tier)}\nCOPY frames/ /app/\n", encoding="utf-8")

    text = instruction(item, options, tier)
    (tdir / "instruction.md").write_text(text, encoding="utf-8")
    meta = {
        "tier": tier, "rotation": rotation, "n_rotations": k,
        "prompt_version": prompts.PROMPT_VERSION,
        "harness_prompt_version": HARNESS_PROMPT_VERSION,
        "toolkit_version": TOOLKIT_VERSION,
        "time_limit_min": int(time_limit_min),
    }
    (tdir / "task.toml").write_text(task_toml(meta, time_limit_min), encoding="utf-8")

    gold = {"options": options, "labels": [taxonomy.option_label(o) for o in options], "accept": accept}
    (tdir / "tests" / "gold.json").write_text(json.dumps(gold), encoding="utf-8")
    for f in ("grade.py", "test.sh"):
        shutil.copyfile(ASSETS / f, tdir / "tests" / f)
    (tdir / "tests" / "test.sh").chmod(0o755)

    letter = prompts.LETTERS[options.index(accept[0])]
    solve = tdir / "solution" / "solve.sh"
    solve.write_text(f"#!/bin/bash\necho '{{\"choice\": \"{letter}\", \"top2\": [\"{letter}\"]}}' > {ANSWER_PATH}\n",
                     encoding="utf-8")
    solve.chmod(0o755)

    return {
        "task_name": name, "tier": tier, "item_id": item["item_id"], "clip_id": item["clip_id"],
        "task": item["task"], "subset": (item.get("meta") or {}).get("subset"), "rotation": rotation,
        "n_rotations": k, "options": options, "accept_ids": accept, "gold": item.get("gold"),
        "item_meta": item.get("meta"), "frames": frames, "instruction_sha1": sha1_text(text), **meta,
    }


def load_items(subset: str, clip_ids: list[str] | None, data_root: Path, task: str = "curve") -> list[dict]:
    rows = [r for r in read_jsonl(data_root / "annotations" / f"{subset}.jsonl") if r["task"] == task]
    if clip_ids:
        by = {r["clip_id"]: r for r in rows}
        missing = [c for c in clip_ids if c not in by]
        if missing:
            raise SystemExit(f"{subset}: unknown clip ids {missing}")
        rows = [by[c] for c in clip_ids]
    return rows


def make(out_dir: Path, data_root: Path, subset: str, clip_ids: list[str] | None = None,
         tiers: list[str] = ("open",), rotations: int = 1, k: int = 2,
         tag: str | None = None, time_limit_min: int = TIME_LIMIT_MIN) -> list[dict]:
    tasks_dir = out_dir / "tasks"
    items = load_items(subset, clip_ids, data_root)
    manifest = tasks_dir / "manifest.jsonl"
    before = read_jsonl(manifest) if manifest.is_file() else []
    salt = tag or out_dir.name
    rows = [build_task(it, tier, r, k, tasks_dir, data_root, salt, time_limit_min)
            for tier in tiers for it in items for r in range(rotations)]
    seen = {(x["tier"], x["task_name"]) for x in rows}
    old = [r for r in before if (r["tier"], r["task_name"]) not in seen]
    write_jsonl(manifest, old + rows)
    return rows


def build_images(tiers: list[str], platform: str | None = None) -> None:
    """Build the restricted and/or open Harbor base Docker images."""
    with tempfile.TemporaryDirectory(prefix="clb_harness_ctx_") as tmp:
        ctx = Path(tmp)
        (ctx / "toolkit" / "logcurves").mkdir(parents=True)
        (ctx / "reference").mkdir()
        for f in ("curves.py", "taxonomy.py"):
            src = (PKG_ROOT / f).read_text(encoding="utf-8").replace("cameralogbench", "logcurves")
            (ctx / "toolkit" / "logcurves" / f).write_text(src, encoding="utf-8")
        (ctx / "toolkit" / "logcurves" / "__init__.py").write_text("", encoding="utf-8")
        shutil.copyfile(ASSETS / "logtool.py", ctx / "toolkit" / "logtool.py")
        shutil.copyfile(PKG_ROOT / "reference" / "digest_ext2.md", ctx / "reference" / "camera_log_digest.md")
        for f in ("Dockerfile", "TOOLS.md"):
            shutil.copyfile(ASSETS / f, ctx / f)
        for tier in tiers:
            tag = image_tag(tier)
            cmd = ["docker", "build", "--target", tier, "-t", tag, str(ctx)]
            if platform:
                cmd[2:2] = ["--platform", platform]
            subprocess.run(cmd, check=True)
            print(f"built {tag}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    im = sub.add_parser("images", help="build the Harbor base Docker images")
    im.add_argument("--tiers", nargs="+", default=list(TIERS), choices=TIERS)
    im.add_argument("--platform", help="target platform, e.g. linux/amd64")

    mk = sub.add_parser("make", help="generate Harbor task folders from released annotations")
    mk.add_argument("--data-root", type=Path, default=Path("data/CameraLogBench"))
    mk.add_argument("--subset", required=True, help="subset name under annotations/<subset>.jsonl")
    mk.add_argument("--out", type=Path, required=True, help="working directory (writes <out>/tasks/)")
    mk.add_argument("--items", nargs="*", help="optional clip IDs (default: entire subset)")
    mk.add_argument("--tiers", nargs="+", default=["open"], choices=TIERS)
    mk.add_argument("--rotations", type=int, default=1, help="number of option orders (default: 1)")
    mk.add_argument("--k", type=int, default=2, help="CircularEval rotation denominator")
    mk.add_argument("--time-limit-min", type=int, default=TIME_LIMIT_MIN, help="minutes per task")

    a = ap.parse_args(argv)
    if a.cmd == "images":
        build_images(a.tiers, a.platform)
        return
    rows = make(a.out, a.data_root, a.subset, a.items, a.tiers, a.rotations, a.k,
                time_limit_min=a.time_limit_min)
    print(f"wrote {len(rows)} tasks -> {a.out / 'tasks'}")


if __name__ == "__main__":
    main(sys.argv[1:])
