"""Verifier for one CameraLogBench Harbor task: grade /app/answer.json against /tests/gold.json.

Standard library only. Runs in a separate no-network verifier container after the agent finishes.
Matches the option-letter parsing rules of cameralogbench.eval.runner.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_LETTER = re.compile(r"^\s*[\(\[]?([A-Za-z])[\)\]\.:]?(?:\s|$)")
MAX_BYTES = 200_000


def letter_to_id(value, options: list[str], labels: list[str]):
    if value is None:
        return None
    s = str(value).strip()
    m = _LETTER.match(s)
    if m:
        i = LETTERS.find(m.group(1).upper())
        return options[i] if 0 <= i < len(options) else None
    low = s.lower()
    for o, lab in zip(options, labels):
        if low in (o.lower(), lab.lower()):
            return o
    return None


def parse_answer(text: str):
    """Return the parsed answer dict, or None. Accepts fenced or chatty text containing one JSON object."""
    s, e = text.find("{"), text.rfind("}")
    if not 0 <= s < e:
        return None
    try:
        v = json.loads(text[s:e + 1])
    except ValueError:
        return None
    return v if isinstance(v, dict) else None


def grade(answer_text, gold: dict) -> dict:
    options, labels, accept = gold["options"], gold["labels"], gold["accept"]
    out = {"answered": 0, "reward": 0, "top2": 0, "choice_id": None}
    parsed = parse_answer(answer_text) if answer_text else None
    if parsed is None:
        return out
    cid = letter_to_id(parsed.get("choice"), options, labels)
    if cid is None:
        return out
    top2 = []
    raw = parsed.get("top2")
    for x in (raw if isinstance(raw, list) else [raw] if raw else []):
        t = letter_to_id(x, options, labels)
        if t and t not in top2:
            top2.append(t)
    top2 = top2[:2] or [cid]
    out.update(answered=1, reward=int(cid in accept), top2=int(any(t in accept for t in top2)), choice_id=cid)
    return out


def main(answer_path: str = "/app/answer.json", gold_path: str = "/tests/gold.json",
         out_dir: str = "/logs/verifier") -> None:
    gold = json.loads(Path(gold_path).read_text(encoding="utf-8"))
    p = Path(answer_path)
    text = None
    if p.is_file() and not p.is_symlink() and p.stat().st_size <= MAX_BYTES:
        text = p.read_text(encoding="utf-8", errors="replace")
    res = grade(text, gold)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "reward.json").write_text(json.dumps({k: res[k] for k in ("reward", "top2", "answered")}))
    (out / "grade.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main(*sys.argv[1:])
