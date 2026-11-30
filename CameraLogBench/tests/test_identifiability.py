"""Tests for multi-frame photometric identifiability and feasible-set scoring."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from cameralogbench import curves, evidence
from cameralogbench.eval import runner, score
from cameralogbench.synth.colorops import encode_chart_linear
from cameralogbench.taxonomy import OPTION_SET_CURVE_EXT2

MINI = Path(__file__).parent / "fixtures" / "mini"


def test_transfer_family_groups_identical_oetfs():
    assert evidence.transfer_family("apple_log2") == evidence.transfer_family("apple_log")
    assert evidence.transfer_family("fuji_flog2c") == evidence.transfer_family("fuji_flog2")
    assert evidence.transfer_family("sony_slog3") != evidence.transfer_family("dji_dlog")
    assert evidence.transfer_family("not_log") == "not_log"


def test_aggregate_clip_evidence_unions_ruled_out_and_computes_pure_ties():
    def _mock_ev(ruled_map: dict[str, float], clip_bonus: dict[str, float] | None = None):
        cc = {}
        for cid in ("arri_logc3", "sony_slog3", "dji_dlog", "apple_log", "dji_dlogm"):
            blk_pen = ruled_map.get(cid, 0.0)
            cm = (clip_bonus or {}).get(cid, 0.0)
            terms = {"black": blk_pen, "negative": 0.0, "imaginary": 0.0, "exposure": 0.1, "clip_match": cm}
            cc[cid] = {
                "black_expected": 95.0, "black_delta": 10.0, "black_violation_cv": blk_pen * 10.0,
                "decoded_negative_fraction": 0.0, "imaginary_fraction": 0.0, "purity_p99": 0.5,
                "exposure_key": 0.18, "exposure_offset_stops": 0.0, "clip_expected": 1023,
                "plateau_minus_clip_cv": None, "plateau_matches_ei": [800] if cm < 0 else [],
                "formula_confidence": curves.CURVE_SPECS[cid].confidence,
                "gamut_used": curves.CURVE_SPECS[cid].gamut_id or "rec2020",
                "penalty_terms": terms, "penalty": round(sum(terms.values()), 4), "score": 0.2,
            }
        pred = evidence.classical_prediction(cc)
        return {
            "clip_id": "C001", "image": "f.webp",
            "black": {"estimate_cv": 120.0, "fine_floor_cv": 115.0, "violation_tol_cv": 5.0,
                      "pixel_p0_1_cv": 110.0, "floor_spread_cv": 10.0, "noise_at_floor_cv": 4.0,
                      "has_true_black": False},
            "highlight": {"max_cv": 850.0, "robust_max_cv": 840.0, "plateau_cv": None,
                          "plateau_rgb_cv": {"R": None, "G": None, "B": None}, "clipped_fraction": 0.0,
                          "note": "no plateau"},
            "expected_table": {}, "curve_consistency": cc, "classical_prediction": pred, "warnings": [],
            "elapsed_s": 0.1,
        }

    # Frame 1 rules out apple_log; Frame 2 rules out dji_dlog and gives arri_logc3 an asymmetric clip bonus
    ev1 = _mock_ev({"apple_log": 2.0})
    ev2 = _mock_ev({"dji_dlog": 1.5}, clip_bonus={"arri_logc3": -0.5})
    pooled = evidence.aggregate_clip_evidence([ev1, ev2], "C001", ["p25", "p50"])
    ident = pooled["identifiability"]

    assert set(pooled["classical_prediction"]["ruled_out"]) == {"apple_log", "dji_dlog"}
    # Verified surviving candidates: arri_logc3, sony_slog3 (dji_dlogm is unverified and excluded)
    assert ident["feasible_candidates"] == ["arri_logc3", "sony_slog3"]
    assert ident["n_feasible"] == 2
    assert ident["tier"] == "narrow"
    # Pure physical penalty ignores asymmetric clip_match bonus, so both survivors tie at 0.0
    assert ident["tied_best_pure_physical"] == ["arri_logc3", "sony_slog3"]
    assert ident["best_pure_physical_penalty"] == 0.0


def test_common_scene_certificate_finds_and_verifies_shared_latent_scene(tmp_path):
    # Moderate-contrast, low-saturation Rec.709 scene encoded in DJI D-Log admits an exact
    # shared-scene (one u, one global exposure scalar, zero WB) dual encoding with Sony S-Log3.
    h, w = 64, 64
    yy, xx = np.mgrid[:h, :w]
    base = 0.08 + 0.35 * (xx / w)
    lin709 = np.stack([base * 1.02, base, base * 0.98], axis=-1)
    img16, _ = encode_chart_linear(lin709, "dji_dlog")
    img8_bgr = (img16 >> 8).astype(np.uint8)[..., ::-1]
    p = tmp_path / "scene.png"
    assert cv2.imwrite(str(p), img8_bgr)

    cert = evidence.find_common_scene_certificate([str(p)], "dji_dlog", "sony_slog3", require_rec709=True)
    assert cert["verified"] is True
    assert cert["frames"][0]["max_abs8_source"] == 0
    assert cert["frames"][0]["max_abs8_target"] == 0
    assert cert["frames"][0]["sha256_original"] == cert["frames"][0]["sha256_source"] == cert["frames"][0]["sha256_target"]

    # High-contrast saturated scene spanning deep shadows to highlights cannot share a single
    # global exposure between vastly different slopes (LogC4 vs Apple Log) -> cleanly fails.
    lin_hard = np.zeros((32, 32, 3), dtype=np.float64)
    lin_hard[:16, :, :] = 0.002
    lin_hard[16:, :, 0] = 6.0
    lin_hard[16:, :, 1] = 0.2
    lin_hard[16:, :, 2] = 0.2
    img16_h, _ = encode_chart_linear(lin_hard, "arri_logc4")
    p_hard = tmp_path / "hard.png"
    assert cv2.imwrite(str(p_hard), (img16_h >> 8).astype(np.uint8)[..., ::-1])
    neg = evidence.find_common_scene_certificate([str(p_hard)], "arri_logc4", "apple_log", require_rec709=True)
    assert neg["verified"] is False


def test_load_evidence_supports_certified_observation_labels(tmp_path):
    obs_path = tmp_path / "obs_labels.jsonl"
    obs_path.write_text(json.dumps({
        "item_id": "R127__curve",
        "provenance_label": "dji_dlog",
        "verified_admissible_encodings": ["dji_dlog", "sony_slog3"],
        "observationally_ambiguous": True,
        "exhaustive": False,
    }) + "\n", encoding="utf-8")
    ev_map = score.load_evidence([obs_path])
    assert "R127" in ev_map
    assert ev_map["R127"]["feasible"] == ["dji_dlog", "sony_slog3"]
    assert ev_map["R127"]["observationally_ambiguous"] is True


def test_evidence_k3_cli_and_score_with_identifiability(tmp_path):
    ev_out = tmp_path / "formula_k3.jsonl"
    try:
        assert evidence.main([
            "--annotations", str(MINI / "annotations" / "real.jsonl"),
            "--data-root", str(MINI), "--frames", "k3", "--out", str(ev_out), "--workers", "1",
        ]) == 0
    finally:
        evidence.set_candidates(curves.CURVE_IDS)

    recs = [json.loads(l) for l in ev_out.read_text().splitlines()]
    assert len(recs) == 1 and recs[0]["frames_mode"] == "k3"
    assert isinstance(recs[0]["feasible_candidates"], list)
    ev_path = tmp_path / "formula_k3.evidence.jsonl"
    evs = [json.loads(l) for l in ev_path.read_text().splitlines()]
    assert len(evs) == 1 and evs[0]["n_frames"] == 3 and "identifiability" in evs[0]

    # Run dry-run evaluation and score both without and with --evidence
    run_out = tmp_path / "run.jsonl"
    assert runner.main([
        "--annotations", str(MINI / "annotations" / "real.jsonl"),
        "--data-root", str(MINI), "--out", str(run_out),
        "--models", "m", "--tiers", "zero_shot", "--frames", "k3",
        "--rotations", "1", "--dry-run", "--workers", "1",
    ]) == 0

    rep_plain = tmp_path / "plain"
    assert score.main(["--results", str(run_out), "--annotations", str(MINI / "annotations" / "real.jsonl"),
                       "--report", str(rep_plain)]) == 0
    assert "## 6. Photometric identifiability" not in rep_plain.with_suffix(".md").read_text()
    with rep_plain.with_suffix(".csv").open() as f:
        assert next(csv.reader(f)) == score.CSV_COLS

    rep_ev = tmp_path / "with_ev"
    assert score.main(["--results", str(run_out), "--annotations", str(MINI / "annotations" / "real.jsonl"),
                       "--evidence", str(ev_path), "--report", str(rep_ev)]) == 0
    md = rep_ev.with_suffix(".md").read_text()
    assert "## 6. Photometric identifiability and feasible-set analysis" in md
    with rep_ev.with_suffix(".csv").open() as f:
        assert next(csv.reader(f)) == score.CSV_COLS + score.IDENT_CSV_COLS


def test_score_identifiability_metrics_exact_numbers_and_curve_absent_split():
    opts = list(OPTION_SET_CURVE_EXT2)
    ev_map = {
        # Clip A: uniquely constrained to sony_slog3
        "A": {"feasible": ["sony_slog3"], "ruled_out": [c for c in opts if c not in ("sony_slog3", "not_log", "undetermined")],
              "tied_pure": ["sony_slog3"], "tier": "unique", "has_true_black": True, "has_highlight_plateau": False,
              "frames_mode": "k3"},
        # Clip B: ambiguous between fuji_flog2 and fuji_flog2c (apple_log ruled out)
        "B": {"feasible": ["fuji_flog2", "fuji_flog2c"], "ruled_out": ["apple_log"],
              "tied_pure": ["fuji_flog2", "fuji_flog2c"], "tier": "narrow", "has_true_black": False,
              "has_highlight_plateau": False, "frames_mode": "k3"},
    }
    base = {"model": "m", "tier": "zero_shot", "image_variant": "webp", "frames_mode": "k3",
            "rotation": 0, "n_rotations": 1, "ts": "2026-11-30T10:00:00+08:00", "choice_letter": "A"}
    # Curve task: on A picks ruled-out apple_log (wrong, violation); on B picks fuji_flog2 when gold is fuji_flog2c
    # (wrong top-1, but feasible_hit=True, tied_phys_hit=True, tf_acc=True!)
    curve_recs = [
        dict(base, item_id="A__curve", clip_id="A", task="curve", options=opts,
             gold={"primary": "sony_slog3", "accept": ["sony_slog3"]}, accept_ids=["sony_slog3"],
             choice_id="apple_log", correct=False, top2_hit=False),
        dict(base, item_id="B__curve", clip_id="B", task="curve", options=opts,
             gold={"primary": "fuji_flog2c", "accept": ["fuji_flog2c"]}, accept_ids=["fuji_flog2c"],
             choice_id="fuji_flog2", correct=False, top2_hit=True),
    ]
    m_curve = score.group_metrics(curve_recs, {}, {}, evidence_map=ev_map)
    assert m_curve["ev_n"] == 2
    assert m_curve["acc_top1"] == 0.0
    assert m_curve["tf_acc"] == 0.5          # B hits transfer family (fuji_flog2 == fuji_flog2c OETF)
    assert m_curve["feasible_hit"] == 0.5    # B is feasible, A is not
    assert m_curve["tied_phys_hit"] == 0.5   # B is in tied_pure
    assert m_curve["phys_viol_rate"] == 0.5  # A picked ruled-out apple_log

    # curve_absent task: on A removing sony_slog3 leaves 0 feasible curves (abstain mandated -> model abstains);
    # on B removing fuji_flog2c leaves fuji_flog2 still feasible (model switches to feasible fuji_flog2)
    absent_recs = [
        dict(base, item_id="A__curve_absent", clip_id="A", task="curve_absent", twin_of="A__curve",
             options=[o for o in opts if o != "sony_slog3"],
             gold={"primary": "undetermined", "accept": ["undetermined"]}, accept_ids=["undetermined"],
             choice_id="undetermined", correct=True, top2_hit=None),
        dict(base, item_id="B__curve_absent", clip_id="B", task="curve_absent", twin_of="B__curve",
             options=[o for o in opts if o != "fuji_flog2c"],
             gold={"primary": "undetermined", "accept": ["undetermined"]}, accept_ids=["undetermined"],
             choice_id="fuji_flog2", correct=False, top2_hit=None),
    ]
    m_abs = score.group_metrics(absent_recs, {}, {}, evidence_map=ev_map)
    assert m_abs["absent_no_feasible_n"] == 1 and m_abs["absent_no_feasible_abstain"] == 1.0
    assert m_abs["absent_has_feasible_n"] == 1 and m_abs["absent_has_feasible_abstain"] == 0.0
    assert m_abs["absent_switch_feasible"] == 1.0 and m_abs["absent_switch_ruled_out"] == 0.0
