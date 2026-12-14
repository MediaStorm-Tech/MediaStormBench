#!/usr/bin/env python3
"""logtool - decode a frame with a candidate camera log encoding (open tool tier).

    logtool list                                  candidate encodings and their key 10-bit code values
    logtool decode <encoding> <image> [-o out.png] [--npy out.npy] [--exposure STOPS] [--ei EI]
    logtool decode-all <image> -d <outdir>        one Rec.709 preview per candidate + a table of statistics
    logtool patch <image> X Y W H                 mean code value of a rectangle + its linear value per candidate
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from logcurves import curves, taxonomy  # noqa: E402

CANDIDATES = [c for c in taxonomy.OPTION_SETS_CURVE["ext2"] if c not in taxonomy.ABSTAIN_IDS]


def load_code(path: str) -> np.ndarray:
    """Image file -> float RGB code values in [0, 1] (8-bit / 255, 16-bit / 65535)."""
    im = Image.open(path)
    a = np.asarray(im.convert("RGB") if im.mode not in ("RGB", "I;16") else im)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    return a.astype(np.float64) / (65535.0 if a.dtype == np.uint16 else 255.0)


def to_linear(code: np.ndarray, curve_id: str, ei=None) -> np.ndarray:
    return np.asarray(curves.decode(curve_id, code, ei), dtype=np.float64)


def to_rec709_linear(linear_native: np.ndarray, curve_id: str) -> np.ndarray:
    gamut = curves.curve_gamut(curve_id)
    if not gamut or gamut == "rec709":
        return linear_native
    return linear_native @ curves.gamut_to_xyz(gamut).T @ curves.xyz_to_gamut("rec709").T


def rec709_oetf(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x < 0.018, 4.5 * x, 1.099 * np.power(x, 0.45) - 0.099)


def linear_stats(lin: np.ndarray, lin709: np.ndarray) -> dict:
    luma = 0.2126 * lin709[..., 0] + 0.7152 * lin709[..., 1] + 0.0722 * lin709[..., 2]
    p = np.percentile(luma, [0.1, 1, 50, 99, 99.9])
    return {"luma_p0.1": p[0], "luma_p1": p[1], "luma_median": p[2], "luma_p99": p[3], "luma_p99.9": p[4],
            "negative_native": float(np.mean(lin.min(axis=-1) < -1e-4)),
            "negative_rec709": float(np.mean(lin709.min(axis=-1) < -1e-4)),
            "above_1.0": float(np.mean(lin709.max(axis=-1) > 1.0))}


def cmd_list(_a) -> None:
    print(f"{'id':16s} {'encoding / gamut':56s} {'black':>6s} {'18%grey':>8s} {'90%white':>9s} {'clip':>6s}  EI")
    for c in CANDIDATES:
        e = curves.expected_code_values(c)
        cv = e["cv10"]
        print(f"{c:16s} {taxonomy.option_label(c):56s} {cv['black']:6d} {cv['grey18']:8d} {cv['white90']:9d} "
              f"{cv['clip']:6d}  {e['ei_dependence']}")
    print("\nCode values are 10-bit full range (0-1023); an 8-bit pixel value times 1023/255 gives this scale.\n"
          "EI: 'curve' = the curve changes with exposure index (pass --ei), 'clip_only' = only the clip level does.")


def cmd_decode(a) -> None:
    code = load_code(a.image)
    lin = to_linear(code, a.encoding, a.ei)
    lin709 = to_rec709_linear(lin, a.encoding) * (2.0 ** a.exposure)
    for k, v in linear_stats(lin, lin709).items():
        print(f"{k:16s} {v:.5f}")
    if a.npy:
        np.save(a.npy, lin.astype(np.float32))
        print(f"scene-linear (native gamut, before --exposure) -> {a.npy}")
    if a.out:
        Image.fromarray(np.round(rec709_oetf(lin709) * 255).astype(np.uint8)).save(a.out)
        print(f"Rec.709 preview -> {a.out}")


def cmd_decode_all(a) -> None:
    code = load_code(a.image)
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{'id':16s} {'luma_p1':>9s} {'median':>9s} {'luma_p99':>9s} {'neg_native':>11s} {'neg_709':>9s} {'>1.0':>7s}")
    for c in CANDIDATES:
        lin = to_linear(code, c)
        lin709 = to_rec709_linear(lin, c)
        s = linear_stats(lin, lin709)
        Image.fromarray(np.round(rec709_oetf(lin709) * 255).astype(np.uint8)).save(out / f"{c}.png")
        print(f"{c:16s} {s['luma_p1']:9.4f} {s['luma_median']:9.4f} {s['luma_p99']:9.4f} "
              f"{s['negative_native']:11.4f} {s['negative_rec709']:9.4f} {s['above_1.0']:7.4f}")
    print(f"\nRec.709 previews -> {out}/<id>.png (scene-linear 0.18 = mid grey; no exposure change, no tone mapping)")


def cmd_patch(a) -> None:
    code = load_code(a.image)
    h, w = code.shape[:2]
    x0, y0 = max(0, a.x), max(0, a.y)
    x1, y1 = min(w, a.x + a.w), min(h, a.y + a.h)
    if x1 <= x0 or y1 <= y0:
        sys.exit(f"rectangle outside the image ({w} x {h})")
    patch = code[y0:y1, x0:x1].reshape(-1, 3)
    mean, sd = patch.mean(axis=0), patch.std(axis=0)
    print(f"rectangle x={x0}..{x1} y={y0}..{y1} ({len(patch)} px)")
    print("mean code value  8-bit  R G B: " + " ".join(f"{v * 255:7.2f}" for v in mean))
    print("mean code value 10-bit  R G B: " + " ".join(f"{v * 1023:7.1f}" for v in mean))
    print("std (10-bit)            R G B: " + " ".join(f"{v * 1023:7.2f}" for v in sd))
    print(f"\n{'id':16s} {'lin R':>9s} {'lin G':>9s} {'lin B':>9s} {'709 R':>9s} {'709 G':>9s} {'709 B':>9s}  stops vs 18% grey (G)")
    for c in CANDIDATES:
        lin = to_linear(mean[None, :], c)[0]
        l709 = to_rec709_linear(lin[None, :], c)[0]
        stops = np.log2(max(lin[1], 1e-9) / 0.18)
        print(f"{c:16s} {lin[0]:9.4f} {lin[1]:9.4f} {lin[2]:9.4f} {l709[0]:9.4f} {l709[1]:9.4f} {l709[2]:9.4f}  {stops:+.2f}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="logtool", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="candidate encodings and key code values").set_defaults(fn=cmd_list)
    d = sub.add_parser("decode", help="decode the image as one candidate encoding")
    d.add_argument("encoding", choices=CANDIDATES)
    d.add_argument("image")
    d.add_argument("-o", "--out", help="write a Rec.709 preview (PNG)")
    d.add_argument("--npy", help="write the scene-linear array (float32, native gamut)")
    d.add_argument("--exposure", type=float, default=0.0, help="exposure change in stops applied to the preview")
    d.add_argument("--ei", type=int, default=None, help="exposure index for EI-dependent curves (ARRI LogC3)")
    d.set_defaults(fn=cmd_decode)
    da = sub.add_parser("decode-all", help="decode the image as every candidate")
    da.add_argument("image")
    da.add_argument("-d", "--outdir", required=True)
    da.set_defaults(fn=cmd_decode_all)
    p = sub.add_parser("patch", help="mean code value of a rectangle and its linear value per candidate")
    p.add_argument("image")
    for n in ("x", "y", "w", "h"):
        p.add_argument(n, type=int)
    p.set_defaults(fn=cmd_patch)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
