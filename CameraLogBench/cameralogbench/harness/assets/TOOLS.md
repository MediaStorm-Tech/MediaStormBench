# Tools in this environment

- Python 3 with NumPy, SciPy, Pillow, OpenCV, scikit-image, Matplotlib, colour-science (`import colour`) and
  OpenColorIO (`import PyOpenColorIO`; its built-in ACES configs are available as `ocio://default` and
  `ocio://studio-config-latest`).
- `/app/reference/camera_log_digest.md`: a digest of the camera manufacturers' white papers, with the encoding
  formulas, the native gamut primaries and the key code values of every candidate encoding.
- `logtool`: decodes a frame with a candidate encoding, using the manufacturers' published formulas.

```
logtool list                                   # candidates and their key 10-bit code values
logtool decode <encoding> <image> -o out.png   # treat the image as <encoding>, write a Rec.709 preview
logtool decode-all <image> -d previews/        # one preview per candidate + statistics of the decoded image
logtool patch <image> X Y W H                  # mean code value of a rectangle + its linear value per candidate
```

The Python module behind `logtool` is `/opt/logtool/logcurves/curves.py` (`curves.decode(id, code)`,
`curves.encode(id, linear)`, `curves.gamut_to_xyz(gamut_id)`).

There is no network access and no package can be installed.
