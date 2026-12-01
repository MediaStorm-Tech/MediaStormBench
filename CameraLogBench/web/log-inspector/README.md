# Browser Log inspector

A local, Chinese-language tool for footage ingest. Drop an ungraded frame containing a ColorChecker Classic 24 to estimate its Log transfer function and paired native gamut. The app marks the sampled patches and shows the three best fits. When the evidence supports a candidate, you can select another image from the same setup for a calibrated sRGB preview.

From the CameraLogBench directory:

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory web
```

Open <http://127.0.0.1:8000/log-inspector/> in a modern browser. The server only serves static files. Image selection, detection, fitting and preview all run on the device. No installation, model API or network service is required after loading the page.

## Using it on a shoot

1. Choose the original PNG, JPEG or WebP frame. An untagged full-range RGB export with the camera's Log values preserved gives the most comparable measurements. Color-managed screenshots, LUTs, browser conversion and prior grading can change the measured values.
2. Check that the 24 green dots land inside the patches. A tiny, tilted, glared or partial chart can be missed. Try a tighter crop around the complete chart. If the detector finds no usable chart, the app returns an indeterminate result.
3. Read the neutral RMS (10-bit code units) and mean chromaticity error (CIE xy). Smaller residuals indicate a closer fit. Comparable candidates or high residuals are flagged for review. These heuristics have no calibrated probability interpretation. The gamut is the benchmark's pairing for each curve. D-Log M uses the repository's approximate model and has no published native gamut.
4. To preview another frame, verify that the camera encoding, range, lighting, exposure and white balance are shared with the chart take. The preview applies the fitted inverse curve, exposure, flare and neutral balance, converts to sRGB and clips to the display range. The file picker accepts one target at a time. Originals stay on disk.

## Implementation and checks

The detector searches for similarly sized patch regions, checks their geometry, looks for a descending neutral ramp and verifies the colour sequence. A worker fits 15 benchmark Log hypotheses and two common display encodings. The reference tables include X-Rite patch values adapted to D65, paired RGB-to-XYZ matrices, 8-bit inverse curve tables, and the ARRI LogC3 EI variants. Browser canvas processing uses 8-bit samples. The fit follows the photographed-chart method in [the paper, section 3.4](https://arxiv.org/html/2611.32172v1#S3.SS4), with a JavaScript detector, median sampling and an approximate exposure/flare search.

On the 30 published real chart images, the browser located 30 charts. The first-ranked curve/gamut matched 27 official labels. With the review rule enabled, 28 images received a suggested recording encoding and 26 of those suggestions matched. RC002 and RC012 received incorrect suggestions. RC017 and RC021 were flagged for review. All 30 selected non-chart frames containing visually verified false detections from a separate OpenCV scan returned no chart. These are development checks on a known dataset. Transfer to another frame was tested with known synthetic values; real paired-take accuracy remains unmeasured.

Run the dependency-free JavaScript checks with Node 22 or later:

```sh
node --test web/log-inspector/inspector.test.js
```

To refresh the checked-in tables after changing the benchmark formulas, run `PYTHONPATH=. python web/log-inspector/export_reference.py` from CameraLogBench with its Python dependencies installed.
