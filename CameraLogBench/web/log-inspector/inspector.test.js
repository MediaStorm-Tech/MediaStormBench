import test from "node:test";
import assert from "node:assert/strict";
import { reference } from "./reference.js";
import { detectChart } from "./detect.js";
import { fitChart } from "./fit.js";
import { renderPreview } from "./render.js";

function nearest(lut, value) {
  return lut.reduce(
    (best, n, i) =>
      Math.abs(n - value) < Math.abs(lut[best] - value) ? i : best,
    0,
  );
}
function solve(matrix, b) {
  const a = matrix.map((row, i) => [...row, b[i]]);
  for (let i = 0; i < 3; i++) {
    const divisor = a[i][i];
    a[i] = a[i].map((v) => v / divisor);
    for (let j = 0; j < 3; j++)
      if (j !== i) {
        const factor = a[j][i];
        a[j] = a[j].map((v, k) => v - factor * a[i][k]);
      }
  }
  return a.map((row) => row[3]);
}
function syntheticChart(id) {
  const model = reference.models.find((m) => m.id === id),
    lut = model.variants[0].lut;
  return reference.patches.map(([x, y, Y]) => {
    const rgb = solve(model.xyz, [(x * Y) / y, Y, ((1 - x - y) * Y) / y]);
    return rgb.map((v) => nearest(lut, v));
  });
}
function grid(samples) {
  const width = 300,
    height = 180,
    data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < 24; i++)
    for (let y = 0; y < 19; y++)
      for (let x = 0; x < 19; x++) {
        const at =
          ((25 + Math.floor(i / 6) * 24 + y) * width + 45 + (i % 6) * 24 + x) *
          4;
        data.set([...samples[i], 255], at);
      }
  return { width, height, data };
}
test("locate a physical-layout chart and recover a known curve/gamut pair", () => {
  const chart = detectChart(grid(syntheticChart("canon_clog2")));
  assert.equal(chart?.points.length, 24);
  const fit = fitChart(chart.samples);
  assert.equal(fit.status, "candidate");
  assert.equal(fit.ranked[0].id, "canon_clog2");
});
test("monochrome grid and clipped patches do not identify a camera", () => {
  assert.equal(
    detectChart(
      grid(Array.from({ length: 24 }, (_, i) => Array(3).fill(220 - 6 * i))),
    ),
    null,
  );
  assert.equal(
    fitChart(Array(24).fill([255, 255, 255])).status,
    "insufficient",
  );
});
test("same-encoding neutral on a different frame produces a mid-gray sRGB preview", () => {
  const fit = fitChart(syntheticChart("sony_slog3")).ranked[0];
  const model = reference.models.find((m) => m.id === fit.id);
  const code = nearest(model.variants[0].lut, 0.18);
  const image = { data: new Uint8ClampedArray([code, code, code, 255]) };
  const pixel = renderPreview(image, fit).data;
  for (const v of pixel.slice(0, 3)) assert.ok(Math.abs(v - 118) < 5);
  assert.equal(pixel[3], 255);
});

test("small score gaps preserve the top hypothesis for review", () => {
  const fit = fitChart(syntheticChart("sony_slog3"));
  assert.equal(fit.status, "ambiguous");
  assert.equal(fit.ranked[0].id, "sony_slog3");
});
