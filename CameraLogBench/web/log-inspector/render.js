import { reference } from "./reference.js";

// Scene-linear XYZ (D65) to linear sRGB, then the sRGB display transfer function.
const xyzToSrgb = [
  [3.24097, -1.53738, -0.49861],
  [-0.96924, 1.87597, 0.04156],
  [0.05563, -0.20398, 1.05697],
];
const display = (v) =>
  255 *
  (v <= 0.0031308 ? 12.92 * v : 1.055 * Math.max(0, v) ** (1 / 2.4) - 0.055);

export function renderPreview(image, fit) {
  const model = reference.models.find((m) => m.id === fit.id);
  const variant = model.variants.find((v) => v.ei === fit.ei);
  const gain = 2 ** fit.exposure;
  const rgbMatrix = xyzToSrgb.map((row) =>
    [0, 1, 2].map((c) =>
      row.reduce((sum, v, j) => sum + v * model.xyz[j][c], 0),
    ),
  );
  const contributions = rgbMatrix.map((row) =>
    row.map((m, c) =>
      variant.lut.map((v) => m * (v / gain - fit.flare) * fit.scales[c]),
    ),
  );
  const px = image.data;
  for (let i = 0; i < px.length; i += 4) {
    const r = px[i],
      g = px[i + 1],
      b = px[i + 2];
    for (let c = 0; c < 3; c++) {
      const row = contributions[c];
      px[i + c] = display(row[0][r] + row[1][g] + row[2][b]);
    }
  }
  return image;
}
