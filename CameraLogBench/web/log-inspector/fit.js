import { reference } from "./reference.js";

function decode(lut, code) {
  const i = Math.max(0, Math.min(255, code)),
    a = Math.floor(i);
  return lut[a] + (lut[Math.min(255, a + 1)] - lut[a]) * (i - a);
}

function encode(lut, light) {
  let lo = 0,
    hi = 255;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (lut[mid] > light) hi = mid;
    else lo = mid;
  }
  return (
    lo + Math.max(0, Math.min(1, (light - lut[lo]) / (lut[hi] - lut[lo] || 1)))
  );
}

const avg = (a) => a.reduce((s, v) => s + v, 0) / a.length;
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);

function fitVariant(model, variant, neutrals, colors) {
  const { lut, ei } = variant;
  let bestRms = Infinity,
    exposure = 0,
    flare = 0;
  for (let f = 0; f <= 30; f += 2) {
    const veil = f / 1000;
    const centers = neutrals.map((p) =>
      Math.log2(Math.max(1e-9, decode(lut, avg(p.rgb))) / (p.ref[2] + veil)),
    );
    const center = avg(centers);
    for (let offset = -12; offset <= 12; offset++) {
      const ev = center + offset * 0.01,
        gain = 2 ** ev;
      const rms = Math.sqrt(
        avg(
          neutrals.map(
            (p) => (encode(lut, (p.ref[2] + veil) * gain) - avg(p.rgb)) ** 2,
          ),
        ),
      );
      if (rms < bestRms) {
        bestRms = rms;
        exposure = ev;
        flare = veil;
      }
    }
  }
  const veil = flare * 2 ** exposure;
  const mid = neutrals.filter((p) => p.ref[2] > 0.05 && p.ref[2] < 0.7);
  const balance = [0, 1, 2].map((c) =>
    avg(mid.map((p) => decode(lut, p.rgb[c]) - veil)),
  );
  if (balance.some((v) => !(v > 0))) return null;
  const scales = balance.map((v) => balance[1] / v);
  const chroma = avg(
    colors.map((p) => {
      const linear = p.rgb.map((v, c) => (decode(lut, v) - veil) * scales[c]);
      const xyz = model.xyz.map((row) => dot(row, linear)),
        sum = xyz[0] + xyz[1] + xyz[2];
      return sum > 0
        ? Math.min(
            0.2,
            Math.hypot(xyz[0] / sum - p.ref[0], xyz[1] / sum - p.ref[1]),
          )
        : 0.2;
    }),
  );
  const rms10 = (bestRms * 1023) / 255;
  return {
    id: model.id,
    name: model.name,
    gamut: model.gamut,
    ei,
    exposure,
    flare,
    scales,
    chroma,
    rms10,
    score: 0.5 * ((rms10 / 2) ** 2 + (chroma / 0.01) ** 2),
  };
}

// Two common display encodings can also produce a perfectly measurable chart.
const displayModels = ["sRGB", "Rec.709"].map((name) => ({
  id: name,
  name,
  gamut: "Rec.709",
  xyz: [
    [0.412391, 0.357584, 0.180481],
    [0.212639, 0.715169, 0.072192],
    [0.019331, 0.119195, 0.950532],
  ],
  variants: [
    {
      ei: null,
      lut: Array.from({ length: 256 }, (_, i) => {
        const x = i / 255;
        if (name === "sRGB")
          return x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4;
        return x < 0.081 ? x / 4.5 : ((x + 0.099) / 1.099) ** (1 / 0.45);
      }),
    },
  ],
}));

export function fitChart(samples) {
  const usable = samples
    .map((rgb, i) => ({ rgb, ref: reference.patches[i], i }))
    .filter((p) => Math.min(...p.rgb) > 1 && Math.max(...p.rgb) < 254);
  const neutrals = usable.filter((p) => p.i >= 18),
    colors = usable.filter((p) => p.i < 18);
  if (neutrals.length < 4 || colors.length < 10)
    return { status: "insufficient", ranked: [] };
  const ranked = [];
  for (const model of [...reference.models, ...displayModels]) {
    const fits = model.variants
      .map((v) => fitVariant(model, v, neutrals, colors))
      .filter(Boolean);
    fits.sort((a, b) => a.score - b.score);
    if (fits.length) ranked.push(fits[0]);
  }
  ranked.sort((a, b) => a.score - b.score);
  const best = ranked[0],
    next = ranked[1];
  let status = "ambiguous";
  if (
    next &&
    best.rms10 <= 6 &&
    best.chroma <= 0.03 &&
    next.score - best.score >= 0.2
  ) {
    status = displayModels.some((m) => m.id === best.id)
      ? "display"
      : "candidate";
  }
  return { status, ranked: ranked.slice(0, 3) };
}
