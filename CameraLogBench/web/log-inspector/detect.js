// Locate the descending neutral row, then verify the geometry and colour sequence above it.
function components(pixels, width, height, tolerance) {
  const visited = new Uint8Array(width * height);
  const queue = new Int32Array(visited.length);
  const patches = [];
  for (let seed = 0; seed < visited.length; seed++) {
    if (visited[seed]) continue;
    let head = 0,
      tail = 1,
      sx = 0,
      sy = 0;
    let left = width,
      right = 0,
      top = height,
      bottom = 0;
    const base = seed * 3;
    queue[0] = seed;
    visited[seed] = 1;
    while (head < tail) {
      const at = queue[head++],
        x = at % width,
        y = Math.floor(at / width);
      sx += x;
      sy += y;
      left = Math.min(x, left);
      right = Math.max(x, right);
      top = Math.min(y, top);
      bottom = Math.max(y, bottom);
      for (const next of [
        x > 0 ? at - 1 : -1,
        x + 1 < width ? at + 1 : -1,
        y > 0 ? at - width : -1,
        y + 1 < height ? at + width : -1,
      ]) {
        if (next < 0 || visited[next]) continue;
        const k = next * 3;
        if (
          [0, 1, 2].some(
            (c) => Math.abs(pixels[k + c] - pixels[base + c]) > tolerance,
          )
        )
          continue;
        visited[next] = 1;
        queue[tail++] = next;
      }
    }
    const w = right - left + 1,
      h = bottom - top + 1,
      size = Math.sqrt(tail);
    if (size < 4 || w / h < 0.55 || w / h > 1.8 || tail < 0.48 * w * h)
      continue;
    const x = sx / tail,
      y = sy / tail;
    const i = (Math.round(y) * width + Math.round(x)) * 3;
    patches.push({ x, y, size, rgb: Array.from(pixels.subarray(i, i + 3)) });
  }
  return patches;
}

const mean = (a) => (a[0] + a[1] + a[2]) / 3;
function readGrid(origin, dx, dy, ux, uy, read) {
  const points = [],
    samples = [];
  for (let row = 0; row < 4; row++) {
    for (let col = 0; col < 6; col++) {
      const x = origin.x + col * dx + (3 - row) * ux,
        y = origin.y + col * dy + (3 - row) * uy;
      const rgb = read(x, y);
      if (!rgb) return null;
      points.push([x, y]);
      samples.push(rgb);
    }
  }
  const gray = samples.slice(18).map(mean);
  if (gray[0] - gray[5] < 22 || gray.slice(1).some((v, i) => gray[i] - v < 1))
    return null;
  // Subtract the neutral cast before checking the opponent colours of row three.
  const cast = samples[21],
    offsets = cast.map((v) => v - mean(cast));
  let strength = 0;
  for (const [i, high, low] of [
    [12, 2, 0],
    [13, 1, 0],
    [14, 0, 1],
    [15, 1, 2],
    [16, 0, 1],
    [17, 2, 0],
  ]) {
    const diff =
      samples[i][high] - offsets[high] - samples[i][low] + offsets[low];
    if (diff < 1) return null;
    strength += Math.min(30, diff);
  }
  return {
    points,
    strength,
    pitch: Math.min(Math.hypot(dx, dy), Math.hypot(ux, uy)),
  };
}

export function detectChart(image) {
  const { width: iw, height: ih, data } = image;
  const step = Math.max(1, Math.ceil(Math.max(iw, ih) / 560));
  const w = Math.floor(iw / step),
    h = Math.floor(ih / step),
    small = new Uint8Array(w * h * 3);
  function read(x, y) {
    const px = Math.round(x * step),
      py = Math.round(y * step);
    if (px < 1 || py < 1 || px >= iw - 1 || py >= ih - 1) return null;
    const rgb = [0, 0, 0];
    for (let j = -1; j <= 1; j++)
      for (let i = -1; i <= 1; i++) {
        const k = ((py + j) * iw + px + i) * 4;
        for (let c = 0; c < 3; c++) rgb[c] += data[k + c] / 9;
      }
    return rgb;
  }
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const k = (y * w + x) * 3,
        src = (y * step * iw + x * step) * 4;
      for (let c = 0; c < 3; c++) small[k + c] = data[src + c];
    }
  for (const tolerance of [4, 8, 13]) {
    const patches = components(small, w, h, tolerance);
    const cells = new Map(),
      key = (x, y) => Math.floor(x / 16) + "," + Math.floor(y / 16);
    for (const patch of patches) {
      const k = key(patch.x, patch.y);
      if (!cells.has(k)) cells.set(k, []);
      cells.get(k).push(patch);
    }
    let best = null;
    for (const origin of patches) {
      const { x, y, size, rgb } = origin;
      if (Math.max(...rgb) - Math.min(...rgb) > 40) continue;
      const range = size * 1.95,
        neighbors = [];
      for (
        let cy = Math.floor((y - range) / 16);
        cy <= Math.floor((y + range) / 16);
        cy++
      ) {
        for (
          let cx = Math.floor((x - range) / 16);
          cx <= Math.floor((x + range) / 16);
          cx++
        ) {
          for (const p of cells.get(cx + "," + cy) || []) {
            const dist = Math.hypot(p.x - x, p.y - y);
            if (
              p.size > 0.57 * size &&
              p.size < 1.65 * size &&
              dist > 0.82 * size &&
              dist < range
            )
              neighbors.push(p);
          }
        }
      }
      for (const second of neighbors) {
        if (
          mean(rgb) - mean(second.rgb) < 2 ||
          Math.max(...second.rgb) - Math.min(...second.rgb) > 40
        )
          continue;
        const dx = second.x - x,
          dy = second.y - y;
        for (const blue of neighbors) {
          const ux = blue.x - x,
            uy = blue.y - y;
          if (
            Math.abs(dx * ux + dy * uy) >
            0.45 * Math.hypot(dx, dy) * Math.hypot(ux, uy)
          )
            continue;
          const grid = readGrid(origin, dx, dy, ux, uy, read);
          if (grid && (!best || grid.strength > best.strength)) best = grid;
        }
      }
    }
    if (best) {
      // Recenter on segmented squares before sampling. Median windows suppress
      // sensor noise and keep small perspective errors away from the borders.
      best.points = best.points.map(([x, y]) => {
        let nearest = null,
          distance = 0.36 * best.pitch;
        for (const patch of patches) {
          const delta = Math.hypot(patch.x - x, patch.y - y);
          if (
            delta < distance &&
            patch.size > best.pitch * 0.5 &&
            patch.size < best.pitch * 1.2
          ) {
            nearest = patch;
            distance = delta;
          }
        }
        return nearest ? [nearest.x, nearest.y] : [x, y];
      });
      best.samples = best.points.map(([x, y]) => {
        const channels = [[], [], []];
        for (let j = -3; j <= 3; j++)
          for (let i = -3; i <= 3; i++) {
            const value = read(
              x + i * 0.05 * best.pitch,
              y + j * 0.05 * best.pitch,
            );
            if (value) value.forEach((v, c) => channels[c].push(v));
          }
        return channels.map(
          (values) =>
            values.sort((a, b) => a - b)[Math.floor(values.length / 2)],
        );
      });
      best.points = best.points.map(([x, y]) => [x * step, y * step]);
      return best;
    }
  }
  return null;
}
