import { renderPreview } from "./render.js";
const el = (id) => document.getElementById(id);
const stage = el("stage"),
  canvas = el("preview"),
  context = canvas.getContext("2d", { willReadFrequently: true });
let generation = 0,
  targetGeneration = 0,
  worker,
  activeFit;
const messages = {
  busy: ["处理中", "正在测量色块", "正在寻找色卡并比较候选编码。"],
  "no-chart": [
    "证据不足",
    "未检出可用色卡",
    "可尝试原分辨率画面，或裁切到完整的 24 色卡区域。单张无卡画面无法可靠确定原始编码。",
  ],
  insufficient: ["证据不足", "可测色块不足", "色块可能过曝、过暗或被遮挡。"],
  ambiguous: [
    "需要复核",
    "编码未确定",
    "色块拟合误差较大，或多个候选接近。以下为候选排序。",
  ],
  error: [
    "读取失败",
    "无法分析这张图片",
    "请选择可解码的 PNG、JPEG 或 WebP 原图。",
  ],
};
function show(result) {
  const { status, ranked = [] } = result,
    pick = ranked[0];
  activeFit = status === "candidate" && pick.gamut ? pick : null;
  targetGeneration++;
  el("transfer").hidden = !activeFit;
  el("target-preview").hidden = true;
  el("target-status").textContent = "";
  let message = messages[status];
  if (status === "candidate")
    message = [
      "色卡拟合 · 最可能",
      pick.name,
      "候选原生色域：" + (pick.gamut || "未公开（近似模型）"),
    ];
  if (status === "display")
    message = [
      "显示编码候选",
      pick.name,
      "该色卡与常见显示编码更吻合，无法据此追溯录制时的 Log。",
    ];
  [el("state").textContent, el("title").textContent, el("detail").textContent] =
    message;
  el("lamp").classList.toggle(
    "active",
    status === "candidate" || status === "display",
  );
  el("candidates").replaceChildren();
  if (ranked.length) {
    const heading = document.createElement("h4");
    heading.textContent = "候选拟合误差 · 越低越接近";
    el("candidates").append(heading);
    for (const r of ranked) {
      const line = document.createElement("div"),
        name = document.createElement("strong"),
        facts = document.createElement("small");
      line.className = "candidate";
      name.textContent = r.name;
      facts.textContent =
        "灰阶 RMS " +
        r.rms10.toFixed(1) +
        "（10 位） · 色度 Δxy " +
        r.chroma.toFixed(3);
      line.append(name, facts);
      el("candidates").append(line);
    }
  }
  for (const [x, y] of result.points || []) {
    context.beginPath();
    context.arc(x, y, 3, 0, 2 * Math.PI);
    context.strokeStyle = "#121912";
    context.lineWidth = 3;
    context.stroke();
    context.strokeStyle = "#c0ff99";
    context.lineWidth = 1.5;
    context.stroke();
  }
}
async function analyze(file) {
  if (!file) return;
  const current = ++generation;
  worker?.terminate();
  worker = null;
  canvas.hidden = true;
  el("empty").hidden = false;
  el("filename").textContent = file.name;
  el("fileinfo").textContent = "读取中";
  show({ status: "busy" });
  try {
    const bitmap = await createImageBitmap(file, {
      colorSpaceConversion: "none",
    });
    if (current !== generation) {
      bitmap.close();
      return;
    }
    const scale = Math.min(1, 1440 / Math.max(bitmap.width, bitmap.height));
    el("fileinfo").textContent = bitmap.width + " × " + bitmap.height;
    canvas.width = Math.max(1, Math.round(bitmap.width * scale));
    canvas.height = Math.max(1, Math.round(bitmap.height * scale));
    context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    bitmap.close();
    canvas.hidden = false;
    el("empty").hidden = true;
    const pixels = context.getImageData(0, 0, canvas.width, canvas.height);
    worker = new Worker(new URL("./worker.js", import.meta.url), {
      type: "module",
    });
    function finish(result) {
      if (current !== generation) return;
      worker.terminate();
      worker = null;
      show(result);
    }
    worker.onmessage = (e) => finish(e.data);
    worker.onerror = () => finish({ status: "error" });
    worker.postMessage(pixels, [pixels.data.buffer]);
  } catch {
    if (current === generation) {
      el("fileinfo").textContent = "读取失败";
      show({ status: "error" });
    }
  }
}
el("choose").onclick = () => el("file").click();
el("file").onchange = (e) => {
  analyze(e.target.files[0]);
  e.target.value = "";
};
stage.ondragover = (e) => {
  e.preventDefault();
  stage.classList.add("drag");
};
stage.ondragleave = () => stage.classList.remove("drag");
stage.ondrop = (e) => {
  e.preventDefault();
  stage.classList.remove("drag");
  analyze(e.dataTransfer.files[0]);
};
el("choose-target").onclick = () => el("target-file").click();
el("target-file").onchange = async (event) => {
  const file = event.target.files[0],
    fit = activeFit,
    current = ++targetGeneration;
  event.target.value = "";
  if (!file || !fit) return;
  const preview = el("target-preview");
  preview.hidden = true;
  el("target-status").textContent = "转换中…";
  try {
    const bitmap = await createImageBitmap(file, {
      colorSpaceConversion: "none",
    });
    if (current !== targetGeneration) {
      bitmap.close();
      return;
    }
    const scale = Math.min(1, 1200 / Math.max(bitmap.width, bitmap.height));
    preview.width = Math.max(1, Math.round(bitmap.width * scale));
    preview.height = Math.max(1, Math.round(bitmap.height * scale));
    const ctx = preview.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(bitmap, 0, 0, preview.width, preview.height);
    bitmap.close();
    ctx.putImageData(
      renderPreview(ctx.getImageData(0, 0, preview.width, preview.height), fit),
      0,
      0,
    );
    preview.hidden = false;
    el("target-status").textContent = file.name;
  } catch {
    if (current === targetGeneration)
      el("target-status").textContent = "图片读取失败";
  }
};
