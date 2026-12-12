"use strict";
{
const CLASSES = ["Normal", "Osteopenia", "Osteoporosis"];
const COLORS = ["#43c595", "#f0ad3c", "#ff6b6b"];
const H = 448, W = 448;
const SAMPLES = [
  ["normal_0027", "Normal"], ["osteopenia_0072", "Osteopenia"], ["osteoporosis_0012", "Osteoporosis"],
].map(([f, t]) => ({ f: `samples/${f}.jpg`, t }));

const $ = (id) => document.getElementById(id);
const pct = (v) => (100 * v).toFixed(1) + "%";
const argmax = (a) => a.indexOf(Math.max(...a));
let session = null, ready = null, current = null, busy = false;
let mode = "heat", split = 0.5, dragging = false;

$("samples").innerHTML = SAMPLES.map((s, i) =>
  `<button type="button" data-i="${i}" title="Test-set X-ray labelled ${s.t}"><img src="${s.f}" alt="Knee X-ray labelled ${s.t}"><span>${s.t}</span></button>`).join("");

const setStatus = (t) => { $("status").textContent = t; };
const paint = () => new Promise((r) => requestAnimationFrame(() => setTimeout(r, 0)));
function busyMsg(t) { $("busy").hidden = t === null; if (t !== null) $("busyText").textContent = t; }

/* ---------- model: starts loading at once, in the background ---------- */
async function fetchBytes(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`could not download ${url} (HTTP ${res.status})`);
  if (!res.body) { const b = new Uint8Array(await res.arrayBuffer()); onProgress(b.length); return b; }
  const reader = res.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length; onProgress(got);
  }
  const out = new Uint8Array(got); let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

async function loadModel() {
  const TOTAL = 31e6, got = { w: 0, m: 0 };
  const bar = $("loadbar");
  const update = () => { bar.style.width = Math.min(98, (100 * (got.w + got.m)) / TOTAL).toFixed(1) + "%"; };
  const [wasm, model] = await Promise.all([
    fetchBytes("ort/ort-wasm-simd-threaded.wasm", (g) => { got.w = g; update(); }),
    fetchBytes("model.onnx", (g) => { got.m = g; update(); }),
  ]);
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL("ort/", document.baseURI).href;
  ort.env.wasm.wasmBinary = wasm.buffer;
  session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
  bar.style.width = "100%"; bar.classList.add("done");
}

/* ---------- heat-map + drawing ---------- */
function jet(t) {
  const f = (x) => Math.max(0, Math.min(1, 1.5 - Math.abs(4 * t - x)));
  return [f(3) * 255, f(2) * 255, f(1) * 255];
}
function heatCanvas(cam, c) {
  const n = H * W, m = cam.subarray(c * n, (c + 1) * n);
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < n; i++) { if (m[i] < lo) lo = m[i]; if (m[i] > hi) hi = m[i]; }
  const cv = document.createElement("canvas"); cv.width = W; cv.height = H;
  const ctx = cv.getContext("2d"), img = ctx.createImageData(W, H);
  for (let i = 0; i < n; i++) {
    const [r, g, b] = jet((m[i] - lo) / (hi - lo + 1e-8));
    img.data[i * 4] = r; img.data[i * 4 + 1] = g; img.data[i * 4 + 2] = b; img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return cv;
}

function draw() {
  if (!current) return;
  const { bmp, box } = current;
  const cv = $("view"), ctx = cv.getContext("2d");
  const s = Math.min(1, 1400 / Math.max(bmp.width, bmp.height));
  const w = Math.round(bmp.width * s), h = Math.round(bmp.height * s);
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  ctx.globalAlpha = 1;
  ctx.drawImage(bmp, 0, 0, w, h);
  if (mode !== "orig") {
    const k = W / box.nw; // heat-map covers the padded square: cut out the part over the X-ray
    ctx.save();
    if (mode === "compare") { ctx.beginPath(); ctx.rect(0, 0, w * split, h); ctx.clip(); }
    ctx.globalAlpha = $("alpha").value / 100;
    ctx.drawImage(current.heat, box.left * k, box.top * k, bmp.width * k, bmp.height * k, 0, 0, w, h);
    ctx.restore();
    if (mode === "compare") {
      const x = Math.round(w * split), u = w / (cv.clientWidth || w), r = 15 * u;
      ctx.fillStyle = "#fff";
      ctx.fillRect(x - u, 0, 2 * u, h);
      ctx.beginPath(); ctx.arc(x, h / 2, r, 0, 2 * Math.PI); ctx.fill();
      ctx.fillStyle = "#0a0c0f";
      for (const d of [-1, 1]) {
        ctx.beginPath();
        ctx.moveTo(x + d * 0.75 * r, h / 2);
        ctx.lineTo(x + d * 0.25 * r, h / 2 - 0.4 * r);
        ctx.lineTo(x + d * 0.25 * r, h / 2 + 0.4 * r);
        ctx.fill();
      }
    }
  }
  cv.className = mode === "compare" ? "cmp" : "";
}

function setMode(m) {
  mode = m;
  document.querySelectorAll(".seg button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === m)));
  draw();
}

/* ---------- views ---------- */
function showEmpty() {
  current = null;
  $("empty").hidden = false; $("stage").hidden = true; $("tools").hidden = true;
  $("out").hidden = true; $("wait").hidden = false; $("rLabel").textContent = "Result";
  setStatus("");
}

function showResult() {
  const { probs, meta, colour } = current;
  const order = [0, 1, 2].sort((a, b) => probs[b] - probs[a]);
  const top = order[0];
  $("rLabel").textContent = meta.name;
  $("grade").textContent = CLASSES[top];
  $("grade").style.color = COLORS[top];
  let sub = `${pct(probs[top])} probability`;
  if (meta.label) sub += ` · dataset label ${meta.label} ${meta.label === CLASSES[top] ? "✓" : "✗"}`;
  $("sub").textContent = sub;
  const notes = [];
  if (probs[top] < 0.5 || probs[top] - probs[order[1]] < 0.15)
    notes.push(`Uncertain: close between ${CLASSES[top]} and ${CLASSES[order[1]]}.`);
  if (colour > 12) notes.push("This is a colour image. X-rays are grayscale, so the result is probably meaningless.");
  current.notes = notes;
  $("flag").textContent = notes.join(" ");
  $("flag").hidden = notes.length === 0;
  $("marker").style.left = (100 * (probs[1] * 0.5 + probs[2])).toFixed(1) + "%";
  $("probs").innerHTML = CLASSES.map((c, i) =>
    `<div class="prow"><span>${c}</span><div class="track"><span style="background:${COLORS[i]};width:${(100 * probs[i]).toFixed(1)}%"></span></div><em>${pct(probs[i])}</em></div>`).join("");
  $("wait").hidden = true; $("out").hidden = false;
  $("empty").hidden = true; $("stage").hidden = false; $("tools").hidden = false;
  setStatus("");
  draw();
}

/* ---------- analysis ---------- */
function colourfulness(rgba, n) {
  const step = Math.max(1, Math.floor(n / 20000));
  let s = 0, k = 0;
  for (let i = 0; i < n; i += step, k++) {
    const j = i * 4;
    s += Math.abs(rgba[j] - rgba[j + 1]) + Math.abs(rgba[j + 1] - rgba[j + 2]);
  }
  return s / k / 2;
}

async function analyse(blob, meta) {
  if (busy) return;
  busy = true;
  setStatus("");
  try {
    if (!session) {
      busyMsg("Loading the AI model (first time only)…");
      await ready;
    }
    busyMsg("Analysing…");
    let bmp;
    try { bmp = await createImageBitmap(blob, { imageOrientation: "from-image" }); }
    catch { throw new Error("the browser cannot open this file. Use a JPG or PNG image."); }
    const c = document.createElement("canvas"); c.width = bmp.width; c.height = bmp.height;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "#000"; ctx.fillRect(0, 0, c.width, c.height);
    ctx.drawImage(bmp, 0, 0);
    const n = bmp.width * bmp.height;
    const rgba = ctx.getImageData(0, 0, bmp.width, bmp.height).data;
    const colour = colourfulness(rgba, n);
    const gray = Preprocess.toGray(rgba, n);
    await paint();
    const input = Preprocess.modelInput(gray, bmp.width, bmp.height, W, H);
    const out = await session.run({ gray: new ort.Tensor("float32", Float32Array.from(input), [1, 1, H, W]) });
    const probs = Array.from(out.probs.data);
    current = {
      bmp, meta, colour, probs, date: new Date(), notes: [],
      heat: heatCanvas(out.cam.data, argmax(probs)),   // explains the predicted class
      box: Preprocess.letterboxBox(bmp.width, bmp.height, W / H),
    };
    showResult();
  } catch (e) {
    setStatus("Could not analyse this image: " + e.message);
  } finally {
    busy = false;
    busyMsg(null);
  }
}

async function runSample(i) {
  try {
    const res = await fetch(SAMPLES[i].f);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    await analyse(await res.blob(), { name: "Sample X-ray", label: SAMPLES[i].t });
  } catch (e) { setStatus("Could not load the sample: " + e.message); }
}
function analyseFile(f, name) {
  if (!f) return;
  if (f.type && !f.type.startsWith("image/")) { setStatus(`"${f.name}" is not an image.`); return; }
  analyse(f, { name: name || f.name || "Your X-ray" });
}

/* ---------- save ---------- */
$("save").addEventListener("click", () => {
  if (!current) return;
  const v = $("view"), fh = Math.max(64, Math.round(v.width * 0.075));
  const out = document.createElement("canvas"); out.width = v.width; out.height = v.height + fh;
  const ctx = out.getContext("2d");
  ctx.fillStyle = "#0a0c0f"; ctx.fillRect(0, 0, out.width, out.height);
  ctx.drawImage(v, 0, 0);
  const top = argmax(current.probs), fs = Math.round(fh * 0.3);
  ctx.textBaseline = "middle";
  ctx.fillStyle = "#e8ebee"; ctx.font = `600 ${fs}px "IBM Plex Sans", sans-serif`;
  ctx.fillText(`OsteoScan: ${CLASSES[top]} (${pct(current.probs[top])})`, fs * 0.8, v.height + fh * 0.36, out.width - fs * 1.6);
  ctx.fillStyle = "#949daa"; ctx.font = `${Math.round(fs * 0.75)}px "IBM Plex Sans", sans-serif`;
  ctx.fillText("Research prototype, not a medical diagnosis.", fs * 0.8, v.height + fh * 0.72, out.width - fs * 1.6);
  out.toBlob((b) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(b);
    a.download = `osteoscan-${CLASSES[top].toLowerCase()}.png`;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  }, "image/png");
});

/* ---------- PDF report ---------- */
function snapshot(withHeat, maxSide) {
  const { bmp, box } = current;
  const s = Math.min(1, maxSide / Math.max(bmp.width, bmp.height));
  const c = document.createElement("canvas");
  c.width = Math.round(bmp.width * s); c.height = Math.round(bmp.height * s);
  const x = c.getContext("2d");
  x.drawImage(bmp, 0, 0, c.width, c.height);
  if (withHeat) {
    const k = W / box.nw;
    x.globalAlpha = 0.45;
    x.drawImage(current.heat, box.left * k, box.top * k, bmp.width * k, bmp.height * k, 0, 0, c.width, c.height);
  }
  return { url: c.toDataURL("image/jpeg", 0.88), w: c.width, h: c.height };
}
let pdfLib = null;
function loadJsPDF() {
  if (!pdfLib) pdfLib = new Promise((res, rej) => {
    const s = document.createElement("script");
    s.src = "lib/jspdf.umd.min.js";
    s.onload = () => (window.jspdf ? res(window.jspdf.jsPDF) : rej(new Error("PDF library missing")));
    s.onerror = () => { pdfLib = null; rej(new Error("could not load the PDF library")); };
    document.head.appendChild(s);
  });
  return pdfLib;
}
$("report").addEventListener("click", async () => {
  if (!current) return;
  const b = $("report"), html = b.innerHTML;
  b.disabled = true; b.textContent = "Preparing PDF…";
  try {
    const jsPDF = await loadJsPDF();
    const top = argmax(current.probs);
    const doc = OsteoReport.build(jsPDF, {
      name: current.meta.name, width: current.bmp.width, height: current.bmp.height, date: current.date,
      classes: CLASSES, probs: current.probs, top, notes: current.notes, label: current.meta.label || null,
      xray: snapshot(false, 1000), heat: snapshot(true, 1000),
    });
    doc.save(`osteoscan-report-${CLASSES[top].toLowerCase()}.pdf`);
  } catch (e) {
    setStatus("Could not create the report: " + e.message);
  } finally { b.disabled = false; b.innerHTML = html; }
});

/* ---------- events ---------- */
$("samples").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (b) { e.stopPropagation(); runSample(+b.dataset.i); }
});
$("pick").addEventListener("click", (e) => { e.stopPropagation(); $("file").click(); });
$("empty").addEventListener("click", () => $("file").click());
$("empty").addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("file").click(); } });
$("file").addEventListener("change", (e) => { analyseFile(e.target.files[0]); e.target.value = ""; });
$("again").addEventListener("click", showEmpty);
document.querySelectorAll(".seg button").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
$("alpha").addEventListener("input", () => { if (mode === "orig") setMode("heat"); else draw(); });

const cv = $("view");
const setSplit = (e) => { const r = cv.getBoundingClientRect(); split = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)); draw(); };
cv.addEventListener("pointerdown", (e) => { if (mode !== "compare") return; dragging = true; cv.setPointerCapture(e.pointerId); setSplit(e); });
cv.addEventListener("pointermove", (e) => { if (dragging) setSplit(e); });
cv.addEventListener("pointerup", () => { dragging = false; });
cv.addEventListener("pointercancel", () => { dragging = false; });
cv.addEventListener("keydown", (e) => {
  if (mode !== "compare" || !["ArrowLeft", "ArrowRight"].includes(e.key)) return;
  e.preventDefault();
  split = Math.min(1, Math.max(0, split + (e.key === "ArrowRight" ? 0.05 : -0.05)));
  draw();
});
addEventListener("resize", () => { if (mode === "compare") draw(); });

let dragDepth = 0;
addEventListener("dragenter", (e) => { e.preventDefault(); if (++dragDepth === 1) $("viewer").classList.add("drag"); });
addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; $("viewer").classList.remove("drag"); } });
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => {
  e.preventDefault(); dragDepth = 0; $("viewer").classList.remove("drag");
  analyseFile(e.dataTransfer.files[0]);
});
document.addEventListener("paste", (e) => {
  const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith("image/"));
  if (f) analyseFile(f, "Pasted X-ray");
});

/* ---------- start ---------- */
if (location.protocol === "file:") {
  setStatus("This page was opened as a file, so the browser blocks the model. Run run_frontend.bat, or open http://localhost:8000.");
} else if (typeof ort === "undefined" || typeof Preprocess === "undefined") {
  setStatus("A script failed to load. Please reload the page.");
} else {
  ready = loadModel();
  ready.catch((e) => {
    $("loadbar").style.background = "#ff6b6b";
    setStatus("The model could not start in this browser (" + e.message + "). Try an up-to-date Chrome, Edge, Firefox or Safari.");
  });
}
}
