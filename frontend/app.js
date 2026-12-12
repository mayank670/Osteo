"use strict";
{
const CLASSES = ["Normal", "Osteopenia", "Osteoporosis"];
const HERO = ["#43c595", "#f0ad3c", "#ff6b6b"];          // on the dark viewer panel
const THEMED = ["var(--c0)", "var(--c1)", "var(--c2)"];   // lower sections, follow theme
const H = 448, W = 448;
const CM = [[18, 2, 6], [2, 26, 0], [1, 7, 14]];          // test set, results_run/metrics_test.json
const SAMPLES = [
  ["normal_0065", "Normal"], ["normal_0027", "Normal"],
  ["osteopenia_0072", "Osteopenia"], ["osteopenia_0151", "Osteopenia"],
  ["osteoporosis_0010", "Osteoporosis"], ["osteoporosis_0012", "Osteoporosis"],
  ["osteoporosis_0040", "Osteoporosis"],
].map(([f, t]) => ({ f: `samples/${f}.jpg`, t }));

const $ = (id) => document.getElementById(id);
const pct = (v) => (100 * v).toFixed(1) + "%";
const argmax = (a) => a.indexOf(Math.max(...a));
let session = null, current = null, busy = false;
let mode = "heat", split = 0.5, dragging = false;

/* ---------- static parts ---------- */
function probRows(el, vals, colors, fmt) {
  el.innerHTML = CLASSES.map((c, i) =>
    `<div class="prow"><span>${c}</span><div class="track"><span style="background:${colors[i]};width:${(100 * vals[i]).toFixed(1)}%"></span></div><em>${fmt(vals[i])}</em></div>`).join("");
}
probRows($("recall"), CM.map((r, i) => r[i] / r.reduce((a, b) => a + b, 0)), THEMED, (v) => Math.round(100 * v) + "%");
{
  const max = Math.max(...CM.flat());
  let h = `<div class="h"></div>` + CLASSES.map((c) => `<div class="h">${c}</div>`).join("");
  CM.forEach((r, i) => {
    h += `<div class="h rh">${CLASSES[i]}</div>` + r.map((v, j) => {
      const a = (0.1 + 0.9 * v / max).toFixed(2);
      const bg = i === j ? `rgb(10 110 138 / ${a})` : `rgb(194 39 45 / ${a})`;
      return `<div style="background:${bg};color:${v / max > 0.4 ? "#fff" : "inherit"}" title="${v} X-rays: true ${CLASSES[i]}, predicted ${CLASSES[j]}">${v}</div>`;
    }).join("");
  });
  $("cm").innerHTML = h;
}
probRows($("probs"), [0, 0, 0], HERO, () => "–");
$("thumbs").innerHTML = SAMPLES.map((s, i) =>
  `<button type="button" data-i="${i}" aria-pressed="false" title="Test-set X-ray labelled ${s.t}"><img src="${s.f}" alt="Knee X-ray labelled ${s.t}" loading="lazy"><span>${s.t}</span></button>`).join("");

/* ---------- small UI helpers ---------- */
function setStatus(t, err) { $("status").textContent = t; $("status").className = "status" + (err ? " err" : ""); }
function overlay(text, { spin = true, progress = null } = {}) {
  $("overlay").hidden = text === null;
  if (text === null) return;
  $("ovText").textContent = text;
  $("spin").hidden = !spin;
  $("prog").hidden = progress === null;
  if (progress !== null) $("progBar").style.width = (100 * progress).toFixed(1) + "%";
}
const paint = () => new Promise((r) => requestAnimationFrame(() => setTimeout(r, 0)));
function pressSample(i) {
  document.querySelectorAll("#thumbs button").forEach((b) => b.setAttribute("aria-pressed", String(+b.dataset.i === i)));
}

/* ---------- model loading ---------- */
async function fetchBytes(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`could not download ${url} (HTTP ${res.status})`);
  // Content-Length is the compressed size when the host compresses, so it is only a hint
  const len = res.headers.get("Content-Encoding") ? 0 : +res.headers.get("Content-Length") || 0;
  const parts = []; let got = 0;
  if (!res.body) { const b = new Uint8Array(await res.arrayBuffer()); onProgress(b.length, b.length); return b; }
  const reader = res.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    onProgress(got, len);
  }
  const out = new Uint8Array(got); let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

async function loadModel() {
  const EXPECTED = 31e6; // model.onnx + wasm engine, used when the size is unknown
  const prog = { w: [0, 0], m: [0, 0] };
  const update = () => {
    const got = prog.w[0] + prog.m[0];
    const total = prog.w[1] && prog.m[1] ? prog.w[1] + prog.m[1] : EXPECTED;
    overlay(`Loading the AI model: ${(got / 1e6).toFixed(1)} MB`, { progress: Math.min(got / total, 0.99) });
  };
  update();
  const [wasm, model] = await Promise.all([
    fetchBytes("ort/ort-wasm-simd-threaded.wasm", (g, l) => { prog.w = [g, l]; update(); }),
    fetchBytes("model.onnx", (g, l) => { prog.m = [g, l]; update(); }),
  ]);
  overlay("Starting the model…", { progress: 1 });
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL("ort/", document.baseURI).href;
  ort.env.wasm.wasmBinary = wasm.buffer;
  session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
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
const explainClass = () => ($("camClass").value === "pred" ? argmax(current.probs) : +$("camClass").value);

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
    const c = explainClass();
    const hc = current.heat[c] || (current.heat[c] = heatCanvas(current.cam, c));
    const k = W / box.nw; // the heat-map covers the padded square: cut out the part over the X-ray
    ctx.save();
    if (mode === "compare") { ctx.beginPath(); ctx.rect(0, 0, w * split, h); ctx.clip(); }
    ctx.globalAlpha = $("alpha").value / 100;
    ctx.drawImage(hc, box.left * k, box.top * k, bmp.width * k, bmp.height * k, 0, 0, w, h);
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
  cv.hidden = false;
}

function setMode(m) {
  mode = m;
  document.querySelectorAll(".seg button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === m)));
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

function showResult() {
  const { probs, meta, ms, colour, bmp } = current;
  const order = [0, 1, 2].sort((a, b) => probs[b] - probs[a]);
  const top = order[0];
  $("vLabel").textContent = meta.label ? "Model's grade" : "Result";
  $("vClass").textContent = CLASSES[top];
  $("vClass").style.color = HERO[top];
  let sub = `${pct(probs[top])} probability`;
  if (meta.label) sub += ` · dataset label: ${meta.label} ${meta.label === CLASSES[top] ? "✓ correct" : "✗ wrong"}`;
  $("vSub").textContent = sub;
  const notes = [];
  if (probs[top] < 0.5 || probs[top] - probs[order[1]] < 0.15)
    notes.push(`Uncertain: the model is torn between ${CLASSES[top]} and ${CLASSES[order[1]]}.`);
  if (colour > 12) notes.push("This image is in colour. X-rays are grayscale, so this result is probably meaningless.");
  $("flag").textContent = notes.join(" ");
  $("flag").hidden = notes.length === 0;
  $("marker").hidden = false;
  $("marker").style.left = (100 * (probs[1] * 0.5 + probs[2])).toFixed(1) + "%";
  probRows($("probs"), probs, HERO, pct);
  $("info").textContent = `${meta.name} · ${bmp.width}×${bmp.height} px · analysed in ${(ms / 1000).toFixed(1)} s on this device`;
  $("save").disabled = false;
}

async function analyse(blob, meta) {
  if (!session) { setStatus("The model is still loading, try again in a moment."); return; }
  if (busy) return;
  busy = true;
  setStatus("");
  overlay("Analysing the X-ray…");
  try {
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
    const t0 = performance.now();
    const input = Preprocess.modelInput(gray, bmp.width, bmp.height, W, H);
    const out = await session.run({ gray: new ort.Tensor("float32", Float32Array.from(input), [1, 1, H, W]) });
    current = {
      bmp, meta, colour, ms: performance.now() - t0, heat: {},
      cam: out.cam.data, probs: Array.from(out.probs.data),
      box: Preprocess.letterboxBox(bmp.width, bmp.height, W / H),
    };
    showResult();
    draw();
  } catch (e) {
    setStatus("Could not analyse this image: " + e.message, true);
  } finally {
    busy = false;
    overlay(null);
  }
}

async function runSample(i) {
  pressSample(i);
  try {
    const res = await fetch(SAMPLES[i].f);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    await analyse(await res.blob(), { name: `Test X-ray ${SAMPLES[i].f.split("/")[1]}`, label: SAMPLES[i].t });
  } catch (e) { setStatus("Could not load the sample: " + e.message, true); }
}
function analyseFile(f, name) {
  if (!f) return;
  if (f.type && !f.type.startsWith("image/")) { setStatus(`"${f.name}" is not an image.`, true); return; }
  pressSample(-1);
  analyse(f, { name: name || f.name || "Your image" });
}

/* ---------- save result ---------- */
$("save").addEventListener("click", () => {
  if (!current) return;
  const v = $("view"), fh = Math.max(64, Math.round(v.width * 0.075));
  const out = document.createElement("canvas"); out.width = v.width; out.height = v.height + fh;
  const ctx = out.getContext("2d");
  ctx.fillStyle = "#0a0c0f"; ctx.fillRect(0, 0, out.width, out.height);
  ctx.drawImage(v, 0, 0);
  const top = argmax(current.probs), fs = Math.round(fh * 0.3);
  ctx.fillStyle = "#e8ebee"; ctx.font = `600 ${fs}px "IBM Plex Sans", sans-serif`; ctx.textBaseline = "middle";
  const view = mode === "orig" ? "" : ` · heat-map: ${CLASSES[explainClass()]}`;
  ctx.fillText(`OsteoScan: ${CLASSES[top]} (${pct(current.probs[top])})${view}`, fs * 0.8, v.height + fh * 0.36, out.width - fs * 1.6);
  ctx.fillStyle = "#97a0aa"; ctx.font = `${Math.round(fs * 0.75)}px "IBM Plex Sans", sans-serif`;
  ctx.fillText("Research prototype, not a medical diagnosis.", fs * 0.8, v.height + fh * 0.72, out.width - fs * 1.6);
  out.toBlob((b) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(b);
    a.download = `osteoscan-${CLASSES[top].toLowerCase()}.png`;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  }, "image/png");
});

/* ---------- events ---------- */
$("thumbs").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) runSample(+b.dataset.i); });
$("pick").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", (e) => { analyseFile(e.target.files[0]); e.target.value = ""; });
document.querySelectorAll(".seg button").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
$("camClass").addEventListener("input", () => { if (mode === "orig") setMode("heat"); else draw(); });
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
addEventListener("dragenter", (e) => { e.preventDefault(); if (++dragDepth === 1) $("stage").classList.add("dropzone"); });
addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; $("stage").classList.remove("dropzone"); } });
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => {
  e.preventDefault(); dragDepth = 0; $("stage").classList.remove("dropzone");
  analyseFile(e.dataTransfer.files[0]);
});
document.addEventListener("paste", (e) => {
  const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith("image/"));
  if (f) analyseFile(f, "Pasted image");
});

/* ---------- start ---------- */
if (location.protocol === "file:") {
  overlay("This page was opened as a file, so the browser blocks the model. Run run_frontend.bat, or open http://localhost:8000 while the local server runs.", { spin: false });
} else if (typeof ort === "undefined" || typeof Preprocess === "undefined") {
  overlay("A script file failed to load. Reload the page.", { spin: false });
} else {
  loadModel().then(() => runSample(0)).catch((e) => {
    overlay("The model could not start in this browser. Try an up-to-date Chrome, Edge, Firefox or Safari.", { spin: false });
    setStatus(e.message, true);
  });
}
}
