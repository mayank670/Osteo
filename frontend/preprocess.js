// Same input the Python code builds (osteo/data.py: letterbox_resize):
// grayscale -> pad with black to the model's aspect ratio (image centred) ->
// PIL-style BILINEAR resize. A port of Pillow's resampling (fixed-point
// coefficients, horizontal pass then vertical pass), so pixels match Python.
(function (root) {
  const PB = 22; // Pillow PRECISION_BITS for 8-bit images
  const ONE = 2 ** PB;
  const HALF = 2 ** (PB - 1);

  // RGBA bytes -> Pillow "L": (R*19595 + G*38470 + B*7471 + 0x8000) >> 16
  function toGray(rgba, n) {
    const g = new Uint8Array(n);
    for (let i = 0, j = 0; i < n; i++, j += 4)
      g[i] = (rgba[j] * 19595 + rgba[j + 1] * 38470 + rgba[j + 2] * 7471 + 0x8000) >>> 16;
    return g;
  }

  // osteo.data.Letterbox: returns padded size and offsets
  function letterboxBox(w, h, aspect) {
    let nw, nh;
    if (w / h > aspect) { nw = w; nh = Math.round(w / aspect); }
    else { nw = Math.round(h * aspect); nh = h; }
    return { nw, nh, left: Math.floor((nw - w) / 2), top: Math.floor((nh - h) / 2) };
  }

  function letterbox(gray, w, h, aspect) {
    const b = letterboxBox(w, h, aspect);
    if (b.nw === w && b.nh === h) return { px: gray, w, h };
    const out = new Uint8Array(b.nw * b.nh);
    for (let y = 0; y < h; y++) out.set(gray.subarray(y * w, (y + 1) * w), (y + b.top) * b.nw + b.left);
    return { px: out, w: b.nw, h: b.nh };
  }

  // Pillow precompute_coeffs + normalize_coeffs_8bpc for the triangle filter
  function coeffs(inSize, outSize) {
    const scale = inSize / outSize;
    const fs = Math.max(scale, 1);
    const support = 1.0 * fs;
    const ksize = Math.ceil(support) * 2 + 1;
    const bounds = new Int32Array(outSize * 2);
    const k = new Float64Array(outSize * ksize);
    for (let xx = 0; xx < outSize; xx++) {
      const center = (xx + 0.5) * scale;
      const ss = 1.0 / fs;
      let xmin = Math.trunc(center - support + 0.5);
      if (xmin < 0) xmin = 0;
      let xmax = Math.trunc(center + support + 0.5);
      if (xmax > inSize) xmax = inSize;
      xmax -= xmin;
      let ww = 0;
      const row = [];
      for (let x = 0; x < xmax; x++) {
        const t = Math.abs((x + xmin - center + 0.5) * ss);
        const w = t < 1 ? 1 - t : 0;
        row.push(w); ww += w;
      }
      for (let x = 0; x < xmax; x++) {
        const v = ww !== 0 ? row[x] / ww : row[x];
        k[xx * ksize + x] = v < 0 ? Math.trunc(-0.5 + v * ONE) : Math.trunc(0.5 + v * ONE);
      }
      bounds[xx * 2] = xmin; bounds[xx * 2 + 1] = xmax;
    }
    return { bounds, k, ksize };
  }

  const clip8 = (ss) => { const v = Math.floor(ss / ONE); return v < 0 ? 0 : v > 255 ? 255 : v; };

  function resize(px, w, h, ow, oh) {
    let cur = px, cw = w;
    if (ow !== w) { // horizontal pass
      const { bounds, k, ksize } = coeffs(w, ow);
      const out = new Uint8Array(ow * h);
      for (let y = 0; y < h; y++) {
        const r = y * w;
        for (let xx = 0; xx < ow; xx++) {
          const xmin = bounds[xx * 2], n = bounds[xx * 2 + 1], o = xx * ksize;
          let ss = HALF;
          for (let x = 0; x < n; x++) ss += cur[r + x + xmin] * k[o + x];
          out[y * ow + xx] = clip8(ss);
        }
      }
      cur = out; cw = ow;
    }
    if (oh !== h) { // vertical pass
      const { bounds, k, ksize } = coeffs(h, oh);
      const out = new Uint8Array(cw * oh);
      for (let yy = 0; yy < oh; yy++) {
        const ymin = bounds[yy * 2], n = bounds[yy * 2 + 1], o = yy * ksize;
        for (let x = 0; x < cw; x++) {
          let ss = HALF;
          for (let y = 0; y < n; y++) ss += cur[(y + ymin) * cw + x] * k[o + y];
          out[yy * cw + x] = clip8(ss);
        }
      }
      cur = out;
    }
    return cur;
  }

  // Grayscale pixels (w x h) -> model input pixels (outW x outH), Uint8Array
  function modelInput(gray, w, h, outW, outH) {
    const lb = letterbox(gray, w, h, outW / outH);
    return resize(lb.px, lb.w, lb.h, outW, outH);
  }

  const api = { toGray, letterboxBox, modelInput };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Preprocess = api;
})(typeof self !== "undefined" ? self : this);
