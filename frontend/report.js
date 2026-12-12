// Builds the downloadable A4 PDF report with jsPDF.
// build(jsPDF, d) -> jsPDF document. d = {
//   name, width, height, date (Date), classes, probs, top, notes: [str],
//   label (dataset label or null), xray: {url, w, h}, heat: {url, w, h} }
(function (root) {
  const COLORS = { Normal: [29, 140, 100], Osteopenia: [196, 128, 20], Osteoporosis: [204, 50, 56] };
  const INK = [21, 24, 28], MUTE = [100, 108, 118], RULE = [222, 226, 231];
  const pct = (v) => (100 * v).toFixed(1) + "%";
  const pad = (n) => String(n).padStart(2, "0");
  const stamp = (t) => `${t.getFullYear()}-${pad(t.getMonth() + 1)}-${pad(t.getDate())} ${pad(t.getHours())}:${pad(t.getMinutes())}`;
  // jsPDF's built-in fonts only cover Latin-1: keep text plain
  const plain = (s) => String(s).replace(/[–—]/g, "-").replace(/[‘’]/g, "'").replace(/[“”]/g, '"').replace(/[^\x20-\x7e\xa0-\xff]/g, "?");

  function build(jsPDF, d) {
    const doc = new jsPDF({ unit: "mm", format: "a4" });
    const PW = 210, M = 18, CW = PW - 2 * M;
    const text = (s, x, y, o) => doc.text(plain(s), x, y, o);
    const color = (c) => doc.setTextColor(c[0], c[1], c[2]);

    // header band
    doc.setFillColor(10, 12, 15); doc.rect(0, 0, PW, 26, "F");
    doc.setFillColor(76, 195, 224); doc.rect(0, 26, PW, 1.2, "F");
    doc.setFont("helvetica", "bold"); doc.setFontSize(19); doc.setTextColor(255, 255, 255);
    text("OsteoScan", M, 16.5);
    doc.setFont("helvetica", "normal"); doc.setFontSize(10); doc.setTextColor(200, 206, 213);
    text("Knee X-ray bone health report", PW - M, 16.5, { align: "right" });

    // details
    let y = 37;
    doc.setFontSize(9.5); color(MUTE);
    const details = [["Image", d.name], ["Size", `${d.width} x ${d.height} px`], ["Analysed", stamp(d.date)]];
    if (d.label) details.push(["Dataset label", d.label]);
    details.forEach(([k, v], i) => {
      const x = M + (i % 2) * (CW / 2), yy = y + Math.floor(i / 2) * 5.5;
      doc.setFont("helvetica", "bold"); text(k + ":", x, yy);
      doc.setFont("helvetica", "normal");
      const lines = doc.splitTextToSize(plain(v), CW / 2 - 30);
      text(lines.length > 1 ? lines[0].replace(/\s*\S{0,3}$/, "") + "..." : lines[0], x + 26, yy);
    });
    y += Math.ceil(details.length / 2) * 5.5 + 4;

    // result box
    const top = d.classes[d.top], tc = COLORS[top] || INK;
    const noteLines = d.notes.length ? doc.splitTextToSize(plain(d.notes.join(" ")), CW - 12) : [];
    const boxH = 50 + noteLines.length * 4.6;
    doc.setFillColor(246, 247, 249); doc.setDrawColor(RULE[0], RULE[1], RULE[2]);
    doc.roundedRect(M, y, CW, boxH, 2.5, 2.5, "FD");
    doc.setFontSize(9.5); color(MUTE); text("Predicted grade", M + 6, y + 8);
    doc.setFont("helvetica", "bold"); doc.setFontSize(24); color(tc); text(top, M + 6, y + 18.5);
    doc.setFont("helvetica", "normal"); doc.setFontSize(10.5); color(INK);
    text(`${pct(d.probs[d.top])} probability`, M + 6, y + 25);
    // probability bars on the right
    const bx = M + CW * 0.48, bw = CW * 0.52 - 26;
    d.classes.forEach((c, i) => {
      const yy = y + 9 + i * 7.5, col = COLORS[c] || INK;
      doc.setFontSize(9.5); color(INK); text(c, bx, yy + 2.6);
      doc.setFillColor(RULE[0], RULE[1], RULE[2]); doc.rect(bx + 26, yy, bw - 20, 3.2, "F");
      doc.setFillColor(col[0], col[1], col[2]); doc.rect(bx + 26, yy, Math.max(0.3, (bw - 20) * d.probs[i]), 3.2, "F");
      text(pct(d.probs[i]), M + CW - 6, yy + 2.6, { align: "right" });
    });
    // severity scale
    const sy = y + 36, sx = M + 6, sw = CW - 12, segs = 60;
    for (let k = 0; k < segs; k++) {
      const t = k / (segs - 1), a = t < 0.5 ? COLORS.Normal : COLORS.Osteopenia, b = t < 0.5 ? COLORS.Osteopenia : COLORS.Osteoporosis;
      const u = t < 0.5 ? t * 2 : (t - 0.5) * 2;
      doc.setFillColor(...a.map((v, j) => Math.round(v + (b[j] - v) * u)));
      doc.rect(sx + (sw * k) / segs, sy, sw / segs + 0.2, 2.6, "F");
    }
    const pos = d.probs[1] * 0.5 + d.probs[2];
    doc.setFillColor(21, 24, 28); doc.rect(sx + sw * pos - 0.6, sy - 1.6, 1.2, 5.8, "F");
    doc.setFontSize(8); color(MUTE);
    text("Normal", sx, sy + 7.5); text("Osteopenia", sx + sw / 2, sy + 7.5, { align: "center" }); text("Osteoporosis", sx + sw, sy + 7.5, { align: "right" });
    if (noteLines.length) {
      doc.setFontSize(9.5); doc.setTextColor(150, 95, 0);
      doc.text(noteLines, M + 6, y + 50);
    }
    y += boxH + 8;

    // images side by side
    const gap = 8, iw = (CW - gap) / 2, maxH = 297 - y - 62;
    const fit = (im) => { let w = iw, h = (iw * im.h) / im.w; if (h > maxH) { h = maxH; w = (maxH * im.w) / im.h; } return { w, h }; };
    const a = fit(d.xray), b = fit(d.heat);
    doc.addImage(d.xray.url, "JPEG", M + (iw - a.w) / 2, y, a.w, a.h);
    doc.addImage(d.heat.url, "JPEG", M + iw + gap + (iw - b.w) / 2, y, b.w, b.h);
    const ih = Math.max(a.h, b.h);
    doc.setFontSize(9); color(MUTE);
    text("X-ray", M + iw / 2, y + ih + 5, { align: "center" });
    text(`Grad-CAM heat-map: regions that drove "${top}"`, M + iw + gap + iw / 2, y + ih + 5, { align: "center" });
    // heat legend
    const ly = y + ih + 9, lx = M + iw + gap + iw / 2 - 20;
    const jet = [[0, 0, 143], [0, 0, 255], [0, 255, 255], [255, 255, 0], [255, 0, 0], [128, 0, 0]];
    jet.forEach((c, k) => { doc.setFillColor(c[0], c[1], c[2]); doc.rect(lx + k * (40 / 6), ly, 40 / 6 + 0.1, 2.2, "F"); });
    doc.setFontSize(7.5); text("less", lx - 2, ly + 1.9, { align: "right" }); text("more influence", lx + 42, ly + 1.9);
    y = ly + 10;

    // model + disclaimer
    doc.setDrawColor(RULE[0], RULE[1], RULE[2]); doc.line(M, y, M + CW, y);
    y += 6;
    doc.setFont("helvetica", "bold"); doc.setFontSize(10); color(INK); text("About the model", M, y);
    doc.setFont("helvetica", "normal"); doc.setFontSize(9); color(MUTE);
    const about = doc.splitTextToSize(plain(
      "EfficientNet-B0 (ImageNet-pretrained) fine-tuned on 361 cleaned knee X-rays. On 76 held-out test X-rays: " +
      "accuracy 76.3% (95% CI 66-86%), macro ROC-AUC 0.855, macro F1 0.753. The image is padded to a square, resized to " +
      "448 x 448 and also scored mirrored; the two results are averaged."), CW);
    doc.text(about, M, y + 5);
    y += 5 + about.length * 4 + 4;
    doc.setFont("helvetica", "bold"); doc.setFontSize(9); doc.setTextColor(170, 40, 45);
    const disc = doc.splitTextToSize(plain(
      "Not a medical diagnosis. This is a research prototype. Osteoporosis is diagnosed with a DXA bone-density scan; " +
      "discuss any concern with a doctor."), CW);
    doc.text(disc, M, y);
    doc.setFont("helvetica", "normal"); doc.setFontSize(8); color(MUTE);
    text("Generated by OsteoScan in the browser. The image was not uploaded anywhere.", M, 289);
    return doc;
  }

  const api = { build };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.OsteoReport = api;
})(typeof self !== "undefined" ? self : this);
