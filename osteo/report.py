"""Build ONE self-contained HTML report (images embedded) from a training run.
Open it in any browser, offline - good for presenting the results.

    python -m osteo.report --out_dir outputs --data_dir data_clean
"""
import argparse
import base64
import datetime
import html
import io
import json
import os

import pandas as pd
from PIL import Image, ImageOps


CSS = """
body{font-family:Segoe UI,Roboto,Arial,sans-serif;max-width:1050px;margin:32px auto;padding:0 20px;color:#1d2433;line-height:1.5}
h1{margin-bottom:4px} h2{margin-top:36px;border-bottom:2px solid #e3e7ee;padding-bottom:6px}
.sub{color:#5b6475;margin-top:0} .note{background:#fff7e6;border-left:4px solid #f0a500;padding:10px 14px;margin:16px 0}
.cards{display:flex;gap:14px;flex-wrap:wrap;margin:16px 0}
.card{flex:1;min-width:170px;background:#f4f6fa;border-radius:10px;padding:14px 16px}
.card .v{font-size:28px;font-weight:700} .card .l{color:#5b6475;font-size:13px}
table{border-collapse:collapse;margin:10px 0} td,th{border:1px solid #d9dee7;padding:6px 12px;text-align:center}
th{background:#f4f6fa} img.fig{max-width:100%;border:1px solid #e3e7ee;border-radius:8px;margin:8px 0}
pre{background:#f4f6fa;padding:12px;border-radius:8px;overflow-x:auto}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:12px}
.grid figure{margin:0;text-align:center;font-size:12px} .grid img{width:100%;border-radius:6px;background:#000}
.ok{color:#1a7f37;font-weight:600} .bad{color:#c62828;font-weight:600}
"""


def _b64_file(path):
    with open(path, "rb") as fh:
        return "data:image/png;base64," + base64.b64encode(fh.read()).decode()


def _b64_thumb(path, size=220):
    img = ImageOps.exif_transpose(Image.open(path)).convert("L")
    w, h = img.size
    sq = Image.new("L", (max(w, h), max(w, h)), 0)
    sq.paste(img, ((max(w, h) - w) // 2, (max(w, h) - h) // 2))
    img = sq.resize((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _fig(out_dir, name, caption):
    p = os.path.join(out_dir, name)
    if not os.path.isfile(p):
        return f"<p><i>{html.escape(name)} not found - run the earlier notebook cells first.</i></p>"
    return f'<img class="fig" src="{_b64_file(p)}" alt="{html.escape(caption)}"><p class="sub">{html.escape(caption)}</p>'


def _load_json(path):
    if os.path.isfile(path):
        with open(path) as fh:
            return json.load(fh)
    return None


def build_report(out_dir, data_dir, n_examples=12):
    summ = _load_json(os.path.join(data_dir, "summary.json")) or {}
    cfg = _load_json(os.path.join(out_dir, "config.json")) or {}
    met = _load_json(os.path.join(out_dir, "metrics_test.json"))
    if met is None:
        raise FileNotFoundError(f"{out_dir}/metrics_test.json not found - train and evaluate first.")
    classes = cfg.get("classes", ["Normal", "Osteopenia", "Osteoporosis"])
    knee = bool(cfg.get("knee_crop", False))
    unit = "knee crops" if knee else "X-rays"
    parts = []
    add = parts.append

    add(f"<h1>Osteoporosis Detection from Knee X-rays</h1>"
        f"<p class='sub'>Deep learning classifier: {' / '.join(classes)} &middot; report generated "
        f"{datetime.datetime.now():%Y-%m-%d %H:%M}</p>")

    # ---- headline numbers
    ci = met.get("accuracy_95ci") or [None, None]
    auc = met.get("macro_roc_auc_ovr")
    add("<div class='cards'>"
        f"<div class='card'><div class='v'>{met['accuracy']:.1%}</div><div class='l'>Test accuracy"
        + (f"<br>95% CI {ci[0]:.0%} &ndash; {ci[1]:.0%}" if ci[0] is not None else "") + "</div></div>"
        f"<div class='card'><div class='v'>{met['macro_f1']:.3f}</div><div class='l'>Macro F1 (test)</div></div>"
        + (f"<div class='card'><div class='v'>{auc:.3f}</div><div class='l'>Macro ROC-AUC (one-vs-rest)</div></div>" if auc is not None else "")
        + f"<div class='card'><div class='v'>{met['n_images']}</div><div class='l'>Unseen test X-rays</div></div>"
        "</div>")
    pk = met.get("per_knee")
    if pk and met.get("unit") == "x-ray":
        add(f"<p class='sub'>Headline numbers are per X-ray (the predictions for both knees of an X-ray are averaged). "
            f"Per individual knee ({pk['n_images']} knee crops): accuracy {pk['accuracy']:.1%}, macro F1 {pk['macro_f1']:.3f}"
            + (f", ROC-AUC {pk['macro_roc_auc_ovr']:.3f}" if pk.get('macro_roc_auc_ovr') is not None else "") + ".</p>")

    # ---- data
    add("<h2>1. Dataset and cleaning</h2>")
    if summ:
        rem = summ.get("removed", {})
        add(f"<p>The raw collection had <b>{summ.get('raw_images')}</b> image files. Automatic duplicate detection "
            f"(identical files plus pixel-similarity matching) found <b>{rem.get('duplicate_of', 0)}</b> duplicate copies, including re-saved "
            f"and down-scaled versions. It also found <b>{rem.get('conflicting_labels', 0) + rem.get('conflicting_labels_near_dup', 0)}</b> "
            f"files where the same X-ray appeared under different classes; these were removed because their true label is unknown. "
            f"<b>{summ.get('kept_unique_images')}</b> unique X-rays remain.</p>"
            "<p>Without this cleaning, copies of the same X-ray would appear in both training and test data, "
            "and the accuracy would be inflated by memorisation.</p>")
        kc = summ.get("knee_crops")
        if kc:
            add(f"<p><b>One knee per input.</b> Many X-rays show both knees side by side, and this layout was much more common "
                f"in the Osteopenia class than in the others. An early model partly used this layout instead of the bone, which "
                f"Grad-CAM revealed. Two-knee X-rays (<b>{kc.get('bilateral_xrays')}</b>) are therefore split automatically, and "
                f"every knee is cropped to a window centred on the knee joint, sized relative to the knee's own width. Edge bars "
                f"(black padding, plate edges), which differ between X-ray sources and also acted as shortcuts, are trimmed. "
                f"Every input therefore shows the same anatomy at the same scale. This gives <b>{kc.get('total_crops')}</b> single-knee images. Both "
                f"knees of an X-ray always stay in the same train/validation/test split.</p>")
        sc = summ.get("split_counts", {})
        if sc:
            rows = "".join(f"<tr><th>{c}</th>" + "".join(f"<td>{sc[s].get(c, 0)}</td>" for s in ("train", "val", "test"))
                           + f"<td><b>{sum(sc[s].get(c, 0) for s in ('train', 'val', 'test'))}</b></td></tr>" for c in classes)
            add("<table><tr><th>Class</th><th>Train</th><th>Validation</th><th>Test</th><th>Total</th></tr>" + rows + "</table>")
    man = os.path.join(data_dir, "manifest.csv")
    if os.path.isfile(man):
        df = pd.read_csv(man)
        figs = []
        for c in classes:
            for f in df[df.label == c].filename.head(4):
                figs.append(f"<figure><img src='{_b64_thumb(os.path.join(data_dir, f))}'><figcaption>{c}</figcaption></figure>")
        add(f"<p>Example inputs from each class{' (single-knee crops)' if knee else ''}:</p><div class='grid'>" + "".join(figs) + "</div>")

    # ---- method
    add("<h2>2. Method</h2><ul>"
        f"<li><b>Model:</b> {html.escape(str(cfg.get('model_name', '?')))} (convolutional neural network pretrained on ImageNet, fine-tuned on X-rays)</li>"
        f"<li><b>Input:</b> {'one joint-centred knee per image' if knee else 'the whole X-ray'}, {cfg.get('img_h', '?')}&times;{cfg.get('img_w', '?')} px (height &times; width), aspect ratio kept (padding, no stretching)</li>"
        "<li><b>Augmentation:</b> small rotations, shifts, zoom, horizontal flip, brightness/contrast</li>"
        f"<li><b>Training:</b> AdamW, lr {cfg.get('lr', '?')}, warm-up + cosine schedule, label smoothing, class-balanced loss, "
        f"early stopping on validation macro-F1 (best epoch: {met.get('best_epoch', '?')})</li>"
        "<li><b>Evaluation:</b> held-out test set never used for training or model selection; flip test-time augmentation</li>"
        "<li><b>Explainability:</b> Grad-CAM heat-maps showing which image regions drove each prediction</li></ul>")
    add(_fig(out_dir, "training_curves.png", "Training and validation loss/accuracy per epoch."))

    # ---- results
    add("<h2>3. Results on the test set</h2>")
    add(_fig(out_dir, f"eval_{met.get('split', 'test')}.png",
             "Left: confusion matrix (rows = true class, columns = predicted). Right: ROC curves per class."))
    if met.get("report"):
        add("<p>Per-class precision, recall and F1:</p><pre>" + html.escape(met["report"]) + "</pre>")

    # ---- examples
    pred_csv = os.path.join(out_dir, f"predictions_{met.get('split', 'test')}.csv")
    if os.path.isfile(pred_csv):
        pr = pd.read_csv(pred_csv)
        per = max(1, n_examples // len(classes))
        ex = pd.concat([d.head(per) for _, d in pr.groupby("label")])
        figs = []
        for _, r in ex.iterrows():
            ok = r["label"] == r["pred"]
            conf = r.get(f"p_{r['pred']}", float("nan"))
            figs.append(f"<figure><img src='{_b64_thumb(os.path.join(data_dir, r['filename']))}'>"
                        f"<figcaption>True: {r['label']}<br>Predicted: <span class='{'ok' if ok else 'bad'}'>"
                        f"{r['pred']} ({conf:.0%})</span></figcaption></figure>")
        n_ok = int((pr.label == pr.pred).sum())
        add(f"<h2>4. Example predictions</h2><p>{n_ok} of {len(pr)} test {unit} classified correctly. "
            "Examples (green = correct, red = wrong):</p><div class='grid'>" + "".join(figs) + "</div>")

    add("<h2>5. Where the model looks (Grad-CAM)</h2>")
    add(_fig(out_dir, "gradcam_test_samples.png",
             "Top: test image with prediction. Bottom: heat-map, where red marks the regions that most influenced the decision."))

    if not knee:
        add("<h2>6. Explainability finding and bone-only experiment</h2>"
            "<p>Grad-CAM showed that the model mostly focuses on the knee joint, but for some images it also used "
            "<b>clues outside the bone</b>. Most Osteopenia X-rays show both knees side by side (57% versus 14&ndash;20% in "
            "the other classes), and image borders and framing differ between X-ray sources. To measure how much the model "
            "depends on these clues, it was retrained on single knees cropped around the joint, with borders removed. "
            "Accuracy then fell to about 48% across three classes (chance is 33%). So part of the headline score comes from "
            "dataset characteristics rather than bone texture.</p>"
            "<p>This matches a dataset issue found during cleaning: about 20% of the raw files were identical X-rays stored "
            "under <i>different</i> classes. The public labels come from heel ultrasound T-scores assigned per folder, not "
            "from a DXA bone-density scan. <b>Future work:</b> train on X-rays with DXA-confirmed labels from a single "
            "source, and validate on an external hospital dataset.</p>")
    add("<div class='note'><b>Limitations.</b> The data contains about 500 unique images, so test accuracy carries a wide confidence interval. "
        "Osteoporosis is clinically diagnosed by DXA bone-density measurement (T-score); this model is a research prototype, "
        "not a medical device.</div>")

    page = (f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>Osteoporosis Detection - Results</title><style>{CSS}</style></head><body>{''.join(parts)}</body></html>")
    path = os.path.join(out_dir, "report.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(page)
    print(f"Report written -> {path}")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--data_dir", default="data_clean")
    args = ap.parse_args()
    build_report(args.out_dir, args.data_dir)


if __name__ == "__main__":
    main()
