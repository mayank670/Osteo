"""Step 2 of data preparation: one knee per image.

    python prepare_data.py     # step 1: dedup + leak-free split  -> data_clean/
    python prepare_knees.py    # step 2: split two-knee X-rays, crop every knee -> data_knees/

Each two-knee X-ray becomes two images ('left'/'right'); single-knee X-rays stay one.
Every crop inherits the split of its X-ray (image_id), so both knees of one X-ray are
always in the same split - no leakage. Light CPU work (~1 min), no training.
"""
import csv
import json
import os
import shutil
import sys
from collections import Counter

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from osteo.knee_crop import crop_knees, find_split  # noqa: E402

SRC, OUT = "data_clean", "data_knees"


def main():
    with open(os.path.join(SRC, "manifest.csv"), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if os.path.exists(OUT):
        shutil.rmtree(OUT)

    out_rows, n_bilateral, resplit = [], 0, 0
    for r in rows:
        img = Image.open(os.path.join(SRC, r["filename"])).convert("L")
        knees = crop_knees(img)
        n_bilateral += len(knees) == 2
        stem = os.path.splitext(os.path.basename(r["filename"]))[0]
        for side, crop in knees:
            if find_split(crop) is not None:      # sanity: a crop must never look like two knees
                resplit += 1
            fname = f"images/{r['label']}/{stem}_{side}.jpg"
            os.makedirs(os.path.dirname(os.path.join(OUT, fname)), exist_ok=True)
            crop.save(os.path.join(OUT, fname), "JPEG", quality=95)
            out_rows.append({"filename": fname, "label": r["label"], "split": r["split"],
                             "image_id": r["filename"], "side": side,
                             "crop_width": crop.size[0], "crop_height": crop.size[1],
                             "source_file": r["source_file"]})

    # leakage guard: every X-ray's crops in exactly one split
    splits_per_image = {}
    for o in out_rows:
        splits_per_image.setdefault(o["image_id"], set()).add(o["split"])
    assert all(len(s) == 1 for s in splits_per_image.values()), "knees of one X-ray ended up in different splits"
    assert len(splits_per_image) == len(rows)

    with open(os.path.join(OUT, "manifest.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    with open(os.path.join(SRC, "summary.json")) as fh:
        summary = json.load(fh)
    c = Counter((o["split"], o["label"]) for o in out_rows)
    bil = Counter(rr["label"] for rr in rows if sum(o["image_id"] == rr["filename"] for o in out_rows) == 2)
    summary["knee_crops"] = {
        "bilateral_xrays": n_bilateral,
        "bilateral_xrays_per_class": dict(bil),
        "total_crops": len(out_rows),
        "crop_split_counts": {s: {l: c[(s, l)] for l in sorted({o["label"] for o in out_rows})}
                              for s in ("train", "val", "test")},
        "crops_that_still_look_bilateral": resplit,
    }
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary["knee_crops"], indent=2))
    print(f"Done -> {OUT}/")


if __name__ == "__main__":
    main()
