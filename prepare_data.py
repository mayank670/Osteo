"""
Clean the raw dataset and create a leak-free train/val/test split.

Run ONCE on any machine (light CPU work, ~1-2 minutes, no training):
    python prepare_data.py

What it does (the raw dataset has serious problems that would make any
accuracy number meaningless if ignored):
  1. ~52% of the files are duplicates: byte-identical copies, re-encoded
     copies (jpg/png/JPEG), and 128x256 down-scaled copies of the large X-rays.
     Duplicates spread across train/test = data leakage = fake accuracy.
  2. Some identical images are stored under DIFFERENT classes (e.g. the same
     X-ray in both Normal and Osteoporosis). Their true label is unknown, so
     every image of such a group is dropped.
  3. The small 128x256 copies exist only in Normal/Osteoporosis, never in
     Osteopenia, so image size/format would be a "shortcut" the model could
     learn instead of bone texture. We keep the highest-resolution copy of each
     image and re-encode everything identically (grayscale JPEG, max side
     1024 px), which removes that shortcut.

Duplicate rule (calibrated by visual inspection of this dataset):
  same image  <=>  identical file bytes  OR  Pearson correlation of the 32x32
                   grayscale thumbnails >= 0.995
  (Lower thresholds chain different-but-similar-looking knees together.)
  Second tier: kept images with similarity >= 0.98 (same knee, different
  crop/exposure) are forced into the same split; if their labels disagree
  they are dropped as label conflicts.

Outputs:
  data_clean/images/<Class>/<id>.jpg
  data_clean/manifest.csv          filename,label,split,source_file,orig_width,orig_height,n_copies
  data_clean/removed.csv           every dropped raw file and the reason
  data_clean/summary.json          counts + leakage check
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import defaultdict

import numpy as np
from PIL import Image, ImageOps

CLASSES = ["Normal", "Osteopenia", "Osteoporosis"]
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def load_gray(path):
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    return img.convert("L")


def thumb_feature(img):
    a = np.asarray(img.resize((32, 32), Image.BILINEAR), dtype=np.float64).ravel()
    a = a - a.mean()
    n = np.linalg.norm(a)
    return a / n if n > 0 else a


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


def stratified_group_split(labels, groups, fractions, seed):
    """Per class, shuffle whole groups and fill test, then val, then train.
    All members of a group get the same split (each group has a single label)."""
    rng = np.random.default_rng(seed)
    out = [None] * len(labels)
    class_groups = defaultdict(lambda: defaultdict(list))
    for i, (l, g) in enumerate(zip(labels, groups)):
        class_groups[l][g].append(i)
    for l in sorted(class_groups):
        glist = [class_groups[l][g] for g in sorted(class_groups[l])]
        order = rng.permutation(len(glist))
        n = sum(len(m) for m in glist)
        target = {"test": int(round(n * fractions["test"])), "val": int(round(n * fractions["val"]))}
        filled = {"test": 0, "val": 0}
        for gi in order:
            members = glist[gi]
            dest = "train"
            for sp in ("test", "val"):
                if filled[sp] + len(members) <= target[sp]:
                    dest = sp
                    break
            if dest != "train":
                filled[dest] += len(members)
            for i in members:
                out[i] = dest
    assert all(o in fractions for o in out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="OS Collected Data")
    ap.add_argument("--out", default="data_clean")
    ap.add_argument("--dup-thr", type=float, default=0.995)
    ap.add_argument("--group-thr", type=float, default=0.98)
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # ---------- scan ----------
    paths, labels = [], []
    for c in CLASSES:
        d = os.path.join(args.src, c)
        if not os.path.isdir(d):
            raise SystemExit(f"Missing class folder: {d}")
        for f in sorted(os.listdir(d)):
            if os.path.splitext(f)[1].lower() in EXTS:
                paths.append(os.path.join(d, f))
                labels.append(c)
    n = len(paths)
    print(f"Found {n} raw images")

    md5s, feats, sizes, bad = [], [], [], []
    for i, p in enumerate(paths):
        with open(p, "rb") as fh:
            md5s.append(hashlib.md5(fh.read()).hexdigest())
        try:
            img = load_gray(p)
            sizes.append(img.size)
            feats.append(thumb_feature(img))
        except Exception as e:  # corrupt file
            bad.append(i)
            sizes.append((0, 0))
            feats.append(np.zeros(32 * 32))
            print("  unreadable:", p, e)
        if (i + 1) % 250 == 0:
            print(f"  scanned {i + 1}/{n}")

    # ---------- group duplicates ----------
    F = np.stack(feats)
    C = F @ F.T
    np.fill_diagonal(C, -1)
    uf = UnionFind(n)
    by_md5 = defaultdict(list)
    for i, h in enumerate(md5s):
        by_md5[h].append(i)
    for idxs in by_md5.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)
    ii, jj = np.where(np.triu(C >= args.dup_thr, 1))
    for i, j in zip(ii, jj):
        if i not in bad and j not in bad:
            uf.union(int(i), int(j))
    groups = defaultdict(list)
    for i in range(n):
        if i not in bad:
            groups[uf.find(i)].append(i)

    kept, removed = [], []
    for b in bad:
        removed.append((paths[b], labels[b], "unreadable", ""))
    for g in groups.values():
        labs = sorted(set(labels[k] for k in g))
        if len(labs) > 1:
            for k in g:
                removed.append((paths[k], labels[k], "conflicting_labels", "|".join(labs)))
            continue
        best = max(g, key=lambda k: (sizes[k][0] * sizes[k][1], -k))
        kept.append((best, len(g)))
        for k in g:
            if k != best:
                removed.append((paths[k], labels[k], "duplicate_of", paths[best]))
    kept.sort()

    # ---------- tier 2: "probably the same knee" (different crop/exposure) ----------
    # Pairs of kept images with similarity >= --group-thr are kept in the SAME split
    # (never deleted for this alone). If such a pair has different labels it is
    # a labelling conflict -> both dropped.
    kidx = [k for k, _ in kept]
    uf2 = UnionFind(len(kidx))
    Ck = C[np.ix_(kidx, kidx)]
    for a, b in zip(*np.where(np.triu(Ck >= args.group_thr, 1))):
        uf2.union(int(a), int(b))
    g2 = defaultdict(list)
    for a in range(len(kidx)):
        g2[uf2.find(a)].append(a)
    drop = set()
    for members in g2.values():
        labs = sorted(set(labels[kidx[a]] for a in members))
        if len(labs) > 1:
            for a in members:
                drop.add(a)
                removed.append((paths[kidx[a]], labels[kidx[a]], "conflicting_labels_near_dup", "|".join(labs)))
    group_of = {a: uf2.find(a) for a in range(len(kidx))}
    kept = [kv for a, kv in enumerate(kept) if a not in drop]
    kept_group = [group_of[a] for a in range(len(kidx)) if a not in drop]

    kept_idx = [k for k, _ in kept]
    kept_labels = [labels[k] for k in kept_idx]
    splits = stratified_group_split(kept_labels, kept_group,
                                    {"train": 1 - args.val - args.test, "val": args.val, "test": args.test},
                                    args.seed)

    # ---------- leakage check ----------
    split_arr = np.array(splits)
    Ck = C[np.ix_(kept_idx, kept_idx)]
    cross = split_arr[:, None] != split_arr[None, :]
    max_cross = float(Ck[cross].max()) if cross.any() else 0.0
    kept_md5 = [md5s[k] for k in kept_idx]
    assert len(set(kept_md5)) == len(kept_md5), "exact duplicate survived dedup"
    assert max_cross < args.group_thr, "near-duplicate crosses splits"

    # ---------- write ----------
    if os.path.exists(args.out):
        shutil.rmtree(args.out)
    for c in CLASSES:
        os.makedirs(os.path.join(args.out, "images", c), exist_ok=True)
    rows = []
    counters = defaultdict(int)
    for (k, ncopies), sp in zip(kept, splits):
        lab = labels[k]
        counters[lab] += 1
        fname = f"images/{lab}/{lab.lower()}_{counters[lab]:04d}.jpg"
        img = load_gray(paths[k])
        w, h = img.size
        s = args.max_side / max(w, h)
        if s < 1:
            img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
        img.save(os.path.join(args.out, fname), "JPEG", quality=95)
        rows.append({"filename": fname, "label": lab, "split": sp,
                     "source_file": paths[k].replace(os.sep, "/"),
                     "orig_width": w, "orig_height": h, "n_copies": ncopies})

    with open(os.path.join(args.out, "manifest.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    with open(os.path.join(args.out, "removed.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["source_file", "label", "reason", "detail"])
        for r in sorted(removed):
            wr.writerow([r[0].replace(os.sep, "/"), r[1], r[2], r[3].replace(os.sep, "/")])

    table = {sp: {c: sum(1 for r in rows if r["split"] == sp and r["label"] == c) for c in CLASSES}
             for sp in ["train", "val", "test"]}
    reasons = defaultdict(int)
    for r in removed:
        reasons[r[2]] += 1
    summary = {"raw_images": n, "kept_unique_images": len(rows), "removed": dict(reasons),
               "split_counts": table, "dup_threshold": args.dup_thr, "group_threshold": args.group_thr,
               "max_cross_split_similarity": round(max_cross, 4), "seed": args.seed}
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"Done -> {args.out}/")


if __name__ == "__main__":
    main()
