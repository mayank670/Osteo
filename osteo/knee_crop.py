"""Split two-knee (bilateral) X-rays into single knees and crop each knee around its joint.

Why: in this dataset most Osteopenia images show BOTH knees side by side while the
other classes mostly show one knee. Grad-CAM showed the model partly using that
layout (looking at the gap between the legs) instead of bone, and a second model
latched onto edge bars / framing that differ between X-ray sources. So every input is:
one knee -> edge bars trimmed -> window centred on the joint space, sized relative to
the knee width (same anatomy, same scale, little room for source fingerprints).

Pure numpy + PIL (no torch) so it runs anywhere: data preparation, training,
prediction, web demo.
"""
import numpy as np
from PIL import Image

ANALYSIS_W = 256          # analysis is done on a down-scaled copy (fast, robust)
MIN_BILATERAL_ASPECT = 0.6
JOINT_W, JOINT_H = 1.35, 2.7   # joint window size in units of knee width (2:1 = model input shape)


def _smooth(x, k):
    k = max(1, int(k))
    if k == 1:
        return x
    pad = np.pad(x, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def _profiles(a):
    """Column profile from the central rows (ignore top/bottom 10% with labels/rulers)."""
    h = a.shape[0]
    body = a[int(0.1 * h): int(0.9 * h)]
    return body.mean(0)


def find_split(img):
    """Return x-coordinate (in original pixels) separating two knees, or None if one knee."""
    w0, h0 = img.size
    # Two legs side by side are never narrow: in this dataset every two-knee X-ray has
    # width/height >= 0.82, while single-leg images are ~0.2-0.57. Without this guard
    # the tibia-fibula gap of a narrow single leg can look like the gap between knees.
    if w0 / h0 < MIN_BILATERAL_ASPECT:
        return None
    s = ANALYSIS_W / w0
    small = img.resize((ANALYSIS_W, max(8, int(round(h0 * s)))), Image.BILINEAR)
    a = np.asarray(small, dtype=np.float64)
    col = _smooth(_profiles(a), ANALYSIS_W * 0.04)
    bg = np.percentile(col, 5)
    n = len(col)
    lo, hi = int(0.3 * n), int(0.7 * n)
    v = lo + int(np.argmin(col[lo:hi]))
    left_peak = col[:v].max() if v > 0 else bg
    right_peak = col[v:].max()
    weaker = min(left_peak, right_peak)
    contrast = weaker - bg
    if contrast <= 8:                       # nearly empty / very flat image
        return None
    depth = (weaker - col[v]) / contrast    # 0 = no dip, 1 = dip reaches background
    if depth < 0.45:
        return None
    # both sides must contain a leg of reasonable width
    thr = bg + 0.35 * contrast
    lw = int((col[:v] > thr).sum())
    rw = int((col[v:] > thr).sum())
    if min(lw, rw) < 0.12 * n:
        return None
    return int(round(v / s))


def _content_box(a, margin=0.04):
    """Tight bounding box of the leg (bright tissue) in a 2-D uint8 array."""
    h, w = a.shape
    af = a.astype(np.float64)
    col = _smooth(af[int(0.05 * h): int(0.95 * h)].mean(0), max(3, w * 0.02))
    bg = np.percentile(col, 5)
    peak = col.max()
    if peak - bg < 8:
        return 0, 0, w, h
    cols = np.where(col > bg + 0.2 * (peak - bg))[0]
    x0, x1 = cols.min(), cols.max() + 1
    row = _smooth(af[:, x0:x1].mean(1), max(3, h * 0.02))
    rbg = min(np.percentile(row, 5), bg)
    rows = np.where(row > rbg + 0.2 * (row.max() - rbg))[0]
    y0, y1 = (rows.min(), rows.max() + 1) if len(rows) else (0, h)
    mx, my = int(margin * (x1 - x0)), int(margin * (y1 - y0))
    return max(0, x0 - mx), max(0, y0 - my), min(w, x1 + mx), min(h, y1 + my)


def trim_flat_borders(img, std_thr=6.0, max_frac=0.35):
    """Remove uniform bars at the image edges (black padding, white detector-plate strips).
    Such bars differ between X-ray sources and were picked up by Grad-CAM as shortcuts."""
    a = np.asarray(img, dtype=np.float64)
    h, w = a.shape
    if h < 20 or w < 20:
        return img
    rs = a[:, int(0.2 * w): int(0.8 * w) + 1].std(1)
    cs = a[int(0.2 * h): int(0.8 * h) + 1, :].std(0)

    def edge(stds, n):
        k = 0
        while k < int(max_frac * n) and stds[k] < std_thr:
            k += 1
        return k
    top, bottom = edge(rs, h), edge(rs[::-1], h)
    left, right = edge(cs, w), edge(cs[::-1], w)
    return img.crop((left, top, w - right, h - bottom))


def find_joint(img):
    """Locate the knee joint space in a single-leg image.
    The joint space is the deepest narrow dark band between the bright femur (above) and
    tibia (below), measured down the central part of the leg. Returns (cx, cy, knee_width)
    in pixels, or None if no convincing joint is found."""
    W0, H0 = img.size
    s = 128 / W0
    a = np.asarray(img.resize((128, max(16, int(round(H0 * s)))), Image.BILINEAR), dtype=np.float64)
    h, w = a.shape
    if h < 20:
        return None
    colp = _smooth(a.mean(0), 5)
    bgc = np.percentile(a, 2)
    rng = colp.max() - bgc
    if rng < 10:
        return None
    leg = np.flatnonzero(colp > bgc + 0.3 * rng)
    lx0, lx1 = (leg[0], leg[-1]) if leg.size else (0, w - 1)
    c0, c1 = int(lx0 + 0.25 * (lx1 - lx0)), int(lx1 - 0.25 * (lx1 - lx0)) + 1
    r = _smooth(a[:, c0:c1].mean(1), max(1, h * 0.006))
    d = max(2, int(0.05 * h))
    dark = r < bgc + 0.25 * (r.max() - bgc)          # background-level rows (bars, outside the leg)
    score = np.full(h, -np.inf)
    for y in range(int(0.06 * h), int(0.94 * h)):
        if dark[max(0, y - d): y + d + 1].any():
            continue
        up, dn = r[max(0, y - d):y].max(), r[y + 1:y + 1 + d].max()
        score[y] = min(up, dn) - r[y]
    if not np.isfinite(score).any() or score.max() <= 0:
        return None
    cy = int(np.argmax(score))
    bp = _smooth(a[max(0, cy - d):cy + d + 1].mean(0), 5)
    kb = np.flatnonzero(bp > bgc + 0.3 * (bp.max() - bgc))
    if kb.size:
        kw, cx = kb[-1] - kb[0] + 1, (kb[0] + kb[-1]) / 2
    else:
        kw, cx = lx1 - lx0 + 1, (lx0 + lx1) / 2
    return cx / s, cy / s, max(kw, 0.3 * w) / s


def joint_window(img, wf=JOINT_W, hf=JOINT_H):
    """Crop a window centred on the knee joint, sized relative to the knee width
    (same anatomy at the same scale for every X-ray). The window is shifted to stay
    inside the image - never padded. Falls back to the whole image if no joint found."""
    j = find_joint(img)
    if j is None:
        return img
    cx, cy, kw = j
    iw, ih = img.size
    W, H = min(wf * kw, iw), min(hf * kw, ih)
    x0 = min(max(cx - W / 2, 0), iw - W)
    y0 = min(max(cy - H / 2, 0), ih - H)
    return img.crop((int(round(x0)), int(round(y0)), int(round(x0 + W)), int(round(y0 + H))))


def crop_knees(img, focus_joint=True):
    """PIL image (any mode) -> list of (side, PIL 'L' crop), one per knee.
    side is 'single' for one-knee images, otherwise 'left'/'right' (image left/right).
    Each crop: leg cropped -> edge bars trimmed -> window centred on the knee joint."""
    img = img.convert("L")
    split = find_split(img)
    if split is None:
        parts = [("single", img)]
    else:
        w, h = img.size
        parts = [("left", img.crop((0, 0, split, h))), ("right", img.crop((split, 0, w, h)))]
    out = []
    for side, part in parts:
        a = np.asarray(part)
        x0, y0, x1, y1 = _content_box(a)
        if (x1 - x0) < 0.1 * a.shape[1] or (y1 - y0) < 0.1 * a.shape[0]:
            x0, y0, x1, y1 = 0, 0, a.shape[1], a.shape[0]   # safety: never return a sliver
        crop = trim_flat_borders(part.crop((x0, y0, x1, y1)))
        if focus_joint:
            crop = joint_window(crop)
        out.append((side, crop))
    return out
