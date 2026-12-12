"""Load a trained checkpoint and classify X-ray images.

Any X-ray (one knee or two knees side by side) is first split/cropped into single
knees exactly like the training data (knee_crop.py); each knee is classified and
the X-ray-level answer is the average over its knees.

    python -m osteo.predict --ckpt outputs/best_model.pt path/to/xray1.jpg path/to/xray2.png
"""
import argparse

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from .data import build_transforms
from .knee_crop import crop_knees
from .model import build_model


def load_checkpoint(ckpt_path, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg["model_name"], len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, ckpt, device


def to_gray(img_or_path):
    img = Image.open(img_or_path) if isinstance(img_or_path, str) else img_or_path
    img = ImageOps.exif_transpose(img)
    return img.convert("L")


@torch.no_grad()
def predict_crop(model, ckpt, crop, device, tta=True):
    """One single-knee crop (PIL) -> {class: prob}."""
    cfg = ckpt["config"]
    x = build_transforms(cfg["img_h"], cfg["img_w"], train=False)(crop.convert("L")).unsqueeze(0).to(device)
    p = F.softmax(model(x).float(), dim=1)
    if tta:
        p = (p + F.softmax(model(torch.flip(x, dims=[3])).float(), dim=1)) / 2
    return {c: float(v) for c, v in zip(ckpt["classes"], p[0].cpu().tolist())}


def model_inputs(ckpt, img):
    """What the model is fed for one X-ray: the whole image, or one crop per knee
    (must match how the model was trained - stored in the checkpoint config)."""
    img = img.convert("L")
    if ckpt["config"].get("knee_crop", False):
        return crop_knees(img)
    return [("whole", img)]


def predict_knees(model, ckpt, img_or_path, device, tta=True):
    """Full X-ray -> list of (side, input PIL, {class: prob}).
    One entry per knee for knee-crop models, one 'whole' entry otherwise."""
    return [(side, crop, predict_crop(model, ckpt, crop, device, tta))
            for side, crop in model_inputs(ckpt, to_gray(img_or_path))]


def average_probs(prob_dicts):
    keys = prob_dicts[0].keys()
    return {k: sum(d[k] for d in prob_dicts) / len(prob_dicts) for k in keys}


def predict_image(model, ckpt, img_or_path, device, tta=True):
    """Full X-ray -> {class: prob}, averaged over the knees in the image."""
    return average_probs([p for _, _, p in predict_knees(model, ckpt, img_or_path, device, tta)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="outputs/best_model.pt")
    ap.add_argument("images", nargs="+")
    args = ap.parse_args()
    model, ckpt, device = load_checkpoint(args.ckpt)
    for path in args.images:
        knees = predict_knees(model, ckpt, path, device)
        overall = average_probs([p for _, _, p in knees])
        top = max(overall, key=overall.get)
        print(f"{path}: {top}  (" + ", ".join(f"{k}: {v:.1%}" for k, v in overall.items()) + ")")
        if len(knees) > 1:
            for side, _, p in knees:
                t = max(p, key=p.get)
                print(f"    {side} knee: {t} ({p[t]:.1%})")


if __name__ == "__main__":
    main()
