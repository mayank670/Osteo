"""Grad-CAM: shows WHERE in the X-ray the model looked to make its decision.
Use it to sanity-check that the model focuses on bone (knee joint, tibia/femur),
not on text markers, borders or image corners."""
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from .data import build_transforms, letterbox_resize, load_xray
from .model import gradcam_layer
from .predict import model_inputs


class GradCAM:
    def __init__(self, model, layer):
        self.model = model
        self.acts = None
        self.grads = None
        self.h = layer.register_forward_hook(self._fwd)

    def _fwd(self, module, inp, out):
        self.acts = out

        def _save(g):
            self.grads = g
        if out.requires_grad:
            out.register_hook(_save)

    def __call__(self, x, class_idx=None):
        self.model.eval()
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            logits = self.model(x)
            probs = F.softmax(logits.float(), dim=1)[0]
            if class_idx is None:
                class_idx = int(probs.argmax())
            self.model.zero_grad(set_to_none=True)
            logits[0, class_idx].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy(), class_idx, probs.detach().cpu().numpy()

    def remove(self):
        self.h.remove()


def _cam_for_crop(engine, crop, cfg, device):
    h, w = cfg["img_h"], cfg["img_w"]
    x = build_transforms(h, w, train=False)(crop.convert("L")).unsqueeze(0).to(device)
    cam, ci, probs = engine(x)
    shown = np.asarray(letterbox_resize(crop, h, w))
    return shown, cam, ci, probs


def gradcam_overlay(model, ckpt, device, pil_img):
    """Full X-ray (PIL) -> (RGB uint8 image with one heat-map panel per knee,
    {class: prob} averaged over the knees)."""
    cfg, classes = ckpt["config"], ckpt["classes"]
    engine = GradCAM(model, gradcam_layer(model, cfg["model_name"]))
    panels, all_probs = [], []
    try:
        for _, crop in model_inputs(ckpt, pil_img):
            shown, cam, _, probs = _cam_for_crop(engine, crop, cfg, device)
            base = np.repeat((shown.astype(np.float32) / 255.0)[..., None], 3, axis=2)
            heat = matplotlib.colormaps["jet"](cam)[..., :3]
            panels.append(np.clip(0.6 * base + 0.4 * heat, 0, 1))
            all_probs.append(probs)
    finally:
        engine.remove()
    gap = np.ones((panels[0].shape[0], 8, 3))
    out = panels[0]
    for p in panels[1:]:
        out = np.concatenate([out, gap, p], axis=1)
    mean = np.mean(all_probs, axis=0)
    return (out * 255).astype(np.uint8), {c: float(p) for c, p in zip(classes, mean)}


def gradcam_grid(model, ckpt, device, image_paths, true_labels=None, out_path=None, show=True):
    """image_paths are single-knee crops (the dataset images)."""
    cfg, classes = ckpt["config"], ckpt["classes"]
    engine = GradCAM(model, gradcam_layer(model, cfg["model_name"]))
    n = len(image_paths)
    pw = 2.3 if cfg["img_w"] < cfg["img_h"] else 3.2          # panel width (inches)
    ph = pw * cfg["img_h"] / cfg["img_w"]                       # panel height keeps the input aspect
    fig, axes = plt.subplots(2, n, figsize=(pw * n, 2 * ph + 1.2), squeeze=False)
    try:
        for k, p in enumerate(image_paths):
            shown, cam, ci, probs = _cam_for_crop(engine, load_xray(p), cfg, device)
            axes[0, k].imshow(shown, cmap="gray")
            title = f"pred: {classes[ci]}\n({probs[ci]:.0%})"
            if true_labels is not None:
                title = f"true: {true_labels[k]}\n" + title
            axes[0, k].set_title(title, fontsize=9)
            axes[1, k].imshow(shown, cmap="gray")
            axes[1, k].imshow(cam, cmap="jet", alpha=0.4)
            for r in (0, 1):
                axes[r, k].axis("off")
    finally:
        engine.remove()
    fig.tight_layout()
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        fig.savefig(out_path, dpi=110)
    if show:
        plt.show()
    plt.close(fig)
