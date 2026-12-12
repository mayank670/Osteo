"""Export the trained checkpoint to ONNX for the browser frontend (frontend/index.html, frontend/app.js).

The exported graph takes the letterboxed, resized grayscale X-ray (1x1xHxW, pixel
values 0..255) and returns
    probs : 1x3          softmax probabilities, averaged with the horizontally
                         flipped image (same flip-TTA as osteo/predict.py)
    cam   : 1x3xHxW      Grad-CAM map for each class (un-normalised; the page
                         min-max scales it like osteo/gradcam.py)

For EfficientNet (features -> global average pool -> linear) the Grad-CAM channel
weights are mean(d logit_c / d A_k) = W[c, k] / (h*w): the same for every pixel,
so Grad-CAM equals CAM and needs no backward pass. verify() checks this against
osteo/gradcam.py.

Run (CPU is fine, no training):
    python export_onnx.py --ckpt results_run/best_model.pt --out frontend/model.onnx
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from osteo.data import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from osteo.predict import load_checkpoint  # noqa: E402


class Deploy(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.features = model.features
        self.fc = model.classifier[1]          # Dropout is identity in eval
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def logits_and_maps(self, x):
        a = self.features(x)                               # 1 x K x h x w
        return self.fc(a.mean(dim=(2, 3))), a

    def forward(self, gray):                               # 1 x 1 x H x W, 0..255
        x = (gray / 255.0).expand(-1, 3, -1, -1)
        x = (x - self.mean) / self.std
        logits, a = self.logits_and_maps(x)
        logits_f, _ = self.logits_and_maps(torch.flip(x, dims=[3]))
        probs = (F.softmax(logits, 1) + F.softmax(logits_f, 1)) / 2
        cam = F.relu(torch.einsum("ck,bkhw->bchw", self.fc.weight, a))
        cam = F.interpolate(cam, size=gray.shape[-2:], mode="bilinear", align_corners=False)
        return probs, cam


def export(ckpt_path, out_path):
    model, ckpt, _ = load_checkpoint(ckpt_path, torch.device("cpu"))
    cfg = ckpt["config"]
    assert cfg["model_name"].startswith("efficientnet"), "CAM shortcut is exact only for EfficientNet heads"
    assert not cfg.get("knee_crop", False), "frontend expects the whole-X-ray model"
    net = Deploy(model).eval()
    dummy = torch.zeros(1, 1, cfg["img_h"], cfg["img_w"])
    torch.onnx.export(net, (dummy,), out_path, input_names=["gray"], output_names=["probs", "cam"],
                      opset_version=17, dynamo=False)
    print(f"wrote {out_path} ({os.path.getsize(out_path) / 1e6:.1f} MB)")
    return model, ckpt, net


def verify(model, ckpt, onnx_path, image_paths):
    """ONNX output vs osteo.predict (probs) and osteo.gradcam (heat-map)."""
    import onnxruntime as ort
    from osteo.data import letterbox_resize, load_xray
    from osteo.gradcam import GradCAM, _cam_for_crop
    from osteo.model import gradcam_layer
    from osteo.predict import predict_crop

    cfg, classes = ckpt["config"], ckpt["classes"]
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    engine = GradCAM(model, gradcam_layer(model, cfg["model_name"]))
    worst_p, worst_cam = 0.0, 0.0
    for p in image_paths:
        img = load_xray(p)
        gray = np.asarray(letterbox_resize(img, cfg["img_h"], cfg["img_w"]), dtype=np.float32)[None, None]
        probs, cam = sess.run(None, {"gray": gray})
        ref = predict_crop(model, ckpt, img, torch.device("cpu"))
        worst_p = max(worst_p, float(np.abs(probs[0] - np.array([ref[c] for c in classes])).max()))
        _, ref_cam, ci, _ = _cam_for_crop(engine, img, cfg, torch.device("cpu"))
        c = cam[0, ci] - cam[0, ci].min()
        c = c / (c.max() + 1e-8)
        worst_cam = max(worst_cam, float(np.abs(c - ref_cam).max()))
    engine.remove()
    print(f"verified {len(image_paths)} images: max |prob diff| = {worst_p:.2e}, "
          f"max |heat-map diff| = {worst_cam:.2e}")
    assert worst_p < 1e-4 and worst_cam < 1e-3, "ONNX export does not match PyTorch"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results_run/best_model.pt")
    ap.add_argument("--out", default="frontend/model.onnx")
    ap.add_argument("--verify", nargs="*", default=[], help="X-ray images to check the export on")
    args = ap.parse_args()
    m, ck, _ = export(args.ckpt, args.out)
    if args.verify:
        verify(m, ck, args.out, args.verify)
