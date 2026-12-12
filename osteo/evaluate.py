"""Evaluate a checkpoint on the held-out test split.

    python -m osteo.evaluate --ckpt outputs/best_model.pt --data_dir data_clean
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, roc_auc_score, roc_curve)
from torch.utils.data import DataLoader

from .data import XrayDataset, build_transforms, read_manifest
from .predict import load_checkpoint
from .train import predict_loader


def _metrics(labels, probs, classes):
    pred = probs.argmax(1)
    m = {
        "n_images": int(len(labels)),
        "accuracy": float(accuracy_score(labels, pred)),
        "macro_f1": float(f1_score(labels, pred, average="macro")),
    }
    try:
        m["macro_roc_auc_ovr"] = float(roc_auc_score(labels, probs, multi_class="ovr", average="macro"))
    except ValueError as e:
        m["macro_roc_auc_ovr"] = None
        print("ROC-AUC not computed:", e)
    # bootstrap 95% CI for accuracy (test set is small -> show uncertainty)
    rng = np.random.default_rng(0)
    boots = [accuracy_score(labels[idx], pred[idx])
             for idx in (rng.integers(0, len(labels), len(labels)) for _ in range(2000))]
    m["accuracy_95ci"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    m["report"] = classification_report(labels, pred, labels=list(range(len(classes))),
                                        target_names=classes, digits=3, zero_division=0)
    m["confusion_matrix"] = confusion_matrix(labels, pred, labels=list(range(len(classes)))).tolist()
    return m


def _print_block(title, m):
    print(f"=== {title} ===")
    print(m["report"])
    print("Confusion matrix (rows = true, cols = predicted):")
    print(np.array(m["confusion_matrix"]))
    lo, hi = m["accuracy_95ci"]
    auc = m["macro_roc_auc_ovr"]
    print(f"accuracy {m['accuracy']:.3f} (95% CI {lo:.3f}-{hi:.3f}) | macro-F1 {m['macro_f1']:.3f} | "
          f"macro ROC-AUC {auc if auc is None else round(auc, 3)}\n")


def evaluate(ckpt_path, data_dir, split="test", out_dir=None, batch_size=16, num_workers=2, show=True):
    model, ckpt, device = load_checkpoint(ckpt_path)
    cfg, classes = ckpt["config"], ckpt["classes"]
    out_dir = out_dir or os.path.dirname(ckpt_path) or "."
    os.makedirs(out_dir, exist_ok=True)

    df = read_manifest(data_dir, classes)
    part = df[df["split"] == split].reset_index(drop=True)
    ds = XrayDataset(part, data_dir, classes, build_transforms(cfg["img_h"], cfg["img_w"], train=False))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    knee_probs, knee_labels = predict_loader(model, loader, device, tta=cfg.get("tta", True), amp=cfg.get("amp", True))
    part = part.assign(pred=[classes[i] for i in knee_probs.argmax(1)],
                       **{f"p_{c}": knee_probs[:, i] for i, c in enumerate(classes)})
    part.to_csv(os.path.join(out_dir, f"predictions_{split}.csv"), index=False)

    per_knee = _metrics(knee_labels, knee_probs, classes)
    _print_block(f"{split.upper()} SET - per knee ({len(knee_labels)} knee crops)", per_knee)

    # per X-ray: average the knees that came from the same original X-ray
    if "image_id" in part.columns:
        pcols = [f"p_{c}" for c in classes]
        g = part.groupby("image_id", sort=True).agg({**{c: "mean" for c in pcols}, "label": "first"})
        probs = g[pcols].to_numpy()
        labels = np.array([classes.index(l) for l in g["label"]])
        per_xray = _metrics(labels, probs, classes)
        _print_block(f"{split.upper()} SET - per X-ray ({len(labels)} X-rays, both knees averaged)  <- headline",
                     per_xray)
        headline = per_xray
    else:
        probs, labels, headline = knee_probs, knee_labels, per_knee
    cm = np.array(headline["confusion_matrix"])

    metrics = {"split": split, "unit": "x-ray" if "image_id" in part.columns else "image",
               "best_epoch": int(ckpt["epoch"]), **headline}
    if "image_id" in part.columns:
        metrics["per_knee"] = per_knee
    with open(os.path.join(out_dir, f"metrics_{split}.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)

    # figures
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix ({split}, per {metrics['unit']})")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    ax = axes[1]
    for i, c in enumerate(classes):
        if (labels == i).any() and (labels != i).any():
            fpr, tpr, _ = roc_curve(labels == i, probs[:, i])
            ax.plot(fpr, tpr, label=f"{c} (AUC {roc_auc_score(labels == i, probs[:, i]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC (one-vs-rest)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"eval_{split}.png"), dpi=120)
    if show:
        plt.show()
    plt.close(fig)
    return metrics, part


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="outputs/best_model.pt")
    ap.add_argument("--data_dir", default="data_knees")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()
    evaluate(args.ckpt, args.data_dir, args.split, args.out_dir, show=False)


if __name__ == "__main__":
    main()
