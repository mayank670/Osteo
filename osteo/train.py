"""Training loop. Designed to run on a Google Colab GPU.

    python -m osteo.train --data_dir data_clean --out_dir outputs
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

from .config import Config
from .data import make_loaders
from .model import build_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # older torch
        return torch.cuda.amp.GradScaler(enabled=enabled)


def class_weights(labels, n_classes):
    counts = np.bincount(np.asarray(labels), minlength=n_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    w = counts.sum() / (n_classes * counts)
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def predict_loader(model, loader, device, tta=True, amp=True):
    """Returns (probs [N,C] numpy, labels [N] numpy)."""
    model.eval()
    use_amp = amp and device.type == "cuda"
    all_p, all_y = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x).float()
            if tta:
                logits_f = model(torch.flip(x, dims=[3])).float()
        p = F.softmax(logits, dim=1)
        if tta:
            p = (p + F.softmax(logits_f, dim=1)) / 2
        all_p.append(p.cpu().numpy())
        all_y.append(np.asarray(y))
    return np.concatenate(all_p), np.concatenate(all_y)


def summarize(probs, labels):
    pred = probs.argmax(1)
    eps = 1e-7
    nll = float(-np.log(np.clip(probs[np.arange(len(labels)), labels], eps, 1.0)).mean())
    return {
        "loss": nll,
        "acc": float(accuracy_score(labels, pred)),
        "macro_f1": float(f1_score(labels, pred, average="macro")),
    }


def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, device, use_amp):
    model.train()
    tot_loss, tot_n, correct = 0.0, 0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = torch.as_tensor(y).to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
            loss = criterion(logits.float(), y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        n = y.size(0)
        tot_loss += loss.item() * n
        tot_n += n
        correct += (logits.argmax(1) == y).sum().item()
    return {"loss": tot_loss / max(tot_n, 1), "acc": correct / max(tot_n, 1)}


def fit(cfg: Config):
    set_seed(cfg.seed)
    device = get_device()
    use_amp = cfg.amp and device.type == "cuda"
    os.makedirs(cfg.out_dir, exist_ok=True)
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    if device.type != "cuda":
        print("WARNING: no GPU found. In Colab: Runtime > Change runtime type > T4 GPU.")

    loaders, df = make_loaders(cfg)
    train_labels = loaders["train"].dataset.labels
    print("Images per split:", {k: len(v.dataset) for k, v in loaders.items()})

    model = build_model(cfg.model_name, len(cfg.classes), cfg.pretrained).to(device)
    weight = class_weights(train_labels, len(cfg.classes)).to(device) if cfg.use_class_weights else None
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    steps_per_epoch = len(loaders["train"])
    total = cfg.epochs * steps_per_epoch
    warm = max(1, cfg.warmup_epochs * steps_per_epoch)

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / warm
        prog = (step - warm) / max(1, total - warm)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = make_scaler(use_amp)

    with open(os.path.join(cfg.out_dir, "config.json"), "w") as fh:
        json.dump(cfg.to_dict(), fh, indent=2)

    best = {"macro_f1": -1.0, "loss": float("inf")}
    best_epoch, bad_epochs, history = 0, 0, []
    ckpt_path = os.path.join(cfg.out_dir, "best_model.pt")

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        tr = train_one_epoch(model, loaders["train"], criterion, optimizer, scheduler, scaler, device, use_amp)
        vp, vy = predict_loader(model, loaders["val"], device, tta=cfg.tta, amp=cfg.amp)
        va = summarize(vp, vy)
        row = {"epoch": epoch, "train_loss": tr["loss"], "train_acc": tr["acc"],
               "val_loss": va["loss"], "val_acc": va["acc"], "val_macro_f1": va["macro_f1"],
               "lr": optimizer.param_groups[0]["lr"], "sec": time.time() - t0}
        history.append(row)
        pd.DataFrame(history).to_csv(os.path.join(cfg.out_dir, "history.csv"), index=False)

        improved = (va["macro_f1"] > best["macro_f1"] + 1e-6) or (
            abs(va["macro_f1"] - best["macro_f1"]) <= 1e-6 and va["loss"] < best["loss"])
        if improved:
            best, best_epoch, bad_epochs = va, epoch, 0
            torch.save({
                "model_state": model.state_dict(),
                "config": cfg.to_dict(),
                "classes": list(cfg.classes),
                "epoch": epoch,
                "val_metrics": {k: float(v) for k, v in va.items()},
            }, ckpt_path)
        else:
            bad_epochs += 1

        print(f"Epoch {epoch:02d}/{cfg.epochs} | train loss {tr['loss']:.4f} acc {tr['acc']:.3f} | "
              f"val loss {va['loss']:.4f} acc {va['acc']:.3f} F1 {va['macro_f1']:.3f} | "
              f"{row['sec']:.0f}s" + ("  *best*" if improved else ""))

        if bad_epochs >= cfg.patience:
            print(f"Early stopping: no val F1 improvement for {cfg.patience} epochs.")
            break

    print(f"Best epoch {best_epoch}: val acc {best['acc']:.3f}, val macro-F1 {best['macro_f1']:.3f}")
    print(f"Saved best model -> {ckpt_path}")
    return ckpt_path, pd.DataFrame(history)


def main():
    cfg = Config()
    ap = argparse.ArgumentParser()
    for k, v in cfg.to_dict().items():
        if isinstance(v, bool):
            ap.add_argument(f"--{k}", type=lambda s: s.lower() in ("1", "true", "yes"), default=v)
        elif isinstance(v, (int, float, str)):
            ap.add_argument(f"--{k}", type=type(v), default=v)
    args = ap.parse_args()
    for k, v in vars(args).items():
        setattr(cfg, k, v)
    fit(cfg)


if __name__ == "__main__":
    main()
