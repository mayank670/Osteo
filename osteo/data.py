import os

import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Letterbox:
    """Pad a PIL image with black borders (image centred) to the target aspect
    ratio width/height. Keeps proportions so bones are never stretched/squashed."""

    def __init__(self, aspect=1.0):
        self.aspect = float(aspect)

    def __call__(self, img):
        w, h = img.size
        if w / h > self.aspect:          # too wide -> pad top/bottom
            nw, nh = w, int(round(w / self.aspect))
        else:                            # too tall -> pad left/right
            nw, nh = int(round(h * self.aspect)), h
        if (nw, nh) == (w, h):
            return img
        left, top = (nw - w) // 2, (nh - h) // 2
        return ImageOps.expand(img, border=(left, top, nw - w - left, nh - h - top), fill=0)


def letterbox_resize(img, img_h, img_w):
    """Exactly what the model sees (before normalisation), as a PIL 'L' image."""
    return Letterbox(img_w / img_h)(img.convert("L")).resize((img_w, img_h), Image.BILINEAR)


class ToRGB:
    """Grayscale X-ray -> 3 identical channels (pretrained ImageNet nets expect 3)."""

    def __call__(self, img):
        return img.convert("L").convert("RGB")


def load_xray(path):
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    return img.convert("L")


def build_transforms(img_h, img_w, train):
    """Input is ONE knee crop (see knee_crop.py), letterboxed to img_h x img_w."""
    if train:
        return T.Compose([
            Letterbox(img_w / img_h),
            T.Resize((img_h, img_w)),
            T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1), fill=0),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.2, contrast=0.2),
            ToRGB(),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return T.Compose([
        Letterbox(img_w / img_h),
        T.Resize((img_h, img_w)),
        ToRGB(),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class XrayDataset(Dataset):
    def __init__(self, df, data_dir, classes, transform):
        self.paths = [os.path.join(data_dir, f) for f in df["filename"]]
        self.labels = [classes.index(l) for l in df["label"]]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = load_xray(self.paths[i])
        return self.transform(img), self.labels[i]


def read_manifest(data_dir, classes):
    path = os.path.join(data_dir, "manifest.csv")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found - did you run prepare_data.py and unzip the bundle?")
    df = pd.read_csv(path)
    unknown = set(df["label"]) - set(classes)
    if unknown:
        raise ValueError(f"Unknown labels in manifest: {unknown}")
    missing = [f for f in df["filename"] if not os.path.isfile(os.path.join(data_dir, f))]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images listed in manifest are missing, e.g. {missing[:3]}")
    return df


def make_loaders(cfg):
    df = read_manifest(cfg.data_dir, cfg.classes)
    pin = torch.cuda.is_available()
    loaders = {}
    for split in ["train", "val", "test"]:
        part = df[df["split"] == split].reset_index(drop=True)
        if len(part) == 0:
            raise ValueError(f"No images in split '{split}'")
        ds = XrayDataset(part, cfg.data_dir, cfg.classes, build_transforms(cfg.img_h, cfg.img_w, split == "train"))
        loaders[split] = DataLoader(
            ds,
            batch_size=cfg.batch_size,
            shuffle=(split == "train"),
            drop_last=(split == "train" and len(ds) > cfg.batch_size),
            num_workers=cfg.num_workers,
            pin_memory=pin,
            persistent_workers=cfg.num_workers > 0,
        )
    return loaders, df
