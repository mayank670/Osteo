from dataclasses import dataclass, field, asdict

CLASSES = ["Normal", "Osteopenia", "Osteoporosis"]


@dataclass
class Config:
    # paths
    # Two modes:
    #   knee_crop=False -> whole X-ray, data_clean/, 448x448  (main model, ~76% test accuracy)
    #   knee_crop=True  -> one joint-centred knee per input, data_knees/, 512x256 (bone-only experiment, ~48%)
    knee_crop: bool = False
    data_dir: str = "data_clean"            # folder containing manifest.csv and images/
    out_dir: str = "outputs"                # checkpoints, logs, figures

    # model
    model_name: str = "efficientnet_b0"     # efficientnet_b0 | efficientnet_v2_s | convnext_tiny | resnet50
    pretrained: bool = True
    img_h: int = 448
    img_w: int = 448

    # optimisation
    epochs: int = 40
    batch_size: int = 16
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 2
    label_smoothing: float = 0.1
    use_class_weights: bool = True
    patience: int = 10                      # early stopping on val macro-F1
    amp: bool = True                        # mixed precision (only used on CUDA)

    # misc
    num_workers: int = 2
    seed: int = 42
    tta: bool = True                        # horizontal-flip test-time augmentation
    classes: list = field(default_factory=lambda: list(CLASSES))

    def to_dict(self):
        return asdict(self)
