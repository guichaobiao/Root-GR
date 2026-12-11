from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import math
from pathlib import Path


@dataclass
class TrainingConfig:
    epochs: int = 80
    batch_size: int = 8
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 10
    seed: int | str = ""
    adam_betas: tuple[float, float] | str = ""
    adam_epsilon: float | str = ""
    warmup_start_factor: float | str = ""
    minimum_learning_rate: float | str = ""


def learning_rate(epoch, cfg):

    if epoch < cfg.warmup_epochs:
        fraction = epoch / max(cfg.warmup_epochs - 1, 1)
        return cfg.learning_rate * (cfg.warmup_start_factor + (1 - cfg.warmup_start_factor) * fraction)
    fraction = (epoch - cfg.warmup_epochs) / max(cfg.epochs - cfg.warmup_epochs - 1, 1)
    return cfg.minimum_learning_rate + (cfg.learning_rate - cfg.minimum_learning_rate) * (1 + math.cos(math.pi * fraction)) / 2


def validate_root_training(cfg, refine):

    from rootgr.common import require_values
    require_values(cfg, "normalization_mean", "normalization_std", "gaussian_sigma",
                   "gaussian_truncate", "focal_alpha", "focal_gamma", "mse_fraction",
                   "root_support_threshold", "background_threshold", "hard_negative_threshold",
                   "positive_mse_weight", "hard_negative_mse_weight", "nonroot_peak_threshold",
                   "nonroot_pool_size", "nonroot_weight")
    if cfg.new_normalization == "group":
        require_values(cfg, "new_norm_groups")
    if refine:
        require_values(cfg, "offset_sample_offsets", "uncertainty_background_threshold",
                       "uncertainty_negative_ratio", "uncertainty_weight", "refinement_weight",
                       "protection_weight", "shape_drift_weight")
        if cfg.protection_weight > 0:
            require_values(cfg, "shape_drift_beta")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["detector-base", "localization", "prior"], required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args()
    import copy
    import json
    import random
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from rootgr.common import load_checkpoint, model_state, require_values, restored_config
    from rootgr.data import AugmentationConfig, RootDataset, PseudoDataset, assert_disjoint, collate

    cfg = TrainingConfig(epochs=args.epochs)
    require_values(cfg)
    if (cfg.epochs <= cfg.warmup_epochs or cfg.batch_size < 1 or cfg.adam_epsilon <= 0 or
            cfg.learning_rate <= 0 or cfg.weight_decay < 0 or
            not 0 <= cfg.minimum_learning_rate <= cfg.learning_rate or
            not 0 <= cfg.warmup_start_factor <= 1 or
            len(cfg.adam_betas) != 2 or any(not 0 <= beta < 1 for beta in cfg.adam_betas)):
        raise ValueError("Invalid optimizer or training schedule settings.")
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    device = torch.device(args.device)
    augmentation = AugmentationConfig()
    augmentation.validate()
    baseline = None
    configs = {"training_config": asdict(cfg), "augmentation_config": asdict(augmentation)}
    if args.stage == "prior":
        from rootgr.prior import PriorConfig, PriorLossConfig, PriorNet, prior_loss
        from rootgr.supervision import RootEncodingConfig
        model_cfg, loss_cfg, encoding_cfg = PriorConfig(), PriorLossConfig(), RootEncodingConfig()
        for config in (model_cfg, loss_cfg, encoding_cfg):
            require_values(config)
        model = PriorNet(model_cfg)
        train_set = PseudoDataset(args.train_manifest, encoding_cfg, augmentation)
        val_set = PseudoDataset(args.val_manifest, encoding_cfg)
        configs.update(prior_config=asdict(model_cfg), prior_loss_config=asdict(loss_cfg),
                       encoding_config=asdict(encoding_cfg))

        def compute(batch):
            return prior_loss(model(batch["inp"]), batch, loss_cfg)
    else:
        from rootgr.localization import (LocalizationConfig, RSLNet, detection_loss,
                                          localization_loss)
        if args.stage == "localization":
            if args.baseline_checkpoint is None:
                parser.error("--baseline-checkpoint is required for localization adaptation")
            checkpoint = load_checkpoint(args.baseline_checkpoint)
            if checkpoint.get("stage") != "detector-base":
                raise ValueError("Use a detector-base checkpoint produced by train.py as the fixed reference.")
            model_cfg = restored_config(LocalizationConfig, checkpoint, "localization_config")
            validate_root_training(model_cfg, refine=True)
            model = RSLNet(model_cfg, pretrained=False)
            model.load_state_dict(model_state(checkpoint), strict=True)
            baseline = copy.deepcopy(model).to(device).eval().requires_grad_(False)
        else:
            model_cfg = LocalizationConfig()
            validate_root_training(model_cfg, refine=False)
            model = RSLNet(model_cfg, pretrained=True)
        train_set = RootDataset(args.train_manifest, model_cfg, augmentation)
        val_set = RootDataset(args.val_manifest, model_cfg)
        configs["localization_config"] = asdict(model_cfg)

        def compute(batch):
            if args.stage == "detector-base":
                return detection_loss(model.baseline_logits(batch["image"]), batch["heatmap"], model_cfg)
            with torch.no_grad():
                reference = baseline.baseline_logits(batch["image"])
            return localization_loss(model(batch["image"]), batch, reference, model_cfg)

    assert_disjoint(train_set.records, val_set.records)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                                  betas=cfg.adam_betas, eps=cfg.adam_epsilon,
                                  weight_decay=cfg.weight_decay)

    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_set, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate)
    args.output.mkdir(parents=True, exist_ok=True)

    def move(batch):
        return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}

    best = float("inf")
    for epoch in range(cfg.epochs):
        rate = learning_rate(epoch, cfg)
        for group in optimizer.param_groups:
            group["lr"] = rate
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            losses = compute(move(batch))
            if not torch.isfinite(losses["total"]):
                raise RuntimeError("Non-finite training loss; check input data and supplied settings.")
            losses["total"].backward()
            optimizer.step()
        model.eval()
        totals, count = {}, 0
        with torch.no_grad():
            for batch in val_loader:
                batch = move(batch)
                size = next(value.shape[0] for value in batch.values() if torch.is_tensor(value))
                for name, value in compute(batch).items():
                    totals[name] = totals.get(name, 0.0) + float(value) * size
                count += size
        validation = {key: value / count for key, value in totals.items()}
        if not math.isfinite(validation["total"]):
            raise RuntimeError("Non-finite validation loss.")
        state = {"model": model.state_dict(), "stage": args.stage, "epoch": epoch + 1,
                 "optimizer": optimizer.state_dict(), **configs}
        torch.save(state, args.output / "last.pt")
        if validation["total"] < best:
            best = validation["total"]
            torch.save(state, args.output / "best.pt")
        print(json.dumps({"epoch": epoch + 1, "learning_rate": rate, **validation}), flush=True)


if __name__ == "__main__":
    main()
