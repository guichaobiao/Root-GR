from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from .common import require_values


@dataclass
class PriorConfig:

    base_channels: int | str = ""
    norm_groups: int | str = ""
    depth: int | str = ""
    kernel_size: int | str = ""
    orientation_bins: int = 16


class _ConvBlock(nn.Sequential):
    def __init__(self, in_channels, out_channels, cfg):
        padding = cfg.kernel_size // 2
        super().__init__(
            nn.Conv2d(in_channels, out_channels, cfg.kernel_size, padding=padding),
            nn.GroupNorm(cfg.norm_groups, out_channels), nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, cfg.kernel_size, padding=padding),
            nn.GroupNorm(cfg.norm_groups, out_channels), nn.SiLU(),
        )


class PriorNet(nn.Module):


    def __init__(self, config: PriorConfig):
        super().__init__()
        require_values(config, "base_channels", "norm_groups", "depth", "kernel_size")
        if min(config.base_channels, config.norm_groups, config.depth, config.kernel_size) < 1:
            raise ValueError("PriorNet dimensions must be positive integers")
        if config.kernel_size % 2 != 1 or config.base_channels % config.norm_groups:
            raise ValueError("Use an odd kernel_size and norm_groups dividing base_channels")
        if config.orientation_bins < 2:
            raise ValueError("At least two axial bins are required")
        self.config = config
        widths = [config.base_channels * 2 ** i for i in range(config.depth + 1)]
        self.down = nn.ModuleList(
            _ConvBlock(4 if i == 0 else widths[i - 1], width, config)
            for i, width in enumerate(widths[:-1])
        )
        self.middle = _ConvBlock(widths[-2], widths[-1], config)
        self.up = nn.ModuleList(
            nn.ConvTranspose2d(widths[i + 1], widths[i], 2, stride=2)
            for i in reversed(range(config.depth))
        )
        self.fuse = nn.ModuleList(
            _ConvBlock(2 * widths[i], widths[i], config)
            for i in reversed(range(config.depth))
        )
        self.fields_head = nn.Conv2d(widths[0], 5, 1)
        self.orientation_head = nn.Conv2d(widths[0], config.orientation_bins, 1)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 4:
            raise ValueError("PriorNet expects Bx4xHxW RGB/root tensors")
        if min(x.shape[-2:]) < 2 ** self.config.depth:
            raise ValueError("Input is too small for the configured encoder depth")
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.middle(x)
        for up, fuse, skip in zip(self.up, self.fuse, reversed(skips)):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = fuse(torch.cat((skip, x), dim=1))
        raw, logits = self.fields_head(x), self.orientation_head(x)

        log_distribution = F.log_softmax(logits.float(), dim=1)
        distribution = log_distribution.exp()
        entropy = -(distribution * log_distribution).sum(1, keepdim=True)
        entropy = entropy / math.log(self.config.orientation_bins)
        tangent = F.normalize(raw[:, 2:4].float(), dim=1, eps=torch.finfo(torch.float32).eps)
        return {
            "raw": raw, "P_logit": raw[:, :1], "R_raw": raw[:, 1:2],
            "t_raw": raw[:, 2:4], "C_raw": raw[:, 4:5],
            "P": raw[:, :1].sigmoid(), "R": raw[:, 1:2].sigmoid(),
            "t": tangent, "C": raw[:, 4:5].sigmoid(),
            "orientation_logits": logits, "orientation_distribution": distribution,
            "orientation_entropy": entropy, "orientation_confidence": 1 - entropy,
        }


@dataclass
class PriorLossConfig:

    p_weight: float | str = ""
    radius_weight: float | str = ""
    consistency_weight: float | str = ""
    tangent_weight: float | str = ""
    orientation_weight: float | str = ""
    uncertainty_weight: float | str = ""
    topology_weight: float | str = ""
    smoothness_weight: float | str = ""
    negative_root_weight: float | str = ""
    direction_weight: float | str = ""
    structure_weight: float | str = ""
    background_scale: float | str = ""
    tangent_proximity_mix: float | str = ""
    orientation_coherence_floor: float | str = ""
    robust_beta: float | str = ""
    topology_size: int | str = ""
    skeleton_iterations: int | str = ""


def _weighted_mean(value, weight, quality):
    eps = torch.finfo(value.dtype).eps

    per_instance = (value * weight).sum((1, 2, 3)) / weight.sum((1, 2, 3)).clamp_min(eps)
    return (per_instance * quality.flatten()).mean()


def _soft_erode(x):
    vertical = -F.max_pool2d(-x, (3, 1), stride=1, padding=(1, 0))
    horizontal = -F.max_pool2d(-x, (1, 3), stride=1, padding=(0, 1))
    return torch.minimum(vertical, horizontal)


def _soft_dilate(x):
    return F.max_pool2d(x, 3, stride=1, padding=1)


def _soft_skeleton(x, iterations):
    x = x.clamp(0, 1)
    skeleton = F.relu(x - _soft_dilate(_soft_erode(x)))
    for _ in range(iterations - 1):
        x = _soft_erode(x)
        delta = F.relu(x - _soft_dilate(_soft_erode(x)))
        skeleton = skeleton + F.relu(delta - skeleton * delta)
    return skeleton


def _topology_loss(prediction, skeleton, mask, cfg):
    size = (cfg.topology_size, cfg.topology_size)
    prediction = F.interpolate(prediction, size=size, mode="bilinear", align_corners=False)
    skeleton = F.interpolate(skeleton, size=size, mode="nearest")
    mask = F.interpolate(mask, size=size, mode="nearest")
    predicted_skeleton = _soft_skeleton(prediction, cfg.skeleton_iterations)
    eps = torch.finfo(prediction.dtype).eps
    axes = (1, 2, 3)
    precision = (predicted_skeleton * mask).sum(axes) / (predicted_skeleton.sum(axes) + eps)
    sensitivity = (skeleton * prediction).sum(axes) / (skeleton.sum(axes) + eps)
    return (1 - 2 * precision * sensitivity / (precision + sensitivity + eps)).mean()


def _smoothness(tangent, weight):
    numerator, denominator = tangent.new_zeros(()), tangent.new_zeros(())
    for axis in (-2, -1):
        before = [slice(None)] * tangent.ndim
        after = before.copy()
        before[axis], after[axis] = slice(None, -1), slice(1, None)
        first, second = tangent[tuple(before)], tangent[tuple(after)]
        pair_weight = weight[tuple(before)] * weight[tuple(after)]
        discrepancy = 1 - (first * second).sum(1, keepdim=True).abs().clamp(max=1)
        numerator = numerator + (discrepancy * pair_weight).sum()
        denominator = denominator + pair_weight.sum()
    return numerator / denominator.clamp_min(torch.finfo(tangent.dtype).eps)


def prior_loss(output, batch, cfg: PriorLossConfig) -> dict:


    require_values(cfg, *cfg.__dataclass_fields__)
    if any(value < 0 for key, value in vars(cfg).items() if key.endswith("weight")):
        raise ValueError("Loss weights must be nonnegative")
    if not 0 <= cfg.tangent_proximity_mix <= 1 or not 0 <= cfg.orientation_coherence_floor <= 1:
        raise ValueError("Loss mixture parameters must lie in [0, 1]")
    if cfg.robust_beta <= 0 or cfg.background_scale < 0:
        raise ValueError("robust_beta must be positive and background_scale nonnegative")
    if cfg.topology_size < 1 or cfg.skeleton_iterations < 1:
        raise ValueError("Topology size and skeleton iterations must be positive")
    logits = output["P_logit"].float()
    p, radius, consistency = logits.sigmoid(), output["R_raw"].float().sigmoid(), output["C_raw"].float().sigmoid()
    tangent = F.normalize(output["t_raw"].float(), dim=1, eps=torch.finfo(logits.dtype).eps)
    mask, skeleton = batch["mask"].float(), batch["skel_gt"].float()
    proximity, coherence = batch["prox_gt"].float(), batch["coh_gt"].float()
    quality = batch["pseudo_quality"].float().reshape(-1, 1, 1, 1)
    if quality.shape[0] != mask.shape[0] or not torch.isfinite(quality).all() or ((quality < 0) | (quality > 1)).any():
        raise ValueError("pseudo_quality must contain one finite score in [0, 1] per instance")
    positive = (mask > 0).float()
    negative = 1 - positive
    ratio = positive.sum((1, 2, 3), keepdim=True) / negative.sum((1, 2, 3), keepdim=True).clamp_min(1)
    balanced = negative * ratio.clamp(max=1)
    field_weight = positive + balanced
    shape_weight = positive + balanced * cfg.background_scale
    mix = cfg.tangent_proximity_mix
    tangent_weight = mask * (mix * proximity + (1 - mix) * batch["c_gt"].float())
    target_tangent = F.normalize(batch["t_gt"].float(), dim=1, eps=torch.finfo(logits.dtype).eps)

    tangent_valid = (batch["t_gt"].square().sum(1, keepdim=True) > 0).float()
    tangent_weight = tangent_weight * tangent_valid
    terms = {
        "p": _weighted_mean(F.binary_cross_entropy_with_logits(logits, batch["P_gt"].float(), reduction="none"), field_weight, quality),
        "R": _weighted_mean(F.smooth_l1_loss(radius, batch["R_gt"].float(), beta=cfg.robust_beta, reduction="none"), shape_weight, quality),
        "C": _weighted_mean(F.smooth_l1_loss(consistency, batch["c_gt"].float(), beta=cfg.robust_beta, reduction="none"), shape_weight, quality),
        "tangent": _weighted_mean(1 - (tangent * target_tangent).sum(1, keepdim=True).abs().clamp(max=1), tangent_weight, quality),
    }
    bins = output["orientation_logits"].shape[1]
    angles = torch.atan2(target_tangent[:, 1], target_tangent[:, 0]).remainder(math.pi)
    targets = (angles * bins / math.pi).floor().long().clamp(0, bins - 1)
    cross_entropy = F.cross_entropy(output["orientation_logits"].float(), targets, reduction="none").unsqueeze(1)
    floor = cfg.orientation_coherence_floor
    orientation_weight = mask * (floor + (1 - floor) * coherence) * tangent_valid
    terms["orientation"] = _weighted_mean(cross_entropy, orientation_weight, quality)
    terms["uncertainty"] = _weighted_mean((output["orientation_entropy"] - (1 - coherence)).square(), mask, quality)
    negative_terms = []
    negative_points = batch.get("neg_pts", [[] for _ in range(mask.shape[0])])
    if len(negative_points) != mask.shape[0]:
        raise ValueError("neg_pts must contain one point list per instance")
    height, width = mask.shape[-2:]
    for index, points in enumerate(negative_points):
        points = torch.as_tensor(points, device=logits.device, dtype=logits.dtype).reshape(-1, 2)
        inside = (points[:, 0] >= 0) & (points[:, 0] <= width - 1) & (points[:, 1] >= 0) & (points[:, 1] <= height - 1)
        points = points[inside]
        if points.numel():
            grid = points / points.new_tensor([max(width - 1, 1), max(height - 1, 1)]) * 2 - 1
            sampled = F.grid_sample(logits[index:index + 1], grid.reshape(1, -1, 1, 2), align_corners=True)
            negative_terms.append(F.binary_cross_entropy_with_logits(sampled, torch.zeros_like(sampled)) * quality[index, 0, 0, 0])
    terms["negative_root"] = torch.stack(negative_terms).mean() if negative_terms else logits.new_zeros(())
    terms["topology"] = _topology_loss(p, skeleton, mask, cfg) if cfg.topology_weight else logits.new_zeros(())
    terms["smoothness"] = _smoothness(tangent, mask * consistency.detach())
    terms["geometry"] = cfg.p_weight * terms["p"] + cfg.radius_weight * terms["R"] + cfg.consistency_weight * terms["C"]
    terms["direction"] = cfg.tangent_weight * terms["tangent"] + cfg.orientation_weight * terms["orientation"] + cfg.uncertainty_weight * terms["uncertainty"]
    terms["structure"] = cfg.topology_weight * terms["topology"] + cfg.smoothness_weight * terms["smoothness"] + cfg.negative_root_weight * terms["negative_root"]
    terms["total"] = terms["geometry"] + cfg.direction_weight * terms["direction"] + cfg.structure_weight * terms["structure"]
    return terms
