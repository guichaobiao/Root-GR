from dataclasses import dataclass
from typing import Tuple, Union

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50

from .common import require_values


@dataclass
class LocalizationConfig:

    pretrained_weights: str = ""
    decoder_channels: Union[Tuple[int, int, int, int, int], str] = ""
    attention_reduction: Union[int, str] = ""
    attention_residual_init: Union[float, str] = ""
    attention_fusion_init: Union[Tuple[float, float], str] = ""
    new_normalization: Union[str, str] = ""
    new_norm_groups: Union[int, str] = ""
    rsse_reduction: Union[int, str] = ""
    rsse_min_hidden: Union[int, str] = ""
    rsse_pool_sizes: Union[Tuple[int, int], str] = ""
    herf_hidden: Union[int, str] = ""
    offset_hidden: Union[int, str] = ""
    offset_norm_groups: Union[int, str] = ""
    offset_bins: Union[Tuple[float, ...], str] = ""
    uncertainty_bias: Union[float, str] = ""


    normalization_mean: Union[Tuple[float, float, float], str] = ""
    normalization_std: Union[Tuple[float, float, float], str] = ""
    gaussian_sigma: Union[float, str] = ""
    gaussian_truncate: Union[float, str] = ""


    focal_alpha: Union[float, str] = ""
    focal_gamma: Union[float, str] = ""
    mse_fraction: Union[float, str] = ""
    root_support_threshold: Union[float, str] = ""
    background_threshold: Union[float, str] = ""
    hard_negative_threshold: Union[float, str] = ""
    positive_mse_weight: Union[float, str] = ""
    hard_negative_mse_weight: Union[float, str] = ""
    nonroot_peak_threshold: Union[float, str] = ""
    nonroot_pool_size: Union[int, str] = ""
    nonroot_weight: Union[float, str] = ""
    offset_sample_offsets: Union[Tuple[Tuple[int, int], ...], str] = ""
    uncertainty_background_threshold: Union[float, str] = ""
    uncertainty_negative_ratio: Union[float, str] = ""
    uncertainty_weight: Union[float, str] = ""
    refinement_weight: Union[float, str] = ""
    protection_weight: Union[float, str] = ""
    shape_drift_weight: Union[float, str] = ""
    shape_drift_beta: Union[float, str] = ""


    base_peak_threshold: Union[float, str] = ""
    base_nms_threshold: Union[float, str] = ""
    minimum_peak_threshold: Union[float, str] = ""
    minimum_nms_threshold: Union[float, str] = ""
    adaptive_peak_scale: Union[float, str] = ""
    adaptive_confidence_switch: Union[float, str] = ""
    first_peak_distance: Union[int, str] = ""
    second_peak_distance: Union[int, str] = ""
    sps_exclude_border: Union[bool, str] = ""


def _positive(name, value):
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def _odd_kernel(name, value):
    if not isinstance(value, int) or value <= 0 or value % 2 == 0:
        raise ValueError(f"{name} must be a positive odd integer")


def _normalization(channels, cfg):
    if cfg.new_normalization == "batch":
        return nn.BatchNorm2d(channels)
    if cfg.new_normalization == "group":
        require_values(cfg, "new_norm_groups")
        groups = cfg.new_norm_groups
        if groups <= 0 or channels % groups:
            raise ValueError("new_norm_groups must divide all new-module channels")
        return nn.GroupNorm(groups, channels)
    raise ValueError("new_normalization must be 'batch' or 'group'")


class _DoubleConv(nn.Sequential):
    def __init__(self, incoming, outgoing):
        super().__init__(
            nn.Conv2d(incoming, outgoing, 3, padding=1),
            nn.BatchNorm2d(outgoing), nn.ReLU(inplace=True),
            nn.Conv2d(outgoing, outgoing, 3, padding=1),
            nn.BatchNorm2d(outgoing), nn.ReLU(inplace=True),
        )


class _RootAttention(nn.Module):
    def __init__(self, channels, cfg):
        super().__init__()
        hidden = channels // cfg.attention_reduction
        _positive("attention hidden channels", hidden)
        self.spatial = nn.Sequential(
            nn.Conv2d(channels, hidden, 1), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, 1), nn.Sigmoid(),
        )
        self.channel = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True), nn.Conv2d(hidden, channels, 1), nn.Sigmoid(),
        )
        self.local = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.Conv2d(channels, channels, 1), nn.ReLU(inplace=True),
        )
        self.fusion = nn.Parameter(torch.tensor(cfg.attention_fusion_init, dtype=torch.float32))
        self.residual = nn.Parameter(torch.tensor(cfg.attention_residual_init, dtype=torch.float32))

    def forward(self, value):
        weights = self.fusion.sigmoid()
        weights = weights / weights.sum().clamp_min(torch.finfo(weights.dtype).eps)
        attended = weights[0] * value * self.spatial(value) + weights[1] * value * self.channel(value)
        return value + self.residual.sigmoid() * self.local(attended)


class RootSelectiveSpectralEnhancement(nn.Module):
    def __init__(self, channels, cfg):
        super().__init__()
        self.pool_sizes = cfg.rsse_pool_sizes
        hidden = max(channels // cfg.rsse_reduction, cfg.rsse_min_hidden)
        self.band_gate = nn.Sequential(
            nn.Conv2d(2, hidden, 3, padding=1, bias=False),
            _normalization(hidden, cfg), nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 2, 1), nn.Sigmoid(),
        )
        self.mix = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            _normalization(channels, cfg), nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            _normalization(channels, cfg),
        )
        self.residual_scale = nn.Parameter(torch.zeros(()))

    def forward(self, value):
        local_kernel, broad_kernel = self.pool_sizes
        local = F.avg_pool2d(value, local_kernel, stride=1, padding=local_kernel // 2)
        low = F.avg_pool2d(value, broad_kernel, stride=1, padding=broad_kernel // 2)
        middle, high = local - low, value - local
        energy = torch.cat((middle.abs().mean(1, keepdim=True), high.abs().mean(1, keepdim=True)), 1)
        gates = self.band_gate(energy)
        residual = self.mix(torch.cat((middle * gates[:, :1], high * gates[:, 1:]), 1))
        return value + self.residual_scale * residual


class HighResolutionExpandedFusion(nn.Module):
    def __init__(self, target_channels, source_channels, cfg):
        super().__init__()
        hidden = min(cfg.herf_hidden, target_channels)
        self.target = nn.Conv2d(target_channels, hidden, 1, bias=False)
        self.source = nn.Conv2d(source_channels, hidden, 1, bias=False)
        self.gate = nn.Sequential(
            nn.Conv2d(hidden * 2, hidden, 3, padding=1, groups=hidden, bias=False),
            _normalization(hidden, cfg), nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, 1), nn.Sigmoid(),
        )
        self.out = nn.Sequential(nn.Conv2d(hidden, target_channels, 1, bias=False), _normalization(target_channels, cfg))
        self.residual_scale = nn.Parameter(torch.zeros(()))

    def forward(self, target, source):
        source = F.interpolate(source, size=target.shape[-2:], mode="bilinear", align_corners=False)
        source = self.source(source)
        gate = self.gate(torch.cat((self.target(target), source), 1))
        return target + self.residual_scale * self.out(source * gate)


class _LocalUncertaintyHead(nn.Module):
    def __init__(self, channels, cfg):
        super().__init__()
        hidden, groups = cfg.offset_hidden, cfg.offset_norm_groups
        if groups <= 0 or hidden % groups:
            raise ValueError("offset_norm_groups must divide offset_hidden")
        bins = torch.tensor(cfg.offset_bins, dtype=torch.float32)
        if bins.ndim != 1 or len(bins) < 2 or not torch.isfinite(bins).all() or not (bins[1:] > bins[:-1]).all():
            raise ValueError("offset_bins must contain at least two finite, strictly increasing values")
        self.register_buffer("offset_bins", bins)
        self.stem = nn.Sequential(
            nn.Conv2d(channels, hidden, 3, padding=1, bias=False),
            nn.GroupNorm(groups, hidden), nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),
            nn.GroupNorm(groups, hidden), nn.SiLU(inplace=True),
        )
        self.offset = nn.Conv2d(hidden, 2 * len(bins), 1)
        self.uncertainty = nn.Conv2d(hidden, 1, 1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        nn.init.zeros_(self.uncertainty.weight)
        nn.init.constant_(self.uncertainty.bias, cfg.uncertainty_bias)

    def forward(self, value):
        hidden = self.stem(value)
        batch, _, height, width = hidden.shape
        return self.offset(hidden).reshape(batch, 2, len(self.offset_bins), height, width), self.uncertainty(hidden)


class RSLNet(nn.Module):


    def __init__(self, cfg: LocalizationConfig, pretrained: bool = False):
        super().__init__()
        require_values(cfg, "decoder_channels", "attention_reduction", "attention_residual_init",
                       "attention_fusion_init", "new_normalization", "rsse_reduction", "rsse_min_hidden",
                       "rsse_pool_sizes", "herf_hidden", "offset_hidden", "offset_norm_groups",
                       "offset_bins", "uncertainty_bias")
        if len(cfg.decoder_channels) != 5 or any(not isinstance(v, int) or v <= 0 for v in cfg.decoder_channels):
            raise ValueError("decoder_channels must contain five positive integers, from coarse to fine")
        if len(cfg.attention_fusion_init) != 2:
            raise ValueError("attention_fusion_init needs spatial and channel initialization values")
        if len(cfg.rsse_pool_sizes) != 2:
            raise ValueError("rsse_pool_sizes needs the local and broad averaging kernels")
        for kernel in cfg.rsse_pool_sizes:
            _odd_kernel("RSSE pooling kernel", kernel)
        if cfg.rsse_pool_sizes[0] >= cfg.rsse_pool_sizes[1]:
            raise ValueError("the broad RSSE kernel must exceed the local kernel")
        for name in ("attention_reduction", "rsse_reduction", "rsse_min_hidden", "herf_hidden", "offset_hidden"):
            _positive(name, getattr(cfg, name))
        self.cfg = cfg
        weights = None
        if pretrained:
            require_values(cfg, "pretrained_weights")
            try:
                weights = ResNet50_Weights[cfg.pretrained_weights]
            except KeyError as error:
                raise ValueError("pretrained_weights must name a torchvision ResNet50_Weights member") from error
        backbone = resnet50(weights=weights)
        self.conv1 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.maxpool = backbone.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4
        d4, d3, d2, d1, d0 = cfg.decoder_channels
        self.up4, self.dec4 = nn.ConvTranspose2d(2048, d4, 2, 2), _DoubleConv(d4 + 1024, d4)
        self.up3, self.dec3 = nn.ConvTranspose2d(d4, d3, 2, 2), _DoubleConv(d3 + 512, d3)
        self.up2, self.dec2 = nn.ConvTranspose2d(d3, d2, 2, 2), _DoubleConv(d2 + 256, d2)
        self.up1, self.dec1 = nn.ConvTranspose2d(d2, d1, 2, 2), _DoubleConv(d1 + 64, d1)
        self.up0, self.dec0 = nn.ConvTranspose2d(d1, d0, 2, 2), _DoubleConv(d0, d0)
        self.attention1, self.attention0 = _RootAttention(d1, cfg), _RootAttention(d0, cfg)
        self.heatmap_head = nn.Conv2d(d0, 1, 1)
        self.rsse_x0 = RootSelectiveSpectralEnhancement(64, cfg)
        self.rsse_x1 = RootSelectiveSpectralEnhancement(256, cfg)
        self.herf_d2 = HighResolutionExpandedFusion(d2, 64, cfg)
        self.herf_d1 = HighResolutionExpandedFusion(d1, 256, cfg)
        self.local_head = _LocalUncertaintyHead(d1, cfg)

    @staticmethod
    def _skip(up, decoder, value, skip):
        value = up(value)
        if value.shape[-2:] != skip.shape[-2:]:
            value = F.interpolate(value, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return decoder(torch.cat((value, skip), 1))

    def _features(self, images, enhanced):
        x0 = self.conv1(images)
        x1 = self.layer1(self.maxpool(x0))
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        d4 = self._skip(self.up4, self.dec4, x4, x3)
        d3 = self._skip(self.up3, self.dec3, d4, x2)
        if enhanced:
            x0, x1 = self.rsse_x0(x0), self.rsse_x1(x1)
        d2 = self._skip(self.up2, self.dec2, d3, x1)
        if enhanced:
            d2 = self.herf_d2(d2, x0)
        d1 = self._skip(self.up1, self.dec1, d2, x0)
        if enhanced:
            d1 = self.herf_d1(d1, x1)
        d1 = self.attention1(d1)
        d0 = self.attention0(self.dec0(self.up0(d1)))
        if d0.shape[-2:] != images.shape[-2:]:
            d0 = F.interpolate(d0, size=images.shape[-2:], mode="bilinear", align_corners=False)
        return self.heatmap_head(d0), d1

    def forward(self, images: Tensor):
        heatmap_logits, local_feature = self._features(images, enhanced=True)
        offsets, uncertainty = self.local_head(local_feature)
        return {"heatmap_logits": heatmap_logits, "offset_logits": offsets, "uncertainty_logits": uncertainty}

    def baseline_logits(self, images: Tensor) -> Tensor:

        return self._features(images, enhanced=False)[0]


def root_targets(points_xy, size_hw, cfg: LocalizationConfig):

    require_values(cfg, "gaussian_sigma", "gaussian_truncate")
    _positive("gaussian_sigma", cfg.gaussian_sigma)
    _positive("gaussian_truncate", cfg.gaussian_truncate)
    height, width = map(int, size_hw)
    _positive("target height", height)
    _positive("target width", width)
    points = torch.as_tensor(points_xy, dtype=torch.float32).reshape(-1, 2)
    if not torch.isfinite(points).all():
        raise ValueError("root coordinates must be finite")
    if len(points) and not ((points >= 0).all() and (points[:, 0] < width).all() and (points[:, 1] < height).all()):
        raise ValueError("root coordinates must lie within size_hw")
    heatmap = points.new_zeros((1, height, width))
    radius = int(round(cfg.gaussian_sigma * cfg.gaussian_truncate))
    for point in points:
        x, y = point.round().long().tolist()
        x, y = min(x, width - 1), min(y, height - 1)
        x0, x1 = max(0, x - radius), min(width, x + radius + 1)
        y0, y1 = max(0, y - radius), min(height, y + radius + 1)
        dy = torch.arange(y0, y1, device=points.device, dtype=points.dtype) - y
        dx = torch.arange(x0, x1, device=points.device, dtype=points.dtype) - x
        gaussian = torch.exp(-(dy[:, None].square() + dx[None, :].square()) / (2 * cfg.gaussian_sigma ** 2))
        heatmap[0, y0:y1, x0:x1] = torch.maximum(heatmap[0, y0:y1, x0:x1], gaussian)
    return {"heatmap": heatmap, "points": points}


def _soft_bin_targets(values, bins):
    values = values.clamp(bins[0], bins[-1])
    upper = torch.searchsorted(bins, values.contiguous()).clamp(1, len(bins) - 1)
    lower = upper - 1
    weight = (values - bins[lower]) / (bins[upper] - bins[lower])
    target = values.new_zeros((len(values), len(bins)))
    target.scatter_(1, lower[:, None], (1 - weight)[:, None])
    target.scatter_add_(1, upper[:, None], weight[:, None])
    return target


def _refinement_loss(output, target, points, cfg):
    logits, uncertainty = output["offset_logits"].float(), output["uncertainty_logits"].float()
    bins = logits.new_tensor(cfg.offset_bins)
    sample_offsets = torch.as_tensor(cfg.offset_sample_offsets, dtype=torch.long, device=logits.device)
    if sample_offsets.ndim != 2 or sample_offsets.shape[1] != 2 or not len(sample_offsets):
        raise ValueError("offset_sample_offsets must contain nonempty (dx, dy) pairs")
    if logits.shape[2] != len(bins):
        raise ValueError("configured offset bins differ from the model output")
    height, width = target.shape[-2:]
    fh, fw = logits.shape[-2:]
    scale = logits.new_tensor((width / fw, height / fh))
    offset_losses, uncertainty_losses = [], []
    for index, point_set in enumerate(points):
        point_set = torch.as_tensor(point_set, device=logits.device, dtype=logits.dtype).reshape(-1, 2)
        if not len(point_set):
            continue
        locations = (point_set / scale).round().long()[:, None] + sample_offsets[None]
        valid = ((locations[..., 0] >= 0) & (locations[..., 0] < fw) & (locations[..., 1] >= 0) & (locations[..., 1] < fh))
        repeated_points = point_set[:, None].expand(-1, len(sample_offsets), -1)[valid]
        locations = locations[valid]
        if not len(locations):
            continue
        x, y = locations.unbind(-1)
        desired = repeated_points - locations * scale
        selected = logits[index, :, :, y, x].permute(2, 0, 1)
        target_distribution = torch.stack([_soft_bin_targets(desired[:, axis], bins) for axis in range(2)], 1)
        eps = torch.finfo(selected.dtype).eps
        offset_losses.append((target_distribution * (target_distribution.clamp_min(eps).log() - selected.log_softmax(-1))).sum(-1).mean())
        positive = F.binary_cross_entropy_with_logits(uncertainty[index, 0, y, x], torch.zeros_like(x, dtype=uncertainty.dtype))
        resized_target = F.interpolate(target[index:index + 1], size=(fh, fw), mode="bilinear", align_corners=False)[0, 0]
        negative = torch.nonzero(resized_target < cfg.uncertainty_background_threshold, as_tuple=False)
        count = min(len(negative), int(round(len(locations) * cfg.uncertainty_negative_ratio)))
        if count:
            negative = negative[torch.randperm(len(negative), device=logits.device)[:count]]
            values = uncertainty[index, 0, negative[:, 0], negative[:, 1]]
            negative_loss = F.binary_cross_entropy_with_logits(values, torch.ones_like(values))
            positive = torch.stack((positive, negative_loss)).mean()
        uncertainty_losses.append(positive)
    zero = logits.sum() * 0 + uncertainty.sum() * 0
    return (torch.stack(offset_losses).mean() if offset_losses else zero,
            torch.stack(uncertainty_losses).mean() if uncertainty_losses else zero)


def detection_loss(heatmap_logits, target_heatmap, cfg: LocalizationConfig):

    require_values(cfg, "focal_alpha", "focal_gamma", "mse_fraction", "root_support_threshold",
                   "background_threshold", "hard_negative_threshold", "positive_mse_weight",
                   "hard_negative_mse_weight", "nonroot_peak_threshold", "nonroot_pool_size",
                   "nonroot_weight")
    for name in ("focal_alpha", "mse_fraction", "root_support_threshold", "background_threshold",
                 "hard_negative_threshold", "nonroot_peak_threshold"):
        if not 0 <= getattr(cfg, name) <= 1:
            raise ValueError(f"{name} must lie in [0, 1]")
    for name in ("focal_gamma", "positive_mse_weight", "hard_negative_mse_weight", "nonroot_weight"):
        if getattr(cfg, name) < 0:
            raise ValueError(f"{name} cannot be negative")
    _odd_kernel("nonroot_pool_size", cfg.nonroot_pool_size)
    prediction = heatmap_logits.float().sigmoid()
    target = target_heatmap.to(prediction)
    if target.shape != prediction.shape:
        raise ValueError("heatmap targets must match heatmap_logits")
    eps = torch.finfo(prediction.dtype).eps
    probability = prediction.clamp(eps, 1 - eps)
    core = (target > cfg.root_support_threshold).to(prediction)
    background = (target < cfg.background_threshold).to(prediction)
    hard_negative = background * (prediction > cfg.hard_negative_threshold)
    weights = 1 + cfg.positive_mse_weight * core + cfg.hard_negative_mse_weight * hard_negative
    mse = ((prediction - target).square() * weights).mean()
    focal = (-cfg.focal_alpha * (1 - probability).pow(cfg.focal_gamma) * target * probability.log()
             - (1 - cfg.focal_alpha) * probability.pow(cfg.focal_gamma) * (1 - target) * (1 - probability).log()).mean()
    local_max = F.max_pool2d(prediction, cfg.nonroot_pool_size, stride=1, padding=cfg.nonroot_pool_size // 2)
    false_peaks = ((prediction >= local_max - eps) & (prediction > cfg.nonroot_peak_threshold)).to(prediction) * background
    nonroot = (F.relu(prediction - cfg.nonroot_peak_threshold) * false_peaks).sum() / false_peaks.sum().clamp_min(1)
    detection = cfg.mse_fraction * mse + (1 - cfg.mse_fraction) * focal + cfg.nonroot_weight * nonroot
    return {"total": detection, "detection": detection, "nonroot": nonroot, "mse": mse, "focal": focal}


def localization_loss(output, batch, baseline_logits, cfg: LocalizationConfig):


    require_values(cfg, "offset_bins", "offset_sample_offsets", "uncertainty_background_threshold",
                   "uncertainty_negative_ratio", "uncertainty_weight", "refinement_weight",
                   "protection_weight", "shape_drift_weight")
    if not 0 <= cfg.uncertainty_background_threshold <= 1:
        raise ValueError("uncertainty_background_threshold must lie in [0, 1]")
    for name in ("uncertainty_negative_ratio", "uncertainty_weight", "refinement_weight", "protection_weight", "shape_drift_weight"):
        if getattr(cfg, name) < 0:
            raise ValueError(f"{name} cannot be negative")
    detection_terms = detection_loss(output["heatmap_logits"], batch["heatmap"], cfg)
    detection, nonroot = detection_terms["detection"], detection_terms["nonroot"]
    prediction = output["heatmap_logits"].float().sigmoid()
    target = batch["heatmap"].to(prediction)
    if len(batch["points"]) != prediction.shape[0]:
        raise ValueError("point sets must match the model batch")
    offset, uncertainty = _refinement_loss(output, target, batch["points"], cfg)
    refinement = offset + cfg.uncertainty_weight * uncertainty
    protection = prediction.sum() * 0
    if cfg.protection_weight > 0:
        require_values(cfg, "shape_drift_beta")
        if cfg.shape_drift_beta < 0:
            raise ValueError("shape_drift_beta cannot be negative")
        if baseline_logits is None or baseline_logits.shape != output["heatmap_logits"].shape:
            raise ValueError("positive protection_weight requires matching fixed baseline_logits")
        baseline = baseline_logits.detach().to(prediction).sigmoid()
        core = (target > cfg.root_support_threshold).to(prediction)
        background = (target < cfg.background_threshold).to(prediction)
        background_rise = (F.relu(prediction - baseline) * background).sum() / background.sum().clamp_min(1)
        root_drop = (F.relu(baseline - prediction) * core).sum() / core.sum().clamp_min(1)
        protection = background_rise + root_drop + cfg.shape_drift_weight * F.smooth_l1_loss(
            prediction, baseline, beta=cfg.shape_drift_beta)
    total = detection + cfg.refinement_weight * refinement + cfg.protection_weight * protection
    return {"total": total, "detection": detection, "nonroot": nonroot, "offset": offset,
            "uncertainty": uncertainty, "refinement": refinement, "protection": protection}


def _sps(heatmap, cfg):
    from skimage.feature import peak_local_max

    require_values(cfg, "base_peak_threshold", "base_nms_threshold", "minimum_peak_threshold",
                   "minimum_nms_threshold", "adaptive_peak_scale", "adaptive_confidence_switch",
                   "first_peak_distance", "second_peak_distance", "sps_exclude_border")
    for name in ("base_peak_threshold", "base_nms_threshold", "minimum_peak_threshold",
                 "minimum_nms_threshold", "adaptive_peak_scale", "adaptive_confidence_switch"):
        if not 0 <= getattr(cfg, name) <= 1:
            raise ValueError(f"{name} must lie in [0, 1]")
    for name in ("first_peak_distance", "second_peak_distance"):
        if not isinstance(getattr(cfg, name), int) or getattr(cfg, name) < 1:
            raise ValueError(f"{name} must be a positive integer")
    maximum = float(heatmap.max())
    adaptive = cfg.adaptive_peak_scale * maximum
    if maximum > cfg.adaptive_confidence_switch:
        peak_threshold = max(cfg.minimum_peak_threshold, min(cfg.base_peak_threshold, adaptive))
        nms_threshold = max(cfg.minimum_nms_threshold, min(cfg.base_nms_threshold, adaptive))
    else:
        peak_threshold = max(cfg.minimum_peak_threshold, adaptive)
        nms_threshold = max(cfg.minimum_nms_threshold, adaptive)
    first = peak_local_max(heatmap, min_distance=cfg.first_peak_distance,
                           threshold_abs=peak_threshold, exclude_border=cfg.sps_exclude_border)
    sparse = np.zeros_like(heatmap)
    if len(first):
        sparse[first[:, 0], first[:, 1]] = heatmap[first[:, 0], first[:, 1]]
    return peak_local_max(sparse, min_distance=cfg.second_peak_distance,
                          threshold_abs=nms_threshold, exclude_border=cfg.sps_exclude_border)


def normalize_rgb(rgb_uint8: np.ndarray, cfg: LocalizationConfig) -> Tensor:

    require_values(cfg, "normalization_mean", "normalization_std")
    if rgb_uint8.ndim != 3 or rgb_uint8.shape[2] != 3 or rgb_uint8.dtype != np.uint8:
        raise ValueError("rgb_uint8 must be an H×W×3 RGB uint8 array")
    if len(cfg.normalization_mean) != 3 or len(cfg.normalization_std) != 3 or any(value <= 0 for value in cfg.normalization_std):
        raise ValueError("normalization needs three means and three positive standard deviations")
    image = torch.as_tensor(np.ascontiguousarray(rgb_uint8.transpose(2, 0, 1))).float() / 255
    mean = image.new_tensor(cfg.normalization_mean)[:, None, None]
    std = image.new_tensor(cfg.normalization_std)[:, None, None]
    return (image - mean) / std


@torch.inference_mode()
def detect_roots(model: RSLNet, rgb_uint8: np.ndarray, cfg: LocalizationConfig, device) -> np.ndarray:

    device = torch.device(device)
    image = normalize_rgb(rgb_uint8, cfg).to(device)
    output = model.to(device).eval()(image.unsqueeze(0))
    heatmap = output["heatmap_logits"][0, 0].float().sigmoid().cpu().numpy()
    points_yx = _sps(heatmap, cfg)
    if not len(points_yx):
        return np.empty((0, 2), dtype=np.float32)
    logits = output["offset_logits"].float()
    fh, fw = logits.shape[-2:]
    height, width = heatmap.shape
    points = torch.as_tensor(points_yx[:, ::-1].copy(), device=device, dtype=logits.dtype)
    scale = points.new_tensor((width / fw, height / fh))
    positions = (points / scale).round().long()
    x, y = positions[:, 0].clamp(0, fw - 1), positions[:, 1].clamp(0, fh - 1)
    distribution = logits[0, :, :, y, x].permute(2, 0, 1).softmax(-1)
    offsets = (distribution * model.local_head.offset_bins).sum(-1)
    trust = 1 - output["uncertainty_logits"][0, 0, y, x].float().sigmoid()

    local_origins = torch.stack((x, y), dim=1).to(points) * scale
    points += trust[:, None] * (local_origins + offsets - points)
    points[:, 0].clamp_(0, width - 1)
    points[:, 1].clamp_(0, height - 1)
    return points.cpu().numpy().astype(np.float32)
