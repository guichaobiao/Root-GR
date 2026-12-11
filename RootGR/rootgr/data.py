from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from .common import require_values


@dataclass
class AugmentationConfig:

    horizontal_flip_probability: float | str = ""
    vertical_flip_probability: float | str = ""
    brightness_probability: float | str = ""
    brightness_factor_range: tuple[float, float] | str = ""

    def validate(self):
        require_values(self)
        for name in ("horizontal_flip_probability", "vertical_flip_probability",
                     "brightness_probability"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must lie in [0, 1].")
        low, high = self.brightness_factor_range
        if not 0 < low <= high:
            raise ValueError("brightness_factor_range must be positive and ordered.")


def read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def read_manifest(path, training=False, pseudo=False):
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("records"), list):
        raise ValueError("Expected a manifest object with dataset and records fields.")
    if training and manifest.get("dataset") != "Long-Hair":
        raise ValueError("The paper trains on Long-Hair only; supply a Long-Hair manifest.")
    if pseudo and manifest.get("target_source") != "frozen_sam_root_points":
        raise ValueError("PriorNet requires point-derived SAM pseudo targets.")
    records = []
    for record in manifest["records"]:
        item = dict(record)
        for key in ("image", "mask", "geometry"):
            if key in item:
                item[key] = (path.parent / item[key]).resolve()
                if not item[key].is_file():
                    raise FileNotFoundError(item[key])
        if "image" not in item:
            raise ValueError("Each record needs an image path.")
        records.append(item)
    if not records:
        raise ValueError(f"Empty manifest: {path}")
    return manifest, records


def assert_disjoint(train_records, validation_records):
    train = {str(record["image"]) for record in train_records}
    validation = {str(record["image"]) for record in validation_records}
    if train & validation:
        raise ValueError("Training and validation share source images; split by image.")


def resize_image_points(rgb, points, size_hw):
    height, width = rgb.shape[:2]
    target_h, target_w = size_hw
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(points) and (not np.isfinite(points).all() or
                       (points < 0).any() or
                       (points[:, 0] >= width).any() or
                       (points[:, 1] >= height).any()):
        raise ValueError("Root coordinates must lie inside their source image.")
    points = points * np.asarray([target_w / width, target_h / height], np.float32)
    points[:, 0] = np.clip(points[:, 0], 0, target_w - 1)
    points[:, 1] = np.clip(points[:, 1], 0, target_h - 1)
    return cv2.resize(rgb, (target_w, target_h)), points


def augment(rgb, points, cfg, fields=None):

    cfg.validate()
    rgb = rgb.copy()
    points = np.asarray(points, np.float32).reshape(-1, 2).copy()
    fields = {} if fields is None else {k: v.copy() for k, v in fields.items()}
    for axis, probability in ((1, cfg.horizontal_flip_probability),
                              (0, cfg.vertical_flip_probability)):
        if np.random.random() >= probability:
            continue
        rgb = np.flip(rgb, axis).copy()
        coordinate = 0 if axis == 1 else 1
        points[:, coordinate] = rgb.shape[axis] - 1 - points[:, coordinate]
        for key in fields:
            fields[key] = np.flip(fields[key], axis).copy()
        if "t_gt" in fields:
            fields["t_gt"][..., coordinate] *= -1
    if np.random.random() < cfg.brightness_probability:
        factor = np.random.uniform(*cfg.brightness_factor_range)
        rgb = np.clip(rgb.astype(np.float32) * factor, 0, 255).astype(np.uint8)
    return rgb, points, fields


class RootDataset(Dataset):
    def __init__(self, manifest, localization_config, augmentation=None):
        _, self.records = read_manifest(manifest, training=True)
        self.config = localization_config
        self.augmentation = augmentation
        if augmentation is not None:
            augmentation.validate()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        from .localization import normalize_rgb, root_targets
        record = self.records[index]
        rgb, points = resize_image_points(read_rgb(record["image"]),
                                          record["points"], (960, 1280))
        if self.augmentation is not None:
            rgb, points, _ = augment(rgb, points, self.augmentation)
        target = root_targets(points, rgb.shape[:2], self.config)
        return {"image": normalize_rgb(rgb, self.config), **target}


class PseudoDataset(Dataset):
    def __init__(self, manifest, encoding_config, augmentation=None):
        _, self.records = read_manifest(manifest, training=True, pseudo=True)
        self.encoding = encoding_config
        self.augmentation = augmentation
        if augmentation is not None:
            augmentation.validate()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        from .supervision import root_conditioned_input
        record = self.records[index]
        rgb = read_rgb(record["image"])
        negatives = np.asarray(record["negative_points"], np.float32).reshape(-1, 2)
        points = np.concatenate([np.asarray(record["root"], np.float32)[None], negatives])
        rgb, points = resize_image_points(rgb, points, (960, 1280))
        with np.load(record["geometry"], allow_pickle=False) as cache:
            fields = {key: cache[key].astype(np.float32) for key in cache.files}
        required = {"P_gt", "R_gt", "t_gt", "c_gt", "coh_gt", "prox_gt", "skel_gt", "mask"}
        if not required.issubset(fields) or any(v.shape[:2] != rgb.shape[:2] for v in fields.values()):
            raise ValueError("Geometry cache is incomplete or has the wrong image size.")
        if self.augmentation is not None:
            rgb, points, fields = augment(rgb, points, self.augmentation, fields)
        result = {key: torch.from_numpy(np.ascontiguousarray(value.transpose(2, 0, 1)
                  if value.ndim == 3 else value[None])) for key, value in fields.items()}
        result.update(inp=root_conditioned_input(rgb, points[0], self.encoding),
                      neg_pts=torch.from_numpy(points[1:].copy()),
                      pseudo_quality=torch.tensor(record["quality"], dtype=torch.float32))
        return result


def collate(batch):
    variable = {"points", "neg_pts"}
    return {key: [sample[key] for sample in batch] if key in variable else
            torch.stack([sample[key] for sample in batch]) for key in batch[0]}
