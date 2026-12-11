from __future__ import annotations

from dataclasses import dataclass, fields as dataclass_fields
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from .common import require_values
from .tracing import _sample, _unit


@dataclass
class MaskSelectionConfig:
    sam_confidence_weight: float | str = ""
    root_support_weight: float | str = ""
    trajectory_coverage_weight: float | str = ""
    tangent_agreement_weight: float | str = ""
    geometric_support_weight: float | str = ""
    continuity_weight: float | str = ""
    neighbor_root_penalty_weight: float | str = ""
    overlap_penalty_weight: float | str = ""
    root_support_radius: int | str = ""
    minimum_area: int | str = ""
    maximum_area_fraction: float | str = ""
    geometry_sample_limit: int | str = ""
    tangent_neighborhood_radius: float | str = ""
    tangent_minimum_samples: int | str = ""
    root_connection_radius: float | str = ""
    feedback_min_distance: float | str = ""
    feedback_min_inconsistency: float | str = ""
    feedback_point_min_distance: float | str = ""
    overlap_threshold: float | str = ""
    overlap_score_weight: float | str = ""

    def validate(self) -> None:
        require_values(self, *(field.name for field in dataclass_fields(self)))
        for name in ("minimum_area", "geometry_sample_limit", "tangent_minimum_samples"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.tangent_minimum_samples < 2:
            raise ValueError("tangent_minimum_samples must be at least two for PCA")
        if not 0 < self.maximum_area_fraction <= 1:
            raise ValueError("maximum_area_fraction must be in (0, 1]")
        for name in ("root_support_radius", "tangent_neighborhood_radius", "root_connection_radius",
                     "feedback_min_distance", "feedback_point_min_distance"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative")
        for name in ("feedback_min_inconsistency", "overlap_threshold"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")


class SAM:


    def __init__(self, checkpoint: str | Path, model_type: str = "", device: str = "cpu"):
        if not model_type:
            raise ValueError("Supply the SAM model_type; its value is not specified here")
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        from segment_anything import SamPredictor, sam_model_registry

        if model_type not in sam_model_registry:
            raise ValueError(f"Unknown SAM model_type: {model_type}")
        model = sam_model_registry[model_type](checkpoint=str(checkpoint))
        model.to(device=device).eval()
        model.requires_grad_(False)
        self.predictor = SamPredictor(model)
        self.image_shape = None

    def set_image(self, image_rgb: np.ndarray) -> None:

        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
            raise ValueError("SAM expects an H×W×3 uint8 RGB image")
        import torch

        with torch.inference_mode():
            self.predictor.set_image(np.ascontiguousarray(image_rgb))
        self.image_shape = image_rgb.shape[:2]

    def decode(self, point_coords: Sequence[Sequence[float]], point_labels: Sequence[int]):

        if self.image_shape is None:
            raise RuntimeError("Call set_image before decode")
        points = np.asarray(point_coords, dtype=np.float32).reshape(-1, 2)
        labels = np.asarray(point_labels, dtype=np.int32).reshape(-1)
        if len(points) != len(labels) or not len(points) or not np.isfinite(points).all():
            raise ValueError("Provide finite prompt points and one label per point")
        if not np.isin(labels, [0, 1]).all():
            raise ValueError("Prompt labels must be zero (negative) or one (positive)")
        import torch

        with torch.inference_mode():
            masks, scores, _ = self.predictor.predict(
                point_coords=points, point_labels=labels, multimask_output=True)
        return np.asarray(masks, dtype=bool), np.asarray(scores, dtype=float)


def _root_support(mask: np.ndarray, root: Sequence[float], radius: int) -> float:
    x, y = np.rint(root).astype(int)
    if not (0 <= x < mask.shape[1] and 0 <= y < mask.shape[0]):
        return 0.0
    x0, x1 = max(0, x - radius), min(mask.shape[1], x + radius + 1)
    y0, y1 = max(0, y - radius), min(mask.shape[0], y + radius + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    disk = (xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2
    return float(np.any(mask[y0:y1, x0:x1] & disk))


def _iou(first: np.ndarray, second: np.ndarray) -> float:
    union = np.count_nonzero(first | second)
    return float(np.count_nonzero(first & second) / union) if union else 0.0


def _trajectory_distance(shape: tuple[int, int], trajectory: Sequence[Sequence[float]]) -> np.ndarray:
    canvas = np.ones(shape, dtype=np.uint8)
    points = np.rint(np.asarray(trajectory).reshape(-1, 2)).astype(np.int32)
    if not len(points):
        return np.full(shape, np.inf)
    if len(points) == 1:
        x, y = points[0]
        if 0 <= x < shape[1] and 0 <= y < shape[0]:
            canvas[y, x] = 0
    else:
        cv2.polylines(canvas, [points.reshape(-1, 1, 2)], False, 0, thickness=1)

    return cv2.distanceTransform(canvas, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def _geometry_terms(mask: np.ndarray, prompt: dict, cfg: MaskSelectionConfig):
    skeleton = skeletonize(mask)
    yy, xx = np.nonzero(skeleton)
    if not len(xx):
        return 0.0, 0.0, 0.0
    coordinates = np.column_stack([xx, yy]).astype(float)
    tree = cKDTree(coordinates)
    indices = np.linspace(0, len(coordinates) - 1,
                          min(len(coordinates), int(cfg.geometry_sample_limit)), dtype=int)
    fields = prompt["fields"]
    support, agreements = [], []
    for index in indices:
        point = coordinates[index]
        support.append(float(_sample(fields["P"], point) * _sample(fields["C"], point)))
        neighbors = coordinates[tree.query_ball_point(point, cfg.tangent_neighborhood_radius)]
        if len(neighbors) < cfg.tangent_minimum_samples:
            continue
        centered = neighbors - neighbors.mean(axis=0)
        _, vectors = np.linalg.eigh(centered.T @ centered)
        tangent = vectors[:, -1]
        agreements.append(abs(float(np.dot(tangent, _unit(_sample(fields["t"], point))))))
    root = np.asarray(prompt["seed"])
    distances = np.linalg.norm(coordinates - root, axis=1)
    nearest = int(np.argmin(distances))
    connected = 0.0
    if distances[nearest] <= cfg.root_connection_radius:
        _, labels = cv2.connectedComponents(skeleton.astype(np.uint8), connectivity=8)
        x, y = coordinates[nearest].astype(int)
        label = labels[y, x]
        connected = float(np.count_nonzero(labels == label) / len(coordinates))
    return float(np.mean(support)), float(np.mean(agreements)) if agreements else 0.0, connected


def score_candidate(mask: np.ndarray, sam_confidence: float, prompt: dict,
                    other_roots: Sequence[Sequence[float]], existing_masks: Sequence[np.ndarray],
                    config: MaskSelectionConfig) -> dict:

    config.validate()
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != np.asarray(prompt["fields"]["P"]).shape:
        raise ValueError("Masks and predicted fields must have identical native dimensions")
    root = _root_support(mask, prompt["seed"], int(config.root_support_radius))
    path = np.asarray(prompt["trajectory"], dtype=float).reshape(-1, 2)
    mask_float = mask.astype(float)
    coverage = float(np.mean([_sample(mask_float, point) for point in path])) if len(path) else 0.0
    support, tangent, connected = _geometry_terms(mask, prompt, config)
    hits = [_root_support(mask, point, int(config.root_support_radius)) for point in other_roots]
    neighbor_penalty = float(np.mean(hits)) if hits else 0.0
    overlap = max((_iou(mask, previous) for previous in existing_masks), default=0.0)
    total = (config.sam_confidence_weight * sam_confidence + config.root_support_weight * root
             + config.trajectory_coverage_weight * coverage + config.tangent_agreement_weight * tangent
             + config.geometric_support_weight * support + config.continuity_weight * connected * coverage
             - config.neighbor_root_penalty_weight * neighbor_penalty - config.overlap_penalty_weight * overlap)
    area = int(mask.sum())
    valid = (root > 0 and config.minimum_area <= area <= config.maximum_area_fraction * mask.size)
    return {"score": float(total) if valid else -np.inf, "valid": bool(valid), "area": area,
            "sam_confidence": float(sam_confidence), "root_support": root,
            "trajectory_coverage": coverage, "tangent_agreement": tangent,
            "geometric_support": support, "root_connected_support": connected,
            "neighbor_root_penalty": neighbor_penalty, "overlap_penalty": overlap}


def _select(masks, scores, prompt, others, previous, config):
    if len(masks) != len(scores):
        raise ValueError("One confidence score is required per candidate mask")
    candidates = [(np.asarray(mask, dtype=bool), score_candidate(mask, float(score), prompt,
                                                              others, previous, config))
                  for mask, score in zip(masks, scores)]
    candidates = [candidate for candidate in candidates if candidate[1]["valid"]]
    return max(candidates, key=lambda candidate: candidate[1]["score"]) if candidates else None


def _feedback_negative(mask: np.ndarray, prompt: dict, cfg: MaskSelectionConfig):
    distance = _trajectory_distance(mask.shape, prompt["trajectory"])
    yy, xx = np.nonzero(mask & (distance >= cfg.feedback_min_distance))
    if not len(xx):
        return None
    fields = prompt["fields"]
    inconsistency = 1 - np.asarray(fields["P"])[yy, xx] * np.asarray(fields["C"])[yy, xx]
    points = np.asarray(prompt["pos_points"] + prompt["neg_points"], dtype=float).reshape(-1, 2)
    for index in np.argsort(-inconsistency):
        if inconsistency[index] < cfg.feedback_min_inconsistency:
            break
        point = np.array([xx[index], yy[index]], dtype=float)
        if np.linalg.norm(points - point, axis=1).min() >= cfg.feedback_point_min_distance:
            return point.tolist()
    return None


def resolve_overlaps(instances: list[dict], config: MaskSelectionConfig) -> list[dict]:

    config.validate()
    if len(instances) < 2:
        return instances
    original = [np.asarray(instance["mask"], dtype=bool) for instance in instances]
    contested = np.zeros_like(original[0])
    for first in range(len(instances)):
        for second in range(first + 1, len(instances)):
            intersection = original[first] & original[second]
            if intersection.any() and _iou(original[first], original[second]) >= config.overlap_threshold:
                contested |= intersection
    if not contested.any():
        return instances
    yy, xx = np.nonzero(contested)
    costs = np.full((len(instances), len(xx)), np.inf, dtype=float)
    for index, instance in enumerate(instances):
        distance = _trajectory_distance(original[0].shape, instance["trajectory"])
        costs[index] = np.where(original[index][yy, xx],
                                distance[yy, xx] - config.overlap_score_weight * instance["score"], np.inf)
    owners = np.argmin(costs, axis=0)
    for index, instance in enumerate(instances):
        instance["mask"] = original[index].copy()
        instance["mask"][yy, xx] &= owners == index
    return [instance for instance in instances
            if instance["mask"].sum() >= config.minimum_area
            and _root_support(instance["mask"], instance["seed"], int(config.root_support_radius)) > 0]


def reconstruct(image_rgb: np.ndarray, prompts: Sequence[dict], segmenter: SAM,
                config: MaskSelectionConfig) -> list[dict]:

    config.validate()
    if not prompts:
        return []
    segmenter.set_image(image_rgb)
    roots = [prompt["seed"] for prompt in prompts]
    instances = []
    for index, prompt in enumerate(prompts):
        others = roots[:index] + roots[index + 1:]
        positives, negatives = list(prompt["pos_points"]), list(prompt["neg_points"])
        points = positives + negatives
        labels = [1] * len(positives) + [0] * len(negatives)
        previous = [instance["mask"] for instance in instances]
        selected = _select(*segmenter.decode(points, labels), prompt, others, previous, config)
        if selected is None:
            continue
        mask, values = selected
        negative = _feedback_negative(mask, prompt, config)
        if negative is not None:
            corrected = _select(*segmenter.decode(points + [negative], labels + [0]),
                                prompt, others, previous, config)
            if corrected is not None and corrected[1]["score"] > values["score"]:
                mask, values = corrected
                negatives.append(negative)
        instances.append({"mask": mask, "score": values["score"], "selection": values,
                          "seed": prompt["seed"], "trajectory": prompt["trajectory"],
                          "pos_points": positives, "neg_points": negatives})
    return resolve_overlaps(instances, config)
