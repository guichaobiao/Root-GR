from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import distance_transform_edt, label
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
import torch

from .common import require_values


@dataclass
class GeometryTargetConfig:
    p_sigma: float | str = ""
    tangent_radius: float | str = ""
    tangent_min_points: int | str = ""
    coherence_radius: float | str = ""
    coherence_min_points: int | str = ""


@dataclass
class RootEncodingConfig:
    sigma: float | str = ""
    amplitude: float | str = ""


@dataclass
class ReliabilityConfig:
    min_valid_area: float | str = ""
    foreign_root_penalty: float | str = ""
    missing_root_factor: float | str = ""


def _root(root_xy, shape):
    root = np.asarray(root_xy, dtype=np.float64)
    if root.shape != (2,) or not np.isfinite(root).all():
        raise ValueError("root_xy must be a finite (x, y) coordinate")
    if not (0 <= root[0] < shape[1] and 0 <= root[1] < shape[0]):
        raise ValueError("root_xy lies outside the image")
    return root


def root_conditioned_input(rgb_uint8, root_xy, cfg: RootEncodingConfig):

    require_values(cfg, "sigma", "amplitude")
    if cfg.sigma <= 0 or cfg.amplitude <= 0:
        raise ValueError("Root encoding sigma and amplitude must be positive")
    image = np.asarray(rgb_uint8)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("rgb_uint8 must be a HxWx3 uint8 array")
    x, y = _root(root_xy, image.shape)
    yy, xx = np.indices(image.shape[:2], dtype=np.float32)
    encoding = cfg.amplitude * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * cfg.sigma ** 2))
    rgb = image.astype(np.float32) / np.iinfo(np.uint8).max
    return torch.from_numpy(np.concatenate((rgb, encoding[..., None]), axis=2).transpose(2, 0, 1).copy()).float()


def _pca(points):
    centered = points - points.mean(axis=0, keepdims=True)
    eigenvalues, eigenvectors = np.linalg.eigh(centered.T @ centered / len(points))
    eps = np.finfo(np.float64).eps
    coherence = (eigenvalues[-1] - eigenvalues[0]) / max(eigenvalues.sum(), eps)
    return eigenvectors[:, -1], float(np.clip(coherence, 0, 1))


def build_geometry_targets(mask, root_xy, cfg: GeometryTargetConfig) -> dict:


    require_values(cfg, *cfg.__dataclass_fields__)
    if min(cfg.p_sigma, cfg.tangent_radius, cfg.coherence_radius) <= 0:
        raise ValueError("Geometry sigma and PCA radii must be positive")
    if min(cfg.tangent_min_points, cfg.coherence_min_points) < 2:
        raise ValueError("PCA requires at least two skeleton points")
    binary = np.asarray(mask) > 0
    if binary.ndim != 2 or not binary.any():
        raise ValueError("Geometry targets require a nonempty 2-D pseudo mask")
    root = _root(root_xy, binary.shape)
    skeleton = skeletonize(binary)
    if not skeleton.any():
        raise ValueError("Pseudo mask has no skeleton")
    distance, nearest = distance_transform_edt(~skeleton, return_indices=True)
    radius = distance_transform_edt(binary)
    radius /= max(radius.max(), np.finfo(np.float64).eps)
    coords_yx = np.argwhere(skeleton)
    coords_xy = coords_yx[:, ::-1].astype(np.float64)
    tree = cKDTree(coords_xy)
    tangent_skeleton = np.zeros((*binary.shape, 2), dtype=np.float32)
    coherence_skeleton = np.zeros(binary.shape, dtype=np.float32)
    root_distance = np.linalg.norm(coords_xy - root, axis=1)
    for index, ((y, x), xy) in enumerate(zip(coords_yx, coords_xy)):
        tangent_neighbors = tree.query_ball_point(xy, cfg.tangent_radius)
        coherence_neighbors = tree.query_ball_point(xy, cfg.coherence_radius)
        if len(tangent_neighbors) >= cfg.tangent_min_points:
            vector, _ = _pca(coords_xy[tangent_neighbors])

            gradient = ((root_distance[tangent_neighbors] - root_distance[index])[:, None] * (coords_xy[tangent_neighbors] - xy)).sum(axis=0)
            if np.dot(vector, gradient) < 0:
                vector = -vector
            tangent_skeleton[y, x] = vector
        if len(coherence_neighbors) >= cfg.coherence_min_points:
            _, coherence_skeleton[y, x] = _pca(coords_xy[coherence_neighbors])
    tangent = tangent_skeleton[tuple(nearest)] * binary[..., None]
    coherence = coherence_skeleton[tuple(nearest)] * binary
    feasibility = binary * np.exp(-(distance ** 2) / (2 * cfg.p_sigma ** 2))
    consistency = feasibility * coherence
    return {
        "P_gt": feasibility.astype(np.float32), "R_gt": radius.astype(np.float32),
        "t_gt": tangent.astype(np.float32), "c_gt": consistency.astype(np.float32),
        "coh_gt": coherence.astype(np.float32), "prox_gt": feasibility.astype(np.float32),
        "skel_gt": skeleton.astype(np.float32), "mask": binary.astype(np.float32),
    }


def reliability(meta, mask, root_xy, skeleton, cfg: ReliabilityConfig) -> float:


    require_values(cfg, *cfg.__dataclass_fields__)
    if cfg.min_valid_area <= 0 or cfg.foreign_root_penalty < 0 or not 0 <= cfg.missing_root_factor <= 1:
        raise ValueError("Invalid reliability area, penalty or root-support factor")
    score, contamination = float(meta["sam_score"]), float(meta["covered_neg"])
    if not np.isfinite([score, contamination]).all() or contamination < 0:
        raise ValueError("SAM confidence must be finite; covered_neg must be nonnegative")


    score = float(np.clip(score, 0, 1))
    binary = np.asarray(mask) > 0
    structure = np.asarray(skeleton) > 0
    if binary.ndim != 2 or structure.shape != binary.shape:
        raise ValueError("Mask and skeleton must be aligned 2-D arrays")
    x, y = _root(root_xy, binary.shape)
    x, y = min(int(round(x)), binary.shape[1] - 1), min(int(round(y)), binary.shape[0] - 1)
    if not binary.any() or not structure.any():
        return 0.0
    components, _ = label(structure, structure=np.ones((3, 3), dtype=np.uint8))
    component_sizes = np.bincount(components.ravel())[1:]
    connectedness = component_sizes.max() / structure.sum()
    own_root = 1.0 if binary[y, x] else cfg.missing_root_factor
    area = min(1.0, binary.sum() / cfg.min_valid_area)
    return float(np.clip(score * math.exp(-cfg.foreign_root_penalty * contamination) * area * connectedness * own_root, 0, 1))
