from __future__ import annotations

from dataclasses import dataclass, fields as dataclass_fields
from typing import Mapping, Sequence

import numpy as np

from .common import require_values


@dataclass
class TraceConfig:
    entropy_threshold: float | str = ""
    probability_gap_threshold: float | str = ""
    consistency_threshold: float | str = ""
    feasible_threshold: float | str = ""
    step_size: float | str = ""
    max_steps: int | str = ""
    max_turn_degrees: float | str = ""
    minimum_path_length: float | str = ""
    direction_smoothing: float | str = ""
    recenter_radius: int | str = ""
    recenter_sigma: float | str = ""
    minimum_step_progress: float | str = ""
    low_confidence_threshold: float | str = ""
    stop_patience: int | str = ""
    loop_distance: float | str = ""
    loop_history_skip: int | str = ""
    orientation_weight: float | str = ""
    feasible_weight: float | str = ""
    consistency_weight: float | str = ""
    alignment_weight: float | str = ""
    curvature_weight: float | str = ""
    neighbor_root_weight: float | str = ""
    neighbor_root_radius: float | str = ""
    positive_count: int | str = ""
    positive_confidence_threshold: float | str = ""
    positive_min_distance: float | str = ""
    negative_count: int | str = ""
    negative_min_distance: float | str = ""
    negative_radius: float | str = ""

    def validate(self) -> None:
        require_values(self, *(field.name for field in dataclass_fields(self)))
        for name in ("max_steps", "stop_patience", "loop_history_skip", "positive_count"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        for name in ("step_size", "recenter_sigma", "neighbor_root_radius"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.recenter_radius < 0 or self.negative_count < 0:
            raise ValueError("Point counts and recenter radius cannot be negative")
        if not 0 <= self.direction_smoothing <= 1:
            raise ValueError("direction_smoothing must be in [0, 1]")
        if not 0 < self.max_turn_degrees <= 180:
            raise ValueError("max_turn_degrees must be in (0, 180]")
        for name in ("minimum_path_length", "minimum_step_progress", "loop_distance",
                     "positive_min_distance", "negative_min_distance", "negative_radius"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative")


def _unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    norm = np.linalg.norm(vector)
    return vector / norm if norm > np.finfo(float).eps else np.zeros_like(vector)


def _inside(point: np.ndarray, shape: tuple[int, int]) -> bool:
    return 0 <= point[0] <= shape[1] - 1 and 0 <= point[1] <= shape[0] - 1


def _sample(field: np.ndarray, point: Sequence[float]):

    height, width = field.shape[:2]
    x, y = np.clip(point, [0, 0], [width - 1, height - 1])
    x0, y0 = int(x), int(y)
    x1, y1 = min(x0 + 1, width - 1), min(y0 + 1, height - 1)
    wx, wy = x - x0, y - y0
    return ((1 - wy) * ((1 - wx) * field[y0, x0] + wx * field[y0, x1])
            + wy * ((1 - wx) * field[y1, x0] + wx * field[y1, x1]))


def _length(path: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def _directions(fields: Mapping[str, np.ndarray], point: np.ndarray,
                previous: np.ndarray, cfg: TraceConfig):
    probabilities = _sample(np.moveaxis(fields["orientation_distribution"], 0, -1), point)
    order = np.argsort(-probabilities)[:2]
    gap = probabilities[order[0]] - probabilities[order[1]]
    ambiguous = (float(_sample(fields["orientation_entropy"], point)) > cfg.entropy_threshold
                 or gap < cfg.probability_gap_threshold
                 or float(_sample(fields["C"], point)) < cfg.consistency_threshold)
    if ambiguous:

        angles = np.pi * (order + 0.5) / len(probabilities)
        directions = [(np.array([np.cos(angle), np.sin(angle)]), float(probabilities[index]))
                      for index, angle in zip(order, angles)]
    else:

        tangent = _unit(_sample(fields["t"], point))
        angle = np.arctan2(tangent[1], tangent[0]) % np.pi
        tangent_bin = min(int(angle * len(probabilities) / np.pi), len(probabilities) - 1)
        directions = [(tangent, float(probabilities[tangent_bin]))]
    oriented = []
    for direction, probability in directions:
        if np.dot(direction, previous) < 0:
            direction = -direction
        oriented.append((direction, probability))
    return oriented, ambiguous


def _recenter(fields: Mapping[str, np.ndarray], point: np.ndarray,
              direction: np.ndarray, cfg: TraceConfig) -> np.ndarray:
    normal = np.array([-direction[1], direction[0]])
    best, best_score = point, -np.inf
    for offset in range(-int(cfg.recenter_radius), int(cfg.recenter_radius) + 1):
        candidate = point + offset * normal
        if not _inside(candidate, fields["P"].shape):
            continue
        support = float(_sample(fields["P"], candidate) * _sample(fields["C"], candidate))
        score = support * np.exp(-0.5 * (offset / cfg.recenter_sigma) ** 2)
        if score > best_score:
            best, best_score = candidate, score
    return best


@dataclass
class _State:
    path: list[np.ndarray]
    direction: np.ndarray
    confidence: list[float]
    score: float
    low_confidence_steps: int = 0
    ambiguous: bool = False


def _advance(state: _State, fields: Mapping[str, np.ndarray], others: np.ndarray,
             cfg: TraceConfig) -> list[_State]:
    point = state.path[-1]
    if float(_sample(fields["P"], point)) < cfg.feasible_threshold:
        return []
    directions, ambiguous = _directions(fields, point, state.direction, cfg)
    proposals = []
    for direction, probability in directions:
        direction = _unit(cfg.direction_smoothing * state.direction
                          + (1 - cfg.direction_smoothing) * direction)
        alignment = float(np.clip(np.dot(direction, state.direction), -1, 1))
        if alignment < np.cos(np.deg2rad(cfg.max_turn_degrees)):
            continue
        candidate = _recenter(fields, point + cfg.step_size * direction, direction, cfg)
        if not _inside(candidate, fields["P"].shape):
            continue
        progress = np.linalg.norm(candidate - point)
        if progress <= np.finfo(float).eps or progress < cfg.minimum_step_progress:
            continue
        old_path = state.path[:-int(cfg.loop_history_skip)]
        if old_path and np.min(np.linalg.norm(np.asarray(old_path) - candidate, axis=1)) < cfg.loop_distance:
            continue
        feasible = float(_sample(fields["P"], candidate))
        consistency = float(_sample(fields["C"], candidate))
        if feasible < cfg.feasible_threshold:
            continue
        neighbor_penalty = 0.0
        if len(others):
            distance = float(np.linalg.norm(others - candidate, axis=1).min())
            neighbor_penalty = max(0.0, 1 - distance / cfg.neighbor_root_radius)
        curvature = 1 - alignment
        increment = (cfg.orientation_weight * np.log(max(probability, np.finfo(float).tiny))
                     + cfg.feasible_weight * feasible + cfg.consistency_weight * consistency
                     + cfg.alignment_weight * alignment - cfg.curvature_weight * curvature
                     - cfg.neighbor_root_weight * neighbor_penalty)
        confidence = feasible * consistency * probability * max(0.0, alignment)
        low_steps = state.low_confidence_steps + 1 if confidence < cfg.low_confidence_threshold else 0
        if low_steps < cfg.stop_patience:
            proposals.append(_State(state.path + [candidate], direction,
                                    state.confidence + [confidence], state.score + float(increment),
                                    low_steps, ambiguous))
    return proposals


def trace(fields: Mapping[str, np.ndarray], root_xy: Sequence[float],
          other_roots: Sequence[Sequence[float]], config: TraceConfig) -> dict:

    config.validate()
    shape = np.asarray(fields["P"]).shape
    if len(shape) != 2 or np.asarray(fields["C"]).shape != shape:
        raise ValueError("P and C must have the same H×W shape")
    if np.asarray(fields["t"]).shape != (*shape, 2):
        raise ValueError("t must have shape H×W×2")
    distribution = np.asarray(fields["orientation_distribution"])
    if distribution.ndim != 3 or distribution.shape[1:] != shape or distribution.shape[0] < 2:
        raise ValueError("orientation_distribution must have shape K×H×W with K >= 2")
    if np.asarray(fields["orientation_entropy"]).shape != shape:
        raise ValueError("orientation_entropy must have shape H×W")
    root = np.asarray(root_xy, dtype=float)
    if root.shape != (2,) or not np.isfinite(root).all() or not _inside(root, shape):
        raise ValueError("root_xy must be a finite (x, y) point within the field")
    others = np.asarray(other_roots, dtype=float).reshape(-1, 2)
    if not np.isfinite(others).all():
        raise ValueError("other_roots must be finite")
    initial = _unit(_sample(fields["t"], root))
    if not np.any(initial):
        probabilities = _sample(np.moveaxis(distribution, 0, -1), root)
        angle = np.pi * (int(np.argmax(probabilities)) + 0.5) / len(probabilities)
        initial = np.array([np.cos(angle), np.sin(angle)])
    completed, rejected = [], []
    for sign in (1, -1):
        beam = [_State([root], sign * initial, [1.0], 0.0)]
        for _ in range(int(config.max_steps)):
            proposals = []
            for state in beam:
                advanced = _advance(state, fields, others, config)
                if advanced:
                    proposals.extend(advanced)
                else:
                    completed.append(state)
            if not proposals:
                beam = []
                break
            proposals.sort(key=lambda state: state.score, reverse=True)
            width = 2 if any(state.ambiguous for state in proposals) else 1
            rejected.extend(state.path[-1] for state in proposals[width:])
            beam = proposals[:width]
        completed.extend(beam)
    usable = [state for state in completed if len(state.path) > 1
              and _length(np.asarray(state.path)) >= config.minimum_path_length]


    best = max(usable or completed, key=lambda state: state.score)
    return {"path": np.asarray(best.path), "confidence": np.asarray(best.confidence),
            "score": best.score, "rejected_points": np.asarray(rejected).reshape(-1, 2)}


def build_prompts(fields: Mapping[str, np.ndarray], root_xy: Sequence[float],
                  other_roots: Sequence[Sequence[float]], config: TraceConfig) -> dict:

    result = trace(fields, root_xy, other_roots, config)
    root = np.asarray(root_xy, dtype=float)
    path, confidence = result["path"], result["confidence"]
    if _length(path) < config.minimum_path_length:
        path, confidence = root[None], np.zeros(1)
    positives = [root]
    eligible = [index for index in range(1, len(path))
                if confidence[index] >= config.positive_confidence_threshold]

    while eligible and len(positives) < int(config.positive_count):
        distances = np.asarray([np.linalg.norm(np.asarray(positives) - path[index], axis=1).min()
                                for index in eligible])
        chosen = int(np.argmax(distances))
        if distances[chosen] < config.positive_min_distance:
            break
        positives.append(path[eligible.pop(chosen)])
    roots = np.asarray(other_roots, dtype=float).reshape(-1, 2)
    rejected = [point for point in result["rejected_points"]
                if np.linalg.norm(path - point, axis=1).min() >= config.negative_min_distance]
    candidates = np.concatenate([roots, np.asarray(rejected).reshape(-1, 2)], axis=0)
    candidates = sorted(candidates, key=lambda point: np.linalg.norm(point - root))
    negatives = []
    for point in candidates:
        if len(negatives) >= int(config.negative_count):
            break
        if np.linalg.norm(point - root) > config.negative_radius:
            continue
        separation = np.min(np.linalg.norm(np.asarray(positives + negatives) - point, axis=1))
        if separation <= np.finfo(float).eps or separation < config.negative_min_distance:
            continue
        negatives.append(point)
    return {"seed": root.tolist(), "trajectory": path.tolist(),
            "trajectory_confidence": confidence.tolist(), "trajectory_score": result["score"],
            "pos_points": [point.tolist() for point in positives],
            "neg_points": [point.tolist() for point in negatives], "fields": fields}
