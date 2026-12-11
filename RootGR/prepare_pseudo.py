from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path


@dataclass
class PseudoConfig:
    negative_radius: float | str = ""
    maximum_negatives: int | str = ""
    minimum_area: int | str = ""
    maximum_area_fraction: float | str = ""
    maximum_competing_roots: int | str = ""
    minimum_sam_confidence: float | str = ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sam-checkpoint", type=Path, required=True)
    parser.add_argument("--sam-type", default="", help="Fill the unreported SAM variant.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    import numpy as np
    from PIL import Image
    from rootgr.common import require_values
    from rootgr.data import read_manifest, read_rgb, resize_image_points
    from rootgr.sam import SAM
    from rootgr.supervision import (GeometryTargetConfig, ReliabilityConfig,
                                    build_geometry_targets, reliability)

    cfg, geometry_cfg, quality_cfg = PseudoConfig(), GeometryTargetConfig(), ReliabilityConfig()
    for config in (cfg, geometry_cfg, quality_cfg):
        require_values(config)
    if (cfg.negative_radius < 0 or cfg.maximum_negatives < 0 or cfg.minimum_area < 1 or
            cfg.maximum_competing_roots < 0 or not 0 < cfg.maximum_area_fraction <= 1 or
            not 0 <= cfg.minimum_sam_confidence <= 1):
        raise ValueError("Invalid pseudo-mask screening parameters.")
    _, records = read_manifest(args.manifest, training=True)
    segmenter = SAM(args.sam_checkpoint, args.sam_type, args.device)
    output = args.output.resolve()
    for folder in ("masks", "geometry"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    instances = []
    for image_index, record in enumerate(records):
        rgb, roots = resize_image_points(read_rgb(record["image"]), record["points"], (960, 1280))
        segmenter.set_image(rgb)
        for index, root in enumerate(roots):
            distances = np.linalg.norm(roots - root, axis=1)
            candidates = np.flatnonzero((distances <= cfg.negative_radius) & (np.arange(len(roots)) != index))
            neighbors = candidates[np.argsort(distances[candidates])[:cfg.maximum_negatives]]
            negatives = roots[neighbors]
            masks, scores = segmenter.decode([root.tolist(), *negatives.tolist()],
                                             [1, *([0] * len(negatives))])
            valid = []
            for mask, score in zip(masks, scores):
                area = int(mask.sum())
                x, y = np.clip(np.rint(root).astype(int), [0, 0], [mask.shape[1] - 1, mask.shape[0] - 1])
                other_roots = np.delete(roots, index, axis=0)
                points = np.rint(other_roots).astype(int)
                points = np.clip(points, [0, 0], [mask.shape[1] - 1, mask.shape[0] - 1])
                contamination = int(mask[points[:, 1], points[:, 0]].sum()) if len(points) else 0
                if (mask[y, x] and cfg.minimum_area <= area <= cfg.maximum_area_fraction * mask.size
                        and contamination <= cfg.maximum_competing_roots
                        and score >= cfg.minimum_sam_confidence):
                    valid.append((float(score), contamination, mask))
            if not valid:
                continue
            score, contamination, mask = max(valid, key=lambda candidate: candidate[0])
            fields = build_geometry_targets(mask, root, geometry_cfg)
            meta = {"sam_score": score, "covered_neg": contamination}
            quality = reliability(meta, mask, root, fields["skel_gt"], quality_cfg)
            stem = f"{image_index:06d}_{index:04d}"
            mask_path, cache_path = Path("masks") / f"{stem}.png", Path("geometry") / f"{stem}.npz"
            Image.fromarray(mask.astype(np.uint8) * 255).save(output / mask_path)
            np.savez_compressed(output / cache_path, **fields)
            instances.append({"image": os.path.relpath(record["image"], output),
                              "root": record["points"][index],
                              "negative_points": [record["points"][i] for i in neighbors],
                              "mask": str(mask_path), "geometry": str(cache_path),
                              "quality": quality, "metadata": meta})
        print(f"Processed image {image_index + 1}/{len(records)}; retained {len(instances)} instances", flush=True)
    if not instances:
        raise ValueError("No valid pseudo instances survived screening.")
    (output / "manifest.json").write_text(json.dumps({"dataset": "Long-Hair",
        "target_source": "frozen_sam_root_points", "records": instances}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
