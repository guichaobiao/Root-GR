from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .common import load_checkpoint, model_state, require_values, restored_config
from .localization import LocalizationConfig, RSLNet, detect_roots
from .prior import PriorConfig, PriorNet
from .sam import MaskSelectionConfig, SAM, reconstruct
from .supervision import RootEncodingConfig, root_conditioned_input
from .tracing import TraceConfig, build_prompts


class RootGRPipeline:


    def __init__(self, root_checkpoint, prior_checkpoint, sam_checkpoint,
                 sam_type: str = "", device: str = "cpu",
                 trace_config: TraceConfig | None = None,
                 selection_config: MaskSelectionConfig | None = None):
        self.trace_config = trace_config if trace_config is not None else TraceConfig()
        self.selection_config = selection_config if selection_config is not None else MaskSelectionConfig()
        self.trace_config.validate()
        self.selection_config.validate()
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        root_state = load_checkpoint(root_checkpoint)
        prior_state = load_checkpoint(prior_checkpoint)
        self.localization_config = restored_config(LocalizationConfig, root_state, "localization_config")
        self.prior_config = restored_config(PriorConfig, prior_state, "prior_config")
        self.encoding_config = restored_config(RootEncodingConfig, prior_state, "encoding_config")
        require_values(self.encoding_config)
        self.root_model = RSLNet(self.localization_config, pretrained=False)
        self.root_model.load_state_dict(model_state(root_state), strict=True)
        self.root_model.to(self.device).eval().requires_grad_(False)
        self.prior_model = PriorNet(self.prior_config)
        self.prior_model.load_state_dict(model_state(prior_state), strict=True)
        self.prior_model.to(self.device).eval().requires_grad_(False)
        self.segmenter = SAM(sam_checkpoint, model_type=sam_type, device=str(self.device))

    @torch.inference_mode()
    def predict(self, image_rgb: np.ndarray, dataset: str) -> dict:

        if dataset not in {"Long-Hair", "FDU", "HFD"}:
            raise ValueError("dataset must be Long-Hair, FDU, or HFD")
        image_rgb = np.asarray(image_rgb)
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
            raise ValueError("Expected an H×W×3 uint8 RGB image")
        source_size = image_rgb.shape[:2]
        if min(source_size) < 1:
            raise ValueError("Input images must have positive height and width")
        if dataset == "Long-Hair":
            processing_rgb = cv2.resize(image_rgb, (1280, 960), interpolation=cv2.INTER_LINEAR)
        else:
            processing_rgb = np.ascontiguousarray(image_rgb)
        processing_size = processing_rgb.shape[:2]
        roots = np.asarray(detect_roots(self.root_model, processing_rgb,
                                       self.localization_config, self.device), dtype=float).reshape(-1, 2)
        prompts = []
        for index, root in enumerate(roots):
            inputs = root_conditioned_input(processing_rgb, root, self.encoding_config)
            output = self.prior_model(inputs.unsqueeze(0).to(self.device))
            fields = {name: output[name][0, 0].float().cpu().numpy() for name in ("P", "R", "C")}
            fields["t"] = output["t"][0].permute(1, 2, 0).float().cpu().numpy()
            fields["orientation_distribution"] = output["orientation_distribution"][0].float().cpu().numpy()
            fields["orientation_entropy"] = output["orientation_entropy"][0, 0].float().cpu().numpy()
            prompt = build_prompts(fields, root, np.delete(roots, index, axis=0), self.trace_config)


            for name in ("R", "orientation_distribution", "orientation_entropy"):
                fields.pop(name)
            prompts.append(prompt)
            del output, inputs
        instances = reconstruct(processing_rgb, prompts, self.segmenter, self.selection_config)
        scale = np.asarray([source_size[1] / processing_size[1], source_size[0] / processing_size[0]])
        restored = []
        for instance in instances:
            record = dict(instance)
            mask = np.asarray(instance["mask"], dtype=bool)
            if mask.shape != processing_size:
                raise ValueError("Reconstructed masks must match the processing image")
            record["mask"] = (cv2.resize(mask.astype(np.uint8), (source_size[1], source_size[0]),
                                         interpolation=cv2.INTER_NEAREST) > 0
                              if source_size != processing_size else mask.copy())
            for name in ("seed", "trajectory", "pos_points", "neg_points"):
                points = np.asarray(instance[name], dtype=float).reshape(-1, 2) * scale
                record[name] = points[0].tolist() if name == "seed" else points.tolist()
            restored.append(record)
        return {"instances": restored, "detected_roots": roots * scale,
                "source_size": source_size, "processing_size": processing_size}


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def save_prediction(result: dict, source_path, output_base, dataset: str) -> tuple[Path, Path]:


    base = Path(output_base)
    base.parent.mkdir(parents=True, exist_ok=True)
    npz_path, json_path = Path(str(base) + ".npz"), Path(str(base) + ".json")
    instances = result["instances"]
    height, width = result["source_size"]
    masks = (np.stack([instance["mask"] for instance in instances]).astype(bool)
             if instances else np.empty((0, height, width), dtype=bool))
    if masks.shape[1:] != (height, width):
        raise ValueError("Masks must use source-image dimensions before saving")
    scores = np.asarray([instance["score"] for instance in instances], dtype=np.float32)
    roots = np.asarray([instance["seed"] for instance in instances], dtype=np.float32).reshape(-1, 2)
    detected = np.asarray(result["detected_roots"], dtype=np.float32).reshape(-1, 2)
    metadata = {"source_image": str(source_path), "dataset": dataset,
                "source_size_hw": list(result["source_size"]),
                "processing_size_hw": list(result["processing_size"]),
                "coordinates": "source-image (x, y)", "detected_roots": detected.tolist(),
                "instances": [{key: _json_value(value) for key, value in instance.items() if key != "mask"}
                              for instance in instances]}
    serialized = json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False)
    np.savez_compressed(npz_path, masks=masks, scores=scores, roots=roots,
                        detected_roots=detected, source_size=np.asarray(result["source_size"], dtype=np.int64),
                        processing_size=np.asarray(result["processing_size"], dtype=np.int64))
    json_path.write_text(serialized + "\n", encoding="utf-8")
    return npz_path, json_path
