from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path, required=True, help="One image or an image directory; directories are searched recursively.")
    parser.add_argument("--root-checkpoint", type=Path, required=True)
    parser.add_argument("--prior-checkpoint", type=Path, required=True)
    parser.add_argument("--sam-checkpoint", type=Path, required=True)
    parser.add_argument("--sam-type", default="", help="Supply the SAM model variant; no variant is assumed.")
    parser.add_argument("--dataset", choices=["Long-Hair", "FDU", "HFD"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    source = args.images.expanduser().resolve()
    if source.is_file():
        images, source_root = [source], source.parent
    elif source.is_dir():
        extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
        images = sorted(path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in extensions)
        source_root = source
    else:
        parser.error(f"Image input does not exist: {source}")
    if not images:
        parser.error(f"No supported images were found in {source}")
    if not args.sam_type.strip():
        parser.error("--sam-type is blank; supply the SAM model variant")

    import numpy as np
    from PIL import Image
    from rootgr.pipeline import RootGRPipeline, save_prediction

    pipeline = RootGRPipeline(args.root_checkpoint, args.prior_checkpoint, args.sam_checkpoint,
                              sam_type=args.sam_type, device=args.device)
    output = args.output.expanduser().resolve()
    for image_path in images:
        with Image.open(image_path) as image:
            rgb = np.asarray(image.convert("RGB"))
        result = pipeline.predict(rgb, args.dataset)
        destination = output / image_path.relative_to(source_root)
        npz_path, _ = save_prediction(result, image_path, destination, args.dataset)
        print(f"{image_path.name}: {len(result['instances'])} instances -> {npz_path}", flush=True)


if __name__ == "__main__":
    main()
