import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", choices=["Long-Hair", "FDU", "HFD"], required=True)
    args = parser.parse_args()
    from PIL import Image
    records = []
    seen = set()
    for path in sorted(args.annotations.glob("*.json")):
        with path.open(encoding="utf-8") as handle:
            annotation = json.load(handle)
        image_name = Path(annotation.get("imagePath", "")).name
        if not image_name:
            raise ValueError(f"Missing imagePath in {path}")
        image = (args.images / image_name).resolve()
        if image in seen:
            raise ValueError(f"Duplicate annotation for {image}")
        seen.add(image)
        with Image.open(image) as source:
            width, height = source.size
        points = []
        for shape in annotation.get("shapes", []):
            if shape.get("shape_type", shape.get("shapeType")) != "point":
                continue
            x, y = map(float, shape["points"][0])
            if not (0 <= x < width and 0 <= y < height):
                raise ValueError(f"Root outside image in {path}")
            points.append([x, y])
        records.append({"image": os.path.relpath(image, args.output.resolve().parent),
                        "points": points})
    if not records:
        raise ValueError("No point-annotation files found.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"dataset": args.dataset, "records": records}, indent=2),
                           encoding="utf-8")
    print(f"Saved {len(records)} images to {args.output}")


if __name__ == "__main__":
    main()
