"""Run whole-image or tiled RF-DETR inference and export an overlay and COCO boxes."""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

from PIL import Image, ImageDraw

from sgc_rfdetr.inference import predict_image
from sgc_rfdetr.io import write_json
from sgc_rfdetr.refinement import merge_tiles, tile_windows
from sgc_rfdetr.training import load_inference_model
from sgc_rfdetr.config import CLASSES


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tile", type=int, default=0, help="Window size in pixels. Zero uses the full image.")
    parser.add_argument("--threshold", type=float, default=0.3)
    args = parser.parse_args()
    if args.tile < 0 or not 0 <= args.threshold <= 1:
        parser.error("Use a nonnegative window size and a threshold between 0 and 1.")

    model, config = load_inference_model(args.run, args.device)
    config = replace(config, amp_dtype="fp32")
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    records = predict_image(model, config, image)
    if args.tile:
        for x1, y1, x2, y2 in tile_windows(image.width, image.height, args.tile):
            if (x1, y1, x2, y2) == (0, 0, *image.size):
                continue
            for record in predict_image(model, config, image.crop((x1, y1, x2, y2))):
                record["bbox"][0] += x1
                record["bbox"][1] += y1
                records.append(record)
        records = merge_tiles(records, 0, image.width, image.height)

    overlay = ImageDraw.Draw(image)
    for record in records:
        if record["score"] < args.threshold:
            continue
        x, y, w, h = record["bbox"]
        overlay.rectangle((x, y, x + w, y + h), outline="#00efad", width=2)
        label = CLASSES[record["category_id"] - 1]
        overlay.text((x, max(0, y - 13)), f'{label} {record["score"]:.2f}', fill="#00efad", stroke_width=1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    write_json(args.output.with_suffix(".json"), {
        "image": args.image.name, "tile": args.tile, "display_threshold": args.threshold,
        "predictions": records,
    })


if __name__ == "__main__":
    main()
