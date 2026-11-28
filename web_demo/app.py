"""Serve paired B0/full and G3/full-plus-tiles predictions on one oriented image."""

import argparse
import asyncio
import io
import logging
import time
from dataclasses import replace
from pathlib import Path

from aiohttp import web
from PIL import Image, ImageOps

from sgc_rfdetr.config import CLASSES
from sgc_rfdetr.inference import predict_with_windows
from sgc_rfdetr.training import load_inference_model

STATIC = Path(__file__).resolve().parent / "static"
MAX_BYTES = 12 * 1024**2
MAX_PIXELS = 12_000_000
MAX_SIDE = 4096


def decode_image(raw):
    with Image.open(io.BytesIO(raw)) as source:
        if source.format not in {"JPEG", "PNG", "WEBP"} or getattr(source, "is_animated", False):
            raise ValueError("Hãy chọn một ảnh tĩnh JPG, PNG hoặc WebP.")
        if max(source.size) > MAX_SIDE or source.width * source.height > MAX_PIXELS:
            raise ValueError("Ảnh vượt giới hạn 12 megapixel hoặc cạnh dài 4.096 px.")
        return ImageOps.exif_transpose(source).convert("RGB")


class Comparison:
    def __init__(self, baseline, sgc, device):
        self.branches = []
        for folder, name, tile in ((baseline, "B0", 0), (sgc, "G3", 512)):
            model, cfg = load_inference_model(folder, device)
            if (cfg.name, cfg.seed, cfg.resolution, cfg.sgc.enabled) != (name, 42, 512, name == "G3"):
                raise ValueError(f"Expected {name}, seed 42, resolution 512: {folder}")
            self.branches.append((name, model, replace(cfg, amp_dtype="fp32"), tile))

    def run(self, raw):
        try:
            image = decode_image(raw)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise web.HTTPBadRequest(
                text=str(exc) if isinstance(exc, ValueError) else "Tệp ảnh bị lỗi hoặc không đọc được."
            ) from exc
        result = {"width": image.width, "height": image.height, "classes": CLASSES, "seed": 42}
        for name, model, cfg, tile in self.branches:
            start = time.perf_counter()
            boxes, views = predict_with_windows(model, cfg, image, tile)
            result[name] = {"boxes": boxes, "views": views, "ms": round((time.perf_counter() - start) * 1000)}
        return result


def build_app(comparison):
    app = web.Application(client_max_size=MAX_BYTES + 1)
    gate = asyncio.Lock()

    async def index(request):
        return web.FileResponse(STATIC / "index.html")

    async def compare(request):
        if request.content_type != "application/octet-stream":
            raise web.HTTPUnsupportedMediaType(text="Gửi nội dung nhị phân của một ảnh.")
        if request.content_length is not None and request.content_length > MAX_BYTES:
            raise web.HTTPRequestEntityTooLarge(max_size=MAX_BYTES, actual_size=request.content_length)
        if gate.locked():
            raise web.HTTPServiceUnavailable(text="GPU đang xử lý ảnh khác. Hãy thử lại sau vài giây.")
        async with gate:
            raw = await request.read()
            try:
                result = await asyncio.to_thread(comparison.run, raw)
            except web.HTTPException:
                raise
            except Exception as exc:
                logging.exception("Pair inference failed")
                raise web.HTTPInternalServerError(text="Suy luận bị gián đoạn. Hãy thử lại.") from exc
            return web.json_response(result, headers={"Cache-Control": "no-store"})

    app.router.add_get("/", index)
    app.router.add_post("/api/compare", compare)
    app.router.add_static("/static/", STATIC)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="runs/published/B0_seed42")
    parser.add_argument("--sgc", default="runs/published/G3_seed42")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7861)
    args = parser.parse_args()
    web.run_app(build_app(Comparison(args.baseline, args.sgc, args.device)), host=args.host, port=args.port)
