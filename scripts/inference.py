"""Model loading and inference.

Imported only by infer_worker.py, so every byte the models allocate lives in
that process and is returned to the OS when it is restarted.
"""
from __future__ import annotations

import base64
import io

from PIL import Image

import config

MAX_INFER_SIDE = int(getattr(config, "MAX_INFER_SIDE", 1920))
SAM_GRID_N = 8
SAM_MIN_AREA = 0.0005
SAM_DEDUPE_IOU = 0.5

_MEMORY_HINTS = (
    "insufficient memory", "outofmemory", "out of memory", "not enough memory",
    "bad allocation", "bad_alloc", "unable to allocate", "failed to allocate",
    "defaultcpuallocator", "paging file is too small",
)

_models: dict = {}


def is_memory_error(e: BaseException) -> bool:
    text = f"{type(e).__name__}: {e}".lower()
    return isinstance(e, MemoryError) or any(h in text for h in _MEMORY_HINTS)


def load_model(task: str, spec: dict):
    """Load once per process. task is "detect" or "click"."""
    key = f"{task}:{spec['path']}"
    if key not in _models:
        from ultralytics import FastSAM, SAM, YOLO

        kind, path = spec["kind"], spec["path"]
        print(f"Loading {path}...", flush=True)
        if kind == "fastsam":
            model = FastSAM(path)
        elif kind == "sam":
            model = SAM(path)
        else:
            model = YOLO(path)
            found = getattr(model, "task", None)
            if task == "detect" and found is not None and found != "segment":
                raise ValueError(f"{spec['file']} is a '{found}' model, not a segmentation model.")
        _models[key] = model
    return _models[key]


def remap_class(old_class_id: int):
    """Same logic as scripts/02_generate_labels.py -- keep them in sync."""
    if config.FORCE_CLASS_ID is not None:
        return config.FORCE_CLASS_ID
    if config.CLASS_MAP:
        return config.CLASS_MAP.get(old_class_id)
    return old_class_id


def results_to_objects(results) -> list[dict]:
    """Convert Ultralytics masks to normalized polygon objects for the editor."""
    objects = []
    result = results[0] if results else None
    if result is None or result.masks is None:
        return objects
    has_boxes = result.boxes is not None and result.boxes.cls is not None
    for i, polygon in enumerate(result.masks.xyn):
        if has_boxes and i < len(result.boxes.cls):
            old_id = int(result.boxes.cls[i].item())
        else:
            old_id = 0
        new_id = remap_class(old_id)
        if new_id is None:
            continue
        pts = polygon.tolist()
        if len(pts) < 3:
            continue
        objects.append({"classId": new_id, "points": pts})
    return objects


def _poly_area(pts: list) -> float:
    """Shoelace area in normalized image coords (0–1)."""
    if len(pts) < 3:
        return 0.0
    area = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area += float(x1) * float(y2) - float(x2) * float(y1)
    return abs(area) * 0.5


def _poly_bbox(pts: list) -> tuple[float, float, float, float]:
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _filter_tiny_polygons(objects: list[dict], min_area: float = SAM_MIN_AREA) -> list[dict]:
    return [o for o in objects if _poly_area(o.get("points") or []) >= min_area]


def _dedupe_polygon_objects(objects: list[dict], iou_thresh: float = SAM_DEDUPE_IOU) -> list[dict]:
    """Keep larger polygons when bounding-box IoU exceeds the threshold."""
    ranked = sorted(
        objects,
        key=lambda o: _poly_area(o.get("points") or []),
        reverse=True,
    )
    kept: list[dict] = []
    kept_boxes: list[tuple[float, float, float, float]] = []
    for obj in ranked:
        pts = obj.get("points") or []
        if len(pts) < 3:
            continue
        box = _poly_bbox(pts)
        if any(_bbox_iou(box, kb) > iou_thresh for kb in kept_boxes):
            continue
        kept.append(obj)
        kept_boxes.append(box)
    return kept


def run_detect_predict(kind: str, model, img, conf: float):
    """Full-image inference for Auto-Detect (no click prompt)."""
    if kind == "fastsam":
        return model(img, conf=conf, verbose=False)
    return model.predict(img, conf=conf, verbose=False)


def _sam_grid_points(w: float, h: float, n: int = SAM_GRID_N) -> list[tuple[float, float]]:
    """Inset n×n grid of pixel coordinates across the image."""
    points = []
    for j in range(n):
        for i in range(n):
            px = w * (i + 0.5) / n
            py = h * (j + 0.5) / n
            points.append((px, py))
    return points


def run_sam_grid_detect(model, img, conf: float) -> list[dict]:
    """Full-image Auto-Detect for MobileSAM/SAM via an 8×8 positive-point grid."""
    import numpy as np

    source = np.asarray(img)
    h, w = int(source.shape[0]), int(source.shape[1])
    grid = _sam_grid_points(float(w), float(h))

    objects: list[dict] = []
    # Try one batched call with independent single-point prompts.
    try:
        pts = [[[float(x), float(y)]] for x, y in grid]
        labs = [[1] for _ in grid]
        results = model.predict(source, points=pts, labels=labs, verbose=False)
        objects = results_to_objects(results)
    except Exception as e:
        if is_memory_error(e):
            raise
        objects = []

    # MobileSAM often treats multi-point prompts as one object — fall back to
    # one click per grid cell so each fruit can become its own mask.
    if len(objects) < 2:
        objects = []
        for px, py in grid:
            try:
                results = run_click_predict("sam", model, img, px, py, conf)
            except Exception as e:
                if is_memory_error(e):
                    raise
                continue
            objects.extend(results_to_objects(results))

    return _dedupe_polygon_objects(_filter_tiny_polygons(objects))


def _has_mask(results) -> bool:
    result = results[0] if results else None
    return result is not None and result.masks is not None and len(result.masks) > 0


def run_click_predict(kind: str, model, img, px: float, py: float, conf: float):
    """Point-prompt inference. MobileSAM/SAM want a flat [x, y] for one click."""
    if kind == "fastsam":
        return model(img, points=[[px, py]], labels=[1], conf=conf, verbose=False)

    import numpy as np

    source = np.asarray(img)
    x, y = float(px), float(py)
    attempts = (
        {"points": [x, y], "labels": [1]},
        {"points": [[x, y]], "labels": [1]},
        {"points": [[[x, y]]], "labels": [[1]]},
    )
    last = None
    last_err = None
    for kwargs in attempts:
        try:
            last = model.predict(source, verbose=False, **kwargs)
        except Exception as e:
            if is_memory_error(e):
                raise
            last_err = e
            continue
        if _has_mask(last):
            return last
    if last is not None:
        return last
    if last_err is not None:
        raise last_err
    return last


def decode_image(img_b64: str) -> Image.Image:
    if "," in img_b64[:60]:
        img_b64 = img_b64.split(",", 1)[1]
    img = Image.open(io.BytesIO(base64.b64decode(img_b64)))
    if max(img.size) > MAX_INFER_SIDE:
        # draft() lets the JPEG decoder shrink while decoding (much less RAM).
        try:
            img.draft("RGB", (MAX_INFER_SIDE, MAX_INFER_SIDE))
        except Exception:
            pass
        img.thumbnail((MAX_INFER_SIDE, MAX_INFER_SIDE), Image.Resampling.BILINEAR)
    return img.convert("RGB")


def detect(spec: dict, image: str, conf: float) -> dict:
    model = load_model("detect", spec)
    img = _decode(image)
    if spec["kind"] == "sam":
        return {"objects": run_sam_grid_detect(model, img, conf)}
    return {"objects": results_to_objects(run_detect_predict(spec["kind"], model, img, conf))}


def segment(spec: dict, image: str, x: float, y: float, conf: float) -> dict:
    model = load_model("click", spec)
    img = _decode(image)
    w, h = img.size
    results = run_click_predict(spec["kind"], model, img, x * w, y * h, conf)
    result = results[0] if results else None
    if result is None or result.masks is None or len(result.masks) == 0:
        return {"points": []}
    return {"points": result.masks.xyn[0].tolist()}


def _decode(image: str) -> Image.Image:
    try:
        return decode_image(image)
    except MemoryError:
        raise
    except Exception as e:
        raise ValueError(f"could not decode image: {e}") from e
