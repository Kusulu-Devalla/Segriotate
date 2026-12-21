"""
Local inference + UI server for Segri-Labs.

1. /          -- home (Annotate or Train)
2. /annotate  -- the label editor (HTML)
3. /train     -- YOLO training UI
4. /detect    -- Auto-Detect full-image seg (YOLO-seg, FastSAM, or MobileSAM grid)
5. /segment   -- click-to-segment fallback (.pt or .engine: FastSAM, MobileSAM, …)
6. /label     -- read/write YOLO .txt files in labels/
7. /project/label-stats -- mask/image counts per class in the labels folder
8. /project/split-dataset -- copy train/val/test (+ CSV) from the open folders
9. /project/train/* -- start/stop/poll training jobs
10. /media     -- serve images from the chosen images folder

Usage (browser):
    python scripts/segment_server.py
    then open http://127.0.0.1:8765

Usage (desktop):
    python desktop_app.py
"""

import base64
import gc
import io
import json
import os
import sys
import threading
import time
import uuid
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[0]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_HERE))
import config  # noqa: E402

_TRAIN_DIR = config.PROJECT_ROOT / "labs" / "train"
if str(_TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAIN_DIR))
from flask import Flask, abort, jsonify, request, send_from_directory  # noqa: E402
from flask_cors import CORS  # noqa: E402
from PIL import Image  # noqa: E402

from ensure_models import ensure_models  # noqa: E402
from build_engines import ensure_engines  # noqa: E402
from split_yolo_dataset import split_dataset  # noqa: E402
from last_dataset import load_last_dataset, save_last_dataset  # noqa: E402
from dataset_utils import inspect_dataset_root, validate_dataset  # noqa: E402
from schemas import DatasetConfig, TrainConfig  # noqa: E402
from job_manager import job_manager  # noqa: E402
from model_registry import detect_devices, list_model_groups  # noqa: E402
from app_paths import default_runs_dir  # noqa: E402
import presets as train_presets  # noqa: E402

PORT = getattr(config, "SERVER_PORT", 8765)
PT_DIR = config.PROJECT_ROOT / "models" / "dot-pt"
ENGINE_DIR = config.PROJECT_ROOT / "models" / "dot-engine"
CLICK_FORMATS = ("pt", "engine")
DEFAULT_CLICK_FORMAT = "pt"
CLICK_SKIP_STEMS = {"segmentation"}  # Auto-Detect YOLO, not a click model
CLICK_LABELS = getattr(config, "CLICK_MODEL_LABELS", {
    "segmentation": "YOLO-seg",
    "FastSAM-s": "FastSAM",
    "FastSAM-x": "FastSAM-x",
    "mobile_sam": "MobileSAM",
})
TOOLS_DIR = config.PROJECT_ROOT / "tools"
VENDOR_DIR = TOOLS_DIR / "vendor"
ICON_PNG = (
    config.PROJECT_ROOT
    / "Segriotate.app"
    / "Contents"
    / "Resources"
    / "segriotate_icon_1024.png"
)
ICON_ICO = config.PROJECT_ROOT / "Segriotate.ico"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
LABEL_SIDECAR_STEMS = {"class_profile", "classes"}
CLASS_PROFILES_PATH = getattr(
    config, "CLASS_PROFILES_PATH", config.PROJECT_ROOT / "class_profiles.json"
)

app = Flask(__name__)
CORS(
    app,
    resources={r"/*": {
        "origins": "*",
        "methods": ["GET", "POST", "PUT", "OPTIONS"],
        "allow_headers": ["Content-Type"],
    }},
)


@app.after_request
def add_cors_headers(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return resp

PT_DIR.mkdir(parents=True, exist_ok=True)
ENGINE_DIR.mkdir(parents=True, exist_ok=True)

_boot = {
    "ready": False,
    "fatal": None,
    "message": "Launching app. Please wait",
}
_boot_started = False
_click_models: dict = {}
_click_lock = threading.Lock()
_detect_models: dict = {}
_detect_lock = threading.Lock()

# One inference at a time. Flask runs every request in its own thread, and the
# editor aborts the HTTP request when you move to another image -- but an abort
# only drops the connection, the server thread keeps computing. Without this
# lock, paging quickly stacked up several full-size decodes and several
# concurrent predict() calls on the same (non-thread-safe) model, which is
# what ran the machine out of memory after a few hundred images.
_infer_lock = threading.Lock()
_detect_ticket = 0
_detect_ticket_lock = threading.Lock()
_infer_count = 0

# Longest image side sent to a model. Masks come back normalised (0-1), so
# shrinking never changes the polygons -- it only cuts RAM and decode time.
MAX_INFER_SIDE = int(getattr(config, "MAX_INFER_SIDE", 1920))


class Superseded(Exception):
    """A newer Auto-Detect request arrived while this one waited its turn."""


def _next_detect_ticket() -> int:
    global _detect_ticket
    with _detect_ticket_lock:
        _detect_ticket += 1
        return _detect_ticket


def _is_latest_detect(ticket: int) -> bool:
    with _detect_ticket_lock:
        return ticket == _detect_ticket


def _release_memory(force: bool = False) -> None:
    """Hand memory back after inference. Call while holding _infer_lock."""
    global _infer_count
    _infer_count += 1
    if not force and _infer_count % 5:
        return
    gc.collect()
    torch = sys.modules.get("torch")  # only if ultralytics already imported it
    if torch is None:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    try:
        mps = getattr(torch, "mps", None)
        if mps is not None and torch.backends.mps.is_available():
            mps.empty_cache()
    except Exception:
        pass

_images_dir: Path | None = None
_labels_dir: Path | None = None


def get_images_dir() -> Path | None:
    """Only the folder the user picked — never a project default."""
    return _images_dir


def _set_boot_message(msg: str) -> None:
    _boot["message"] = msg
    print(msg, flush=True)


def _boot_models() -> None:
    try:
        _set_boot_message("Launching app. Please wait")
        ensure_models(_set_boot_message)
        ensure_engines(_set_boot_message)
        _set_boot_message("Ready")
        _boot["ready"] = True
        print(
            "Auto-Detect and click-to-segment models load on first use "
            "from models/dot-pt or models/dot-engine.\n",
            flush=True,
        )
    except Exception as e:
        _boot["fatal"] = str(e)
        _set_boot_message(f"Failed to start: {e}")


def start_boot_thread() -> None:
    global _boot_started
    if _boot_started:
        return
    _boot_started = True
    threading.Thread(target=_boot_models, daemon=True, name="segriotate-boot").start()


start_boot_thread()


def paired_labels_dir(images_folder: Path) -> Path:
    """Pair an image folder with workspace/labels/<name>_labels (or an older labels/ folder)."""
    name = images_folder.name.strip() or "images"
    if name in {".", ".."}:
        name = "images"
    candidates = [
        config.LABELS_ROOT / f"{name}_labels",
        config.LABELS_ROOT / f"{name}-labels",
        config.LEGACY_LABELS_ROOT / f"{name}_labels",
        config.LEGACY_LABELS_ROOT / f"{name}-labels",
    ]
    for path in candidates:
        resolved = path.resolve()
        if resolved.is_dir():
            return resolved
    return (config.LABELS_ROOT / f"{name}_labels").resolve()


def set_images_dir(path: str | Path) -> Path:
    global _images_dir
    folder = Path(path).expanduser().resolve()
    if not folder.is_dir():
        raise ValueError(f"not a directory: {folder}")
    _images_dir = folder
    set_labels_dir(paired_labels_dir(folder))
    return folder


def get_labels_dir() -> Path | None:
    """Folder the user picked for YOLO .txt files, if any."""
    return _labels_dir


def set_labels_dir(path: str | Path) -> Path:
    """Set the labels output folder, creating it (and parents) if needed."""
    global _labels_dir
    folder = Path(path).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if not folder.is_dir():
        raise ValueError(f"not a directory: {folder}")
    _labels_dir = folder
    return folder


def effective_labels_dir() -> Path:
    return _labels_dir if _labels_dir is not None else config.LABEL_DIR


def list_image_files() -> list[dict]:
    folder = get_images_dir()
    if folder is None or not folder.exists():
        return []
    files = []
    for p in sorted(folder.iterdir(), key=lambda x: x.name.lower()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            files.append({"name": p.name, "stem": p.stem})
    return files


_stat_cache: dict[str, tuple[int, int, dict[int, int], set[int]]] = {}


def _count_yolo_file(path: Path) -> tuple[dict[int, int], set[int]]:
    """Return (masks_per_class, class ids present) for one YOLO .txt.

    Cached by (mtime, size): the editor asks for folder stats after every
    save, and re-reading every label file each time gets slow as the folder
    grows.
    """
    try:
        st = path.stat()
    except OSError:
        return {}, set()
    key = str(path)
    hit = _stat_cache.get(key)
    if hit and hit[0] == st.st_mtime_ns and hit[1] == st.st_size:
        return dict(hit[2]), set(hit[3])
    masks, present = _parse_yolo_file(path)
    _stat_cache[key] = (st.st_mtime_ns, st.st_size, masks, present)
    return dict(masks), set(present)


def _parse_yolo_file(path: Path) -> tuple[dict[int, int], set[int]]:
    masks: dict[int, int] = {}
    present: set[int] = set()
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return masks, present
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        token = line.split(None, 1)[0]
        try:
            cid = int(float(token))
        except ValueError:
            continue
        if cid < 0:
            continue
        masks[cid] = masks.get(cid, 0) + 1
        present.add(cid)
    return masks, present


def label_stats() -> dict:
    """Mask and image counts per class for the open image folder's labels."""
    folder = get_labels_dir()
    stems = [item["stem"] for item in list_image_files()]
    if not stems and folder is not None and folder.is_dir():
        stems = sorted(
            p.stem for p in folder.glob("*.txt") if p.stem not in LABEL_SIDECAR_STEMS
        )
    masks: dict[int, int] = {}
    images: dict[int, int] = {}
    labelled = 0
    if folder is not None and folder.is_dir():
        for stem in stems:
            path = folder / f"{stem}.txt"
            if not path.is_file():
                continue
            file_masks, present = _count_yolo_file(path)
            if not present:
                continue
            labelled += 1
            for cid, n in file_masks.items():
                masks[cid] = masks.get(cid, 0) + n
            for cid in present:
                images[cid] = images.get(cid, 0) + 1
    return {
        "ok": True,
        "masks": {str(k): v for k, v in sorted(masks.items())},
        "images": {str(k): v for k, v in sorted(images.items())},
        "images_total": len(stems),
        "images_labelled": labelled,
    }


def empty_class_profiles() -> dict:
    return {"version": 1, "active": "", "profiles": {}}


def read_class_profiles() -> dict:
    """Load class_profiles.json, treating anything unreadable as 'no profiles'."""
    try:
        data = json.loads(CLASS_PROFILES_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return empty_class_profiles()
    if not isinstance(data, dict) or not isinstance(data.get("profiles"), dict):
        return empty_class_profiles()
    return data


def write_class_profiles(data: dict) -> None:
    """Write via a temp file so an interrupted save cannot truncate the profiles."""
    payload = json.dumps(data, indent=2) + "\n"

    def _atomic(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, path)

    _atomic(CLASS_PROFILES_PATH)
    # Keep the old project-root copy in sync so git/backups still see it.
    _atomic(config.LEGACY_CLASS_PROFILES_PATH)


def clean_class_profile(value) -> dict | None:
    """Normalise one profile, or None if it has no usable class list."""
    if not isinstance(value, dict) or not isinstance(value.get("classes"), list):
        return None
    names = [str(c) for c in value["classes"]]
    raw_groups = value.get("classGroup")
    groups = raw_groups if isinstance(raw_groups, list) else []
    raw_order = value.get("groupOrder")
    order = [str(g) for g in raw_order if g] if isinstance(raw_order, list) else []
    return {
        "classes": names,
        "classGroup": [
            str(groups[i]) if i < len(groups) and groups[i] else "Custom"
            for i in range(len(names))
        ],
        "groupOrder": order,
    }


def write_label_sidecars(profile_name: str, class_names: list[str]) -> Path:
    """Write class_profile.txt and classes.txt into the current labels folder."""
    folder = get_labels_dir()
    if folder is None:
        raise ValueError("no labels folder selected")
    name = str(profile_name or "").strip()
    if not name:
        raise ValueError("profile name is empty")
    names = [str(c).replace("\n", " ").replace("\r", "") for c in class_names]
    (folder / "class_profile.txt").write_text(name + "\n", encoding="utf-8")
    classes_body = "".join(f"{c}\n" for c in names)
    (folder / "classes.txt").write_text(classes_body, encoding="utf-8")
    return folder


def remap_class(old_class_id: int):
    """Same logic as scripts/02_generate_labels.py -- keep them in sync."""
    if config.FORCE_CLASS_ID is not None:
        return config.FORCE_CLASS_ID
    if config.CLASS_MAP:
        return config.CLASS_MAP.get(old_class_id)
    return old_class_id


def click_format_dir(fmt: str) -> Path:
    if fmt == "pt":
        return PT_DIR
    if fmt == "engine":
        return ENGINE_DIR
    raise ValueError(f"unknown click format: {fmt}")


def click_kind(stem: str) -> str:
    s = stem.lower().replace("-", "_")
    if s.startswith("fastsam"):
        return "fastsam"
    if "sam" in s:
        return "sam"
    return "yolo"


def click_label(stem: str) -> str:
    return CLICK_LABELS.get(stem, stem)


def list_click_models(fmt: str) -> list[dict]:
    folder = click_format_dir(fmt)
    suffix = f".{fmt}"
    items = []
    if not folder.is_dir():
        return items
    for p in sorted(folder.iterdir(), key=lambda x: x.name.lower()):
        if not p.is_file() or p.suffix.lower() != suffix:
            continue
        if p.stem in CLICK_SKIP_STEMS:
            continue
        items.append({
            "id": p.stem,
            "label": click_label(p.stem),
            "file": p.name,
            "kind": click_kind(p.stem),
        })
    return items


def get_click_model(fmt: str, stem: str):
    """Lazy-load a click model from models/dot-pt or models/dot-engine."""
    fmt = str(fmt or DEFAULT_CLICK_FORMAT).strip().lower()
    stem = Path(str(stem or "")).name
    if fmt not in CLICK_FORMATS:
        raise ValueError(f"unknown click format: {fmt}")
    if not stem or stem in {".", ".."} or stem in CLICK_SKIP_STEMS:
        raise ValueError("unknown click model")
    path = (click_format_dir(fmt) / f"{stem}.{fmt}").resolve()
    folder = click_format_dir(fmt).resolve()
    if path.parent != folder:
        raise ValueError("invalid click model path")
    if not path.is_file():
        raise ValueError(f"model not found: {path}")
    kind = click_kind(stem)
    cache_key = f"{fmt}:{stem}"
    spec = {"file": path.name, "kind": kind, "label": click_label(stem), "path": path}
    with _click_lock:
        if cache_key not in _click_models:
            print(f"Loading {path} for click-fallback...")
            from ultralytics import FastSAM, SAM, YOLO

            path_str = str(path)
            if kind == "fastsam":
                _click_models[cache_key] = FastSAM(path_str)
            elif kind == "sam":
                _click_models[cache_key] = SAM(path_str)
            else:
                _click_models[cache_key] = YOLO(path_str)
            print(f"{spec['label']} ({fmt}) loaded.")
        return cache_key, _click_models[cache_key], spec


DETECT_KINDS = {"yolo", "fastsam", "sam"}
SAM_GRID_N = 8
SAM_MIN_AREA = 0.0005
SAM_DEDUPE_IOU = 0.5


def list_detect_models(fmt: str) -> list[dict]:
    """YOLO-seg, FastSAM, and SAM/MobileSAM weights for full-image Auto-Detect."""
    folder = click_format_dir(fmt)
    suffix = f".{fmt}"
    items = []
    if not folder.is_dir():
        return items
    for p in sorted(folder.iterdir(), key=lambda x: x.name.lower()):
        if not p.is_file() or p.suffix.lower() != suffix:
            continue
        kind = click_kind(p.stem)
        if kind not in DETECT_KINDS:
            continue
        items.append({
            "id": p.stem,
            "label": click_label(p.stem),
            "file": p.name,
            "kind": kind,
        })
    return items


def get_detect_model(fmt: str, stem: str):
    """Lazy-load an Auto-Detect model from models/dot-pt or models/dot-engine."""
    fmt = str(fmt or DEFAULT_CLICK_FORMAT).strip().lower()
    stem = Path(str(stem or "")).name
    if fmt not in CLICK_FORMATS:
        raise ValueError(f"unknown detect format: {fmt}")
    if not stem or stem in {".", ".."}:
        raise ValueError("unknown detect model")
    kind = click_kind(stem)
    if kind not in DETECT_KINDS:
        raise ValueError(f"{stem} is not a full-image Auto-Detect model")
    path = (click_format_dir(fmt) / f"{stem}.{fmt}").resolve()
    folder = click_format_dir(fmt).resolve()
    if path.parent != folder:
        raise ValueError("invalid detect model path")
    if not path.is_file():
        raise ValueError(f"model not found: {path}")
    cache_key = f"{fmt}:{stem}"
    spec = {"file": path.name, "kind": kind, "label": click_label(stem), "path": path}
    with _detect_lock:
        if cache_key not in _detect_models:
            print(f"Loading {path} for Auto-Detect...")
            from ultralytics import FastSAM, SAM, YOLO

            path_str = str(path)
            if kind == "fastsam":
                _detect_models[cache_key] = FastSAM(path_str)
            elif kind == "sam":
                _detect_models[cache_key] = SAM(path_str)
            else:
                model = YOLO(path_str)
                task = getattr(model, "task", None)
                if task is not None and task != "segment":
                    raise ValueError(
                        f"{path.name} is a '{task}' model, not a segmentation model."
                    )
                _detect_models[cache_key] = model
            print(f"{spec['label']} ({fmt}) loaded for Auto-Detect.")
        return cache_key, _detect_models[cache_key], spec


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
    except Exception:
        objects = []

    # MobileSAM often treats multi-point prompts as one object — fall back to
    # one click per grid cell so each fruit can become its own mask.
    if len(objects) < 2:
        objects = []
        for px, py in grid:
            try:
                results = run_click_predict("sam", model, img, px, py, conf)
            except Exception:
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


def label_file(stem: str) -> Path:
    """Resolve a YOLO .txt path inside the chosen labels folder, rejecting path traversal."""
    stem = Path(str(stem)).name
    if not stem or stem in {".", ".."}:
        raise ValueError("invalid label stem")
    folder = effective_labels_dir()
    folder.mkdir(parents=True, exist_ok=True)
    path = (folder / f"{stem}.txt").resolve()
    if path.parent != folder.resolve():
        raise ValueError("invalid label stem")
    return path


def _atomic_write_text(path: Path, text: str) -> None:
    """Write via a unique temp file, then swap it in.

    On Windows os.replace() raises PermissionError when Defender, the search
    indexer or a backup tool has the destination open for a moment -- that
    happens now and then over hundreds of saves, so retry briefly.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        last: OSError | None = None
        for attempt in range(8):
            try:
                os.replace(tmp, path)
                return
            except PermissionError as e:
                last = e
                time.sleep(0.05 * (attempt + 1))
        assert last is not None
        raise last
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


@app.route("/health")
def health():
    return jsonify({
        "status": "ok" if not _boot["fatal"] else "error",
        "app": "segriotate",
        "ready": bool(_boot["ready"]),
        "message": _boot["message"],
        "error": _boot["fatal"],
        "detect_models_pt": list_detect_models("pt"),
        "detect_models_engine": list_detect_models("engine"),
        "detect_models_loaded": sorted(_detect_models),
        "click_models_pt": list_click_models("pt"),
        "click_models_engine": list_click_models("engine"),
        "click_models_loaded": sorted(_click_models),
        "label_dir": str(effective_labels_dir()),
        "labels_dir_set": get_labels_dir() is not None,
        "images_dir": str(get_images_dir()) if get_images_dir() else None,
    })


@app.route("/click-models")
def click_models():
    """List click-to-segment weights in models/dot-pt and models/dot-engine."""
    return jsonify({
        "formats": list(CLICK_FORMATS),
        "pt": list_click_models("pt"),
        "engine": list_click_models("engine"),
        "dirs": {"pt": str(PT_DIR), "engine": str(ENGINE_DIR)},
    })


@app.route("/detect-models")
def detect_models():
    """List full-image Auto-Detect weights (YOLO-seg + FastSAM + MobileSAM/SAM)."""
    return jsonify({
        "formats": list(CLICK_FORMATS),
        "pt": list_detect_models("pt"),
        "engine": list_detect_models("engine"),
        "dirs": {"pt": str(PT_DIR), "engine": str(ENGINE_DIR)},
    })


@app.route("/")
def index():
    if not _boot["ready"]:
        return send_from_directory(TOOLS_DIR, "launching.html")
    return send_from_directory(TOOLS_DIR, "home.html")


@app.route("/annotate")
def annotate():
    if not _boot["ready"]:
        return send_from_directory(TOOLS_DIR, "launching.html")
    return send_from_directory(TOOLS_DIR, "label_editor.html")


@app.route("/train")
def train_page():
    return send_from_directory(TOOLS_DIR, "trainer.html")


@app.route("/labs.css")
def labs_css():
    return send_from_directory(TOOLS_DIR, "labs.css")


@app.route("/icon.png")
def app_icon_png():
    return send_from_directory(ICON_PNG.parent, ICON_PNG.name)


@app.route("/favicon.ico")
def favicon():
    if ICON_ICO.is_file():
        return send_from_directory(ICON_ICO.parent, ICON_ICO.name)
    return send_from_directory(ICON_PNG.parent, ICON_PNG.name)


@app.route("/vendor/<path:filename>")
def vendor(filename):
    return send_from_directory(VENDOR_DIR, filename)


@app.route("/project/images")
def project_images():
    folder = get_images_dir()
    return jsonify({
        "dir": str(folder) if folder else None,
        "files": list_image_files(),
    })


@app.route("/project/images-dir", methods=["POST"])
def project_images_dir():
    data = request.get_json(force=True, silent=True) or {}
    try:
        folder = set_images_dir(data.get("path", ""))
    except (TypeError, ValueError) as e:
        return jsonify({"error": str(e)}), 400
    labels = get_labels_dir()
    return jsonify({
        "ok": True,
        "dir": str(folder),
        "files": list_image_files(),
        "labels_dir": str(labels) if labels else None,
    })


@app.route("/project/labels-dir", methods=["GET", "POST"])
def project_labels_dir():
    if request.method == "GET":
        folder = get_labels_dir()
        return jsonify({
            "dir": str(folder) if folder else None,
            "effective": str(effective_labels_dir()),
        })
    data = request.get_json(force=True, silent=True) or {}
    try:
        folder = set_labels_dir(data.get("path", ""))
    except (TypeError, ValueError, OSError) as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"ok": True, "dir": str(folder)})


@app.route("/project/class-profiles", methods=["GET", "POST", "PUT", "OPTIONS"])
def project_class_profiles():
    """Named class lists the editor's left panel saves and reloads."""
    if request.method == "OPTIONS":
        return ("", 204)
    if request.method == "GET":
        return jsonify({"path": str(CLASS_PROFILES_PATH), **read_class_profiles()})

    payload = request.get_json(force=True, silent=True) or {}
    incoming = payload.get("profiles")
    if not isinstance(incoming, dict):
        return jsonify({"error": "profiles must be an object"}), 400
    profiles = {}
    for name, value in incoming.items():
        label = str(name).strip()
        cleaned = clean_class_profile(value)
        if label and cleaned is not None:
            profiles[label] = cleaned
    if not profiles:
        return jsonify({"error": "profiles must not be empty"}), 400
    active = str(payload.get("active") or "").strip()
    if active not in profiles:
        active = next(iter(profiles), "")
    doc = {"version": 1, "active": active, "profiles": profiles}
    try:
        write_class_profiles(doc)
    except OSError as e:
        return jsonify({"error": str(e)}), 500
    return jsonify({"ok": True, "path": str(CLASS_PROFILES_PATH), **doc})


@app.route("/project/labels-taxonomy", methods=["POST", "OPTIONS"])
def project_labels_taxonomy():
    """Sidecar files in the labels folder: which profile, and id → name."""
    if request.method == "OPTIONS":
        return ("", 204)
    payload = request.get_json(force=True, silent=True) or {}
    profile = str(payload.get("profile") or "").strip()
    classes = payload.get("classes")
    if not isinstance(classes, list):
        classes = []
    try:
        folder = write_label_sidecars(profile, classes)
    except (TypeError, ValueError, OSError) as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({
        "ok": True,
        "dir": str(folder),
        "profile": profile,
        "classes": [str(c) for c in classes],
    })


@app.route("/media/<path:filename>")
def media(filename):
    folder = get_images_dir()
    if folder is None:
        abort(404)
    name = Path(filename).name
    path = (folder / name).resolve()
    if path.parent != folder.resolve() or not path.is_file():
        abort(404)
    resp = send_from_directory(folder, name)
    # Avoid a second on-disk copy of every viewed image in the WebEngine cache.
    resp.headers["Cache-Control"] = "no-store"
    resp.headers["Pragma"] = "no-cache"
    return resp


@app.route("/project/split-dataset", methods=["POST", "OPTIONS"])
def project_split_dataset():
    """Copy the open images + labels into a user-chosen train/val/test folder."""
    if request.method == "OPTIONS":
        return ("", 204)
    images = get_images_dir()
    labels = get_labels_dir()
    if images is None:
        return jsonify({"error": "open an images folder first"}), 400
    if labels is None:
        return jsonify({"error": "no labels folder is set"}), 400
    data = request.get_json(force=True, silent=True) or {}
    out = (data.get("out") or "").strip()
    if not out:
        return jsonify({"error": "choose a dataset folder"}), 400
    try:
        train = float(data.get("train", 0.7))
        val = float(data.get("val", 0.2))
        test = float(data.get("test", 0.1))
        seed = int(data.get("seed", 42))
    except (TypeError, ValueError):
        return jsonify({"error": "train, val, test, and seed must be numbers"}), 400
    try:
        result = split_dataset(
            images, labels, out, train=train, val=val, test=test, seed=seed
        )
    except (ValueError, OSError) as e:
        return jsonify({"error": str(e)}), 400
    save_last_dataset({
        "root": result.get("out"),
        "yaml": result.get("yaml"),
        "counts": result.get("counts"),
        "labelled": result.get("labelled"),
        "csv": result.get("csv"),
    })
    return jsonify(result)


def _job_payload(job, since: int = 0) -> dict:
    logs = job.logs[since:] if since else job.logs[-500:]
    return {
        "job_id": job.job_id,
        "state": job.state,
        "progress": job.progress,
        "output_dir": job.output_dir,
        "error": job.error,
        "logs": logs,
        "log_count": len(job.logs),
    }


@app.route("/project/train/models")
def train_models():
    groups = list_model_groups()
    return jsonify({
        "groups": groups,
        "models": [m for g in groups for m in g["models"]],
    })


@app.route("/project/train/devices")
def train_devices():
    return jsonify({"devices": detect_devices()})


@app.route("/project/train/runtime")
def train_runtime():
    return jsonify({
        "platform": sys.platform,
        "project": str(default_runs_dir()),
        "workers": 0,
    })


@app.route("/project/train/validate", methods=["POST", "OPTIONS"])
def train_validate():
    if request.method == "OPTIONS":
        return ("", 204)
    data = request.get_json(force=True, silent=True) or {}
    try:
        dataset = DatasetConfig(**data)
    except Exception as e:
        return jsonify({"ok": False, "error": str(e), "issues": []}), 400
    result = validate_dataset(dataset)
    return jsonify(result.model_dump())


@app.route("/project/train/presets", methods=["GET", "POST", "OPTIONS"])
def train_presets_collection():
    if request.method == "OPTIONS":
        return ("", 204)
    if request.method == "GET":
        return jsonify({"presets": train_presets.list_presets()})
    data = request.get_json(force=True, silent=True) or {}
    name = (data.get("name") or "").strip()
    config_data = data.get("config")
    if not name or not isinstance(config_data, dict):
        return jsonify({"error": "name and config are required"}), 400
    try:
        cfg = TrainConfig(**config_data)
    except Exception as e:
        return jsonify({"error": str(e)}), 400
    train_presets.save_preset(name, cfg.model_dump())
    return jsonify({"saved": True})


@app.route("/project/train/presets/<name>", methods=["GET", "DELETE", "OPTIONS"])
def train_preset_item(name):
    if request.method == "OPTIONS":
        return ("", 204)
    if request.method == "DELETE":
        train_presets.delete_preset(name)
        return jsonify({"deleted": True})
    try:
        return jsonify(train_presets.load_preset(name))
    except FileNotFoundError:
        return jsonify({"error": "Preset not found"}), 404


@app.route("/project/train/last-dataset")
def train_last_dataset():
    info = load_last_dataset()
    if not info:
        return jsonify({"ok": False, "last": None})
    yaml_path = (info.get("yaml") or "").strip()
    root = (info.get("root") or "").strip()
    inspect_root = None
    if yaml_path and Path(yaml_path).is_file():
        inspect_root = Path(yaml_path).parent
    elif root:
        inspect_root = Path(root)
    inspected = inspect_dataset_root(inspect_root) if inspect_root else {"ok": False}
    return jsonify({"ok": bool(inspected.get("ok")), "last": info, "inspect": inspected})


@app.route("/project/train/inspect", methods=["POST", "OPTIONS"])
def train_inspect():
    if request.method == "OPTIONS":
        return ("", 204)
    data = request.get_json(force=True, silent=True) or {}
    root = (data.get("root") or "").strip()
    if not root:
        return jsonify({"ok": False, "error": "choose a dataset folder"}), 400
    result = inspect_dataset_root(root)
    return jsonify(result), (200 if result.get("ok") else 400)


@app.route("/project/train/start", methods=["POST", "OPTIONS"])
def train_start():
    if request.method == "OPTIONS":
        return ("", 204)
    data = request.get_json(force=True, silent=True) or {}
    try:
        cfg = TrainConfig(**data)
    except Exception as e:
        return jsonify({"error": str(e)}), 400
    if cfg.dataset.dataset_root and not cfg.dataset.use_raw_yaml:
        yaml_path = Path(cfg.dataset.dataset_root) / "data.yaml"
        if yaml_path.is_file():
            cfg.dataset.use_raw_yaml = True
            cfg.dataset.raw_yaml_path = str(yaml_path)
    validation = validate_dataset(cfg.dataset)
    if not validation.ok:
        return jsonify({
            "error": "Dataset validation failed",
            "issues": [i.model_dump() for i in validation.issues],
        }), 400
    if not Path(cfg.base_model_path).is_file():
        return jsonify({"error": f"weights not found: {cfg.base_model_path}"}), 400
    if not (cfg.project or "").strip() or cfg.project.strip() == "runs":
        cfg.project = str(default_runs_dir())
    job_id = job_manager.submit(cfg)
    return jsonify({"job_id": job_id})


@app.route("/project/train/jobs")
def train_jobs():
    return jsonify({
        "jobs": [
            {
                "job_id": j.job_id,
                "state": j.state,
                "progress": j.progress,
                "output_dir": j.output_dir,
                "error": j.error,
            }
            for j in job_manager.list_jobs()
        ]
    })


@app.route("/project/train/jobs/<job_id>")
def train_job(job_id):
    job = job_manager.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    since = request.args.get("since", default=0, type=int) or 0
    return jsonify(_job_payload(job, since))


@app.route("/project/train/jobs/<job_id>/stop", methods=["POST", "OPTIONS"])
def train_stop(job_id):
    if request.method == "OPTIONS":
        return ("", 204)
    ok = job_manager.stop(job_id)
    if not ok:
        return jsonify({"error": "Job not running or not found"}), 400
    return jsonify({"stopped": True})


@app.route("/project/label-stats", methods=["GET", "OPTIONS"])
def project_label_stats():
    if request.method == "OPTIONS":
        return ("", 204)
    return jsonify(label_stats())


@app.route("/label", methods=["GET", "POST", "PUT", "OPTIONS"])
def label():
    """Read or write a YOLO .txt in labels/. OPTIONS is required for browser CORS."""
    if request.method == "OPTIONS":
        return ("", 204)

    if request.method == "GET":
        try:
            path = label_file(request.args.get("stem", ""))
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        if not path.exists():
            return jsonify({"text": None, "path": str(path)})
        return jsonify({"text": path.read_text(encoding="utf-8"), "path": str(path)})

    data = request.get_json(force=True, silent=True) or {}
    try:
        path = label_file(data.get("stem", ""))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    text = data.get("text", "")
    if not isinstance(text, str):
        return jsonify({"error": "text must be a string"}), 400
    try:
        _atomic_write_text(path, text)
    except OSError as e:
        return jsonify({"error": f"could not write {path.name}: {e}"}), 500
    return jsonify({"ok": True, "path": str(path)})


@app.route("/detect", methods=["POST"])
def detect():
    """Run the selected Auto-Detect model on one image, return all polygons."""
    ticket = _next_detect_ticket()
    data = request.get_json(force=True)

    if not _boot["ready"]:
        return jsonify({"error": _boot["message"] or "Launching app. Please wait"}), 503

    conf = float(data.get("conf", config.MIN_CONFIDENCE))

    try:
        key, model, spec = get_detect_model(
            data.get("format", DEFAULT_CLICK_FORMAT),
            data.get("model", ""),
        )
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    with _infer_lock:
        # While we waited, the user may already have moved on. The editor has
        # dropped that request, so skip the work instead of burning CPU/RAM.
        if not _is_latest_detect(ticket):
            return jsonify({"error": "superseded", "superseded": True}), 409
        try:
            img = decode_image(data["image"])
        except Exception as e:
            return jsonify({"error": f"could not decode image: {e}"}), 400
        try:
            if spec["kind"] == "sam":
                objects = run_sam_grid_detect(model, img, conf)
            else:
                results = run_detect_predict(spec["kind"], model, img, conf)
                objects = results_to_objects(results)
                del results
        except Exception as e:
            _release_memory(force=True)
            return jsonify({"error": f"inference failed: {e}"}), 500
        finally:
            del img
            _release_memory()

    return jsonify({
        "objects": objects,
        "model": key,
        "label": spec["label"],
    })


@app.route("/segment", methods=["POST"])
def segment():
    """Point-prompted click fallback (.pt or .engine) for objects YOLO missed."""
    data = request.get_json(force=True)

    if not _boot["ready"]:
        return jsonify({"error": _boot["message"] or "Launching app. Please wait"}), 503

    try:
        key, model, spec = get_click_model(
            data.get("format", DEFAULT_CLICK_FORMAT),
            data.get("model", ""),
        )
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    try:
        x, y = float(data["x"]), float(data["y"])   # normalized 0-1
        conf = float(data.get("conf", 0.4))
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "x and y (0-1) are required"}), 400

    with _infer_lock:
        try:
            img = decode_image(data["image"])
        except Exception as e:
            return jsonify({"error": f"could not decode image: {e}"}), 400
        w, h = img.size
        px, py = x * w, y * h
        try:
            results = run_click_predict(spec["kind"], model, img, px, py, conf)
            result = results[0] if results else None
            if result is None or result.masks is None or len(result.masks) == 0:
                polygon = []
            else:
                polygon = result.masks.xyn[0].tolist()
            del results, result
        except Exception as e:
            _release_memory(force=True)
            return jsonify({"error": f"inference failed: {e}"}), 500
        finally:
            del img
            _release_memory()

    return jsonify({"points": polygon, "model": key, "label": spec["label"]})


if __name__ == "__main__":
    print(f"Segri-Labs running on http://127.0.0.1:{PORT}")
    print("Open that URL in a browser, or run: python desktop_app.py\n")
    app.run(host="127.0.0.1", port=PORT, threaded=True, use_reloader=False)
