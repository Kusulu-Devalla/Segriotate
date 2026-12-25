"""Child process that runs the models. Started by infer_client.py.

One JSON request per line on stdin, one JSON reply per line on stdout.
Exits when stdin closes, i.e. when the app quits.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def rss_mb() -> float:
    try:
        import psutil  # installed with ultralytics

        return psutil.Process().memory_info().rss / 1e6
    except Exception:
        return 0.0


def main() -> None:
    # Keep the real stdout for replies; library prints go to stderr instead.
    replies = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    import inference

    for line in sys.stdin.buffer:
        try:
            req = json.loads(line)
            task, spec = req.pop("task"), req.pop("spec")
            if task == "preload":
                inference.load_model(req["for_task"], spec)
                out = {"ok": True}
            elif task == "detect":
                out = {"ok": True, **inference.detect(spec, **req)}
            else:
                out = {"ok": True, **inference.segment(spec, **req)}
        except ValueError as e:
            out = {"ok": False, "status": 400, "error": str(e)}
        except Exception as e:
            out = {
                "ok": False,
                "status": 500,
                "memory": inference.is_memory_error(e),
                "error": f"inference failed: {e}",
            }
        out["rss_mb"] = rss_mb()
        replies.write(json.dumps(out).encode("utf-8") + b"\n")
        replies.flush()


if __name__ == "__main__":
    main()
