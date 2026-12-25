"""Runs inference in a separate process and restarts it to free memory.

A long labelling session can leave a process holding memory that neither
Python nor the libraries give back ("Insufficient memory" from OpenCV).
Ending the process is the one thing that reliably returns all of it, on
Windows, macOS and Linux alike. Not thread-safe: call under one lock.
"""
from __future__ import annotations

import atexit
import json
import subprocess
import sys
from pathlib import Path

import config

WORKER = Path(__file__).resolve().parent / "infer_worker.py"
RECYCLE_EVERY = int(getattr(config, "INFER_RECYCLE_EVERY", 60))
RECYCLE_GROWTH_MB = float(getattr(config, "INFER_RECYCLE_GROWTH_MB", 1000))


class InferError(Exception):
    def __init__(self, message: str, status: int = 500):
        super().__init__(message)
        self.status = status


def _stderr_target():
    """The worker's log output goes where ours does (pythonw has nowhere)."""
    try:
        sys.stderr.fileno()
        return sys.stderr
    except Exception:
        return subprocess.DEVNULL


class InferWorker:
    def __init__(self):
        self._proc: subprocess.Popen | None = None
        self._served = 0
        self._base_mb = 0.0
        self._loaded: dict[str, set[str]] = {"detect": set(), "click": set()}
        self._unread = 0        # preload replies still waiting in the pipe
        atexit.register(self.stop)

    def loaded(self, task: str) -> list[str]:
        return sorted(self._loaded[task])

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        self._served, self._base_mb, self._unread = 0, 0.0, 0
        for names in self._loaded.values():
            names.clear()
        if proc is None:
            return
        try:
            proc.kill()
            proc.wait(timeout=10)
        except Exception:
            pass
        for pipe in (proc.stdin, proc.stdout):
            try:
                pipe.close()
            except Exception:
                pass

    def _start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self.stop()
        self._proc = subprocess.Popen(
            [sys.executable, str(WORKER)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=_stderr_target(),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),  # Windows only
        )

    def _send(self, request: dict) -> None:
        self._proc.stdin.write(json.dumps(request).encode("utf-8") + b"\n")
        self._proc.stdin.flush()

    def _read(self) -> dict:
        line = self._proc.stdout.readline()
        if not line:
            raise OSError("model process stopped")
        return json.loads(line)

    def _ask(self, request: dict) -> dict:
        """One round trip. A dead worker is reported as a memory failure."""
        try:
            self._start()
            while self._unread:
                self._read()
                self._unread -= 1
            self._send(request)
            return self._read()
        except (OSError, ValueError) as e:
            self.stop()
            return {"ok": False, "status": 500, "memory": True,
                    "error": f"inference failed: {e}"}

    def run(self, task: str, spec: dict, **args) -> dict:
        request = {"task": task, "spec": spec, **args}
        reply = self._ask(request)
        if not reply["ok"] and reply.get("memory"):
            print("Out of memory - restarting the model process and retrying.", flush=True)
            self.stop()
            reply = self._ask(request)
        if not reply["ok"]:
            if reply.get("memory"):
                self.stop()
                reply["error"] += " (still out of memory after a restart: close other apps)"
            raise InferError(reply["error"], reply.get("status", 500))
        self._loaded[task].add(f"{Path(spec['path']).suffix[1:]}:{Path(spec['path']).stem}")
        self._served += 1
        self._maybe_recycle(task, spec, reply.get("rss_mb", 0.0))
        return reply

    def _maybe_recycle(self, task: str, spec: dict, rss_mb: float) -> None:
        # The first couple of images set the normal size (weights + buffers).
        if self._served <= 2:
            self._base_mb = max(self._base_mb, rss_mb)
        grown = rss_mb - self._base_mb > RECYCLE_GROWTH_MB
        if self._served < RECYCLE_EVERY and not grown:
            return
        print(f"Restarting the model process after {self._served} images "
              f"({rss_mb:.0f} MB) to free memory.", flush=True)
        self.stop()
        # Start the replacement now so the next image doesn't wait for it.
        try:
            self._start()
            self._send({"task": "preload", "for_task": task, "spec": spec})
            self._unread = 1
        except OSError:
            self.stop()
