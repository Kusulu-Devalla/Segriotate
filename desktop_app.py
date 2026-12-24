#!/usr/bin/env python3
"""
Segri-Labs desktop launcher (PyQt).

Starts the local Flask server in the background, opens a native Qt window
with Home / Annotate / Train, and shuts everything down when the window is closed.

    python desktop_app.py
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

try:
    # WebEngine must be imported before QApplication is created.
    from PyQt6.QtCore import QObject, QStandardPaths, Qt, QTimer, QUrl, pyqtSlot
    from PyQt6.QtGui import QAction, QIcon
    from PyQt6.QtWebChannel import QWebChannel
    from PyQt6.QtWebEngineCore import (
        QWebEnginePage,
        QWebEngineProfile,
        QWebEngineScript,
    )
    from PyQt6.QtWebEngineWidgets import QWebEngineView
    from PyQt6.QtWidgets import (
        QApplication,
        QFileDialog,
        QMainWindow,
        QMessageBox,
    )
except ImportError as exc:
    sys.exit(f"PyQt6 WebEngine failed to load: {exc}\nOn Linux run: bash setup_linux.sh")

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import config  # noqa: E402

PORT = getattr(config, "SERVER_PORT", 8765)
BASE = f"http://127.0.0.1:{PORT}"

SPLASH_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Segri-Labs</title>
<style>
  html, body {
    margin: 0; height: 100%;
    background: #14161a; color: #e8e6e1;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    display: flex; align-items: center; justify-content: center;
  }
  .box { text-align: center; max-width: 420px; padding: 32px; }
  .logo {
    width: 88px; height: 88px; border-radius: 20px;
    display: block; margin: 0 auto 18px;
  }
  h1 { font-size: 22px; font-weight: 600; letter-spacing: 0.02em; margin: 0 0 8px; }
  p { color: #8b909c; font-size: 14px; line-height: 1.5; margin: 0; }
  #status { margin-top: 14px; color: #5eead4; font-size: 13px; min-height: 1.4em; }
  .spinner {
    width: 28px; height: 28px;
    border: 3px solid #2a2e36;
    border-top-color: #5eead4;
    border-radius: 50%;
    margin: 18px auto 0;
    animation: spin 0.85s linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }
</style>
</head>
<body>
  <div class="box">
    <img class="logo" src="segriotate_icon_1024.png" width="88" height="88" alt="Segri-Labs">
    <h1>Launching Segri-Labs.</h1>
    <p>Please wait</p>
    <p id="status">Checking for models…</p>
    <div class="spinner"></div>
  </div>
</body>
</html>
"""

FAIL_HTML = """<!DOCTYPE html>
<html lang="en">
<body style="background:#14161a;color:#f97362;font-family:sans-serif;padding:40px">
  <h1>Segri-Labs failed to start</h1>
  <p>The local server did not become ready. Check the terminal or <code>workspace/logs/segriotate.log</code>.
  First launch downloads FastSAM / MobileSAM into <code>models/dot-pt/</code>
  and can build TensorRT engines from those <code>.pt</code> files. That can take several minutes.</p>
</body>
</html>
"""

DESKTOP_FLAG_JS = "window.IS_DESKTOP_APP = true;"

BRIDGE_JS = """
(function connectBridge() {
  if (typeof QWebChannel === "undefined" || typeof qt === "undefined" || !qt.webChannelTransport) {
    setTimeout(connectBridge, 50);
    return;
  }
  new QWebChannel(qt.webChannelTransport, function (channel) {
    window.qtBridge = channel.objects.bridge;
    window.dispatchEvent(new Event("qtbridgeready"));
  });
})();
"""


def web_storage_dir() -> Path:
    base = QStandardPaths.writableLocation(
        QStandardPaths.StandardLocation.AppDataLocation
    )
    root = Path(base) if base else ROOT / ".segriotate"
    path = root / "web"
    path.mkdir(parents=True, exist_ok=True)
    return path


def probe_health() -> dict | None:
    try:
        with urllib.request.urlopen(f"{BASE}/health", timeout=2) as resp:
            return json.loads(resp.read().decode())
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        return None


def run_flask():
    import segment_server

    segment_server.app.run(
        host="127.0.0.1",
        port=PORT,
        threaded=True,
        use_reloader=False,
    )


class Bridge(QObject):
    """Called from the HTML editor (native folder picker)."""

    def __init__(self, window: MainWindow):
        super().__init__(window)
        self._window = window

    @pyqtSlot(result=str)
    def pick_images_folder(self) -> str:
        return self._window.pick_images_folder_json()

    @pyqtSlot(result=str)
    def pick_labels_folder(self) -> str:
        return self._window.pick_labels_folder_json()

    @pyqtSlot(result=str)
    def pick_dataset_folder(self) -> str:
        return self._window.pick_dataset_folder_json()

    @pyqtSlot(str, result=str)
    def pick_folder(self, title: str) -> str:
        return self._window.pick_folder_json(title)

    @pyqtSlot(result=str)
    def pick_weights_file(self) -> str:
        return self._window.pick_weights_file_json()

    @pyqtSlot(result=str)
    def pick_yaml_file(self) -> str:
        return self._window.pick_yaml_file_json()


class MainWindow(QMainWindow):
    def __init__(self, already_running: bool):
        super().__init__()
        self.setWindowTitle("Segri-Labs")
        self.resize(1440, 900)
        self.setMinimumSize(960, 640)
        self.setStyleSheet("background: #14161a;")

        self.view = QWebEngineView(self)
        self.view.setStyleSheet("background: #14161a;")
        self.setCentralWidget(self.view)

        # Qt's default profile is off-the-record, so localStorage (where the
        # editor caches its class profiles) is discarded on exit. A named
        # profile with a storage path keeps it on disk. The profile is parented
        # to the application so that it outlives the page it backs.
        storage = web_storage_dir()
        self.profile = QWebEngineProfile("segriotate", QApplication.instance())
        self.profile.setPersistentStoragePath(str(storage))
        self.profile.setCachePath(str(storage / "cache"))
        # Cap HTTP disk cache so paging thousands of /media images cannot
        # silently duplicate the whole photo set under App Support.
        self.profile.setHttpCacheMaximumSize(200 * 1024 * 1024)
        self.profile.setPersistentCookiesPolicy(
            QWebEngineProfile.PersistentCookiesPolicy.ForcePersistentCookies
        )
        self.view.setPage(QWebEnginePage(self.profile, self))
        # Qt drops downloads unless the app accepts them.
        self.profile.downloadRequested.connect(self._on_download)
        # If the web renderer dies (usually out of memory after a very long
        # session) Qt leaves a blank white page. Reload and resume instead.
        self._renderer_restarts: list[float] = []
        self.view.page().renderProcessTerminated.connect(self._on_render_terminated)

        self.bridge = Bridge(self)
        self.channel = QWebChannel(self.view.page())
        self.channel.registerObject("bridge", self.bridge)
        self.view.page().setWebChannel(self.channel)
        self._inject_bridge_scripts()

        self._make_menu()
        self.view.loadFinished.connect(self._on_load_finished)
        self._labels_chosen = False
        self._last_labels_dir = str(ROOT / "workspace" / "labels")
        self._last_images_dir = str(ROOT)
        self._last_dataset_dir = str(ROOT)
        self._last_weights_dir = str(ROOT / "models")

        self._deadline = time.time() + 3600
        if already_running:
            self.view.setUrl(QUrl(BASE + "/"))
        else:
            icon_dir = ROOT / "Segriotate.app" / "Contents" / "Resources"
            self.view.setHtml(SPLASH_HTML, QUrl.fromLocalFile(str(icon_dir) + "/"))
            self._poll = QTimer(self)
            self._poll.timeout.connect(self._check_server)
            self._poll.start(400)

    def _inject_script(self, name, source_code=None, source_url=None, when=None, subframes=False):
        script = QWebEngineScript()
        script.setName(name)
        if source_url is not None:
            script.setSourceUrl(source_url)
        if source_code is not None:
            script.setSourceCode(source_code)
        script.setInjectionPoint(when)
        script.setWorldId(QWebEngineScript.ScriptWorldId.MainWorld)
        script.setRunsOnSubFrames(subframes)
        self.view.page().scripts().insert(script)

    def _inject_bridge_scripts(self):
        created = QWebEngineScript.InjectionPoint.DocumentCreation
        ready = QWebEngineScript.InjectionPoint.DocumentReady
        self._inject_script(
            "qwebchannel",
            source_url=QUrl("qrc:///qtwebchannel/qwebchannel.js"),
            when=created,
            subframes=True,
        )
        self._inject_script("segriotate-desktop-flag", source_code=DESKTOP_FLAG_JS, when=created)
        self._inject_script("segriotate-bridge", source_code=BRIDGE_JS, when=ready)

    def _make_menu(self):
        file_menu = self.menuBar().addMenu("&File")
        self._open_act = QAction("Open Images…", self)
        self._open_act.setShortcut("Ctrl+O")
        self._open_act.setEnabled(False)
        self._open_act.triggered.connect(self.open_images_from_menu)
        file_menu.addAction(self._open_act)
        self._labels_act = QAction("Choose Labels Folder…", self)
        self._labels_act.setEnabled(False)
        self._labels_act.triggered.connect(self.choose_labels_folder_from_menu)
        file_menu.addAction(self._labels_act)
        file_menu.addSeparator()
        quit_act = QAction("Quit", self)
        quit_act.setShortcut("Ctrl+Q")
        quit_act.triggered.connect(QApplication.instance().quit)
        file_menu.addAction(quit_act)

        go = self.menuBar().addMenu("&Go")
        home_act = QAction("Home", self)
        home_act.triggered.connect(lambda: self.view.setUrl(QUrl(BASE + "/")))
        go.addAction(home_act)
        annotate_act = QAction("Annotate", self)
        annotate_act.triggered.connect(lambda: self.view.setUrl(QUrl(BASE + "/annotate")))
        go.addAction(annotate_act)
        train_act = QAction("Train", self)
        train_act.triggered.connect(lambda: self.view.setUrl(QUrl(BASE + "/train")))
        go.addAction(train_act)

    def _page_kind(self) -> str:
        url = self.view.url().toString()
        if "/annotate" in url:
            return "annotate"
        if "/train" in url:
            return "train"
        return "home"

    def _on_download(self, item):
        start = Path.home() / "Downloads" / item.downloadFileName()
        path, _ = QFileDialog.getSaveFileName(self, "Save file", str(start))
        if not path:
            item.cancel()
            return
        item.setDownloadDirectory(str(Path(path).parent))
        item.setDownloadFileName(Path(path).name)
        item.accept()

    def _on_render_terminated(self, status, exit_code):
        now = time.time()
        self._renderer_restarts = [t for t in self._renderer_restarts if now - t < 120]
        if len(self._renderer_restarts) >= 3:
            QMessageBox.critical(
                self,
                "Segri-Labs",
                "The editor keeps crashing. Your labels are saved on disk. "
                "Close and reopen Segri-Labs; if it repeats, close other "
                "programs to free memory.",
            )
            return
        self._renderer_restarts.append(now)
        kind = self._page_kind()
        target = "/annotate?resume=1" if kind == "annotate" else "/"
        print(f"Web renderer terminated (status={status}, code={exit_code}); reloading {target}", flush=True)
        QTimer.singleShot(400, lambda: self.view.setUrl(QUrl(BASE + target)))

    def _on_load_finished(self, ok):
        kind = self._page_kind()
        titles = {
            "annotate": "Segri-Labs — Annotate",
            "train": "Segri-Labs — Train",
            "home": "Segri-Labs",
        }
        self.setWindowTitle(titles.get(kind, "Segri-Labs"))
        on_annotate = bool(ok) and kind == "annotate"
        self._open_act.setEnabled(on_annotate)
        self._labels_act.setEnabled(on_annotate)

    def _choose_directory(self, title: str, start: str | None = None) -> str:
        dialog = QFileDialog(self, title)
        dialog.setFileMode(QFileDialog.FileMode.Directory)
        dialog.setOption(QFileDialog.Option.ShowDirsOnly, True)
        # Native dialogs include a New Folder control on macOS/Windows.
        dialog.setDirectory(start or str(ROOT))
        try:
            dialog.setLabelText(QFileDialog.DialogLabel.Accept, "Select")
        except Exception:
            pass
        if dialog.exec() != QFileDialog.DialogCode.Accepted:
            return ""
        selected = dialog.selectedFiles()
        return selected[0] if selected else ""

    def _check_server(self):
        data = probe_health()
        if data and data.get("app") == "segriotate":
            msg = data.get("message") or "Launching app. Please wait"
            self.view.page().runJavaScript(
                "var e=document.getElementById('status');"
                f"if(e) e.textContent={json.dumps(msg)};"
            )
            if data.get("error"):
                err = data.get("error")
                self._poll.stop()
                self.view.setHtml(
                    FAIL_HTML.replace(
                        "The local server did not become ready.",
                        str(err),
                    )
                )
                return
            if data.get("ready") is True:
                self._poll.stop()
                self.view.setUrl(QUrl(BASE + "/"))
                return
        if time.time() > self._deadline:
            self._poll.stop()
            self.view.setHtml(FAIL_HTML)

    def pick_images_folder_json(self) -> str:
        import segment_server

        folder = self._choose_directory("Open Images", str(ROOT))
        if not folder:
            return json.dumps({"ok": False})
        try:
            segment_server.set_images_dir(folder)
        except (ValueError, OSError) as e:
            return json.dumps({"ok": False, "error": str(e)})
        self._last_images_dir = str(ROOT)
        labels = segment_server.get_labels_dir()
        if labels:
            self._labels_chosen = True
            self._last_labels_dir = str(labels)
        return json.dumps({
            "ok": True,
            "dir": folder,
            "files": segment_server.list_image_files(),
            "labels_dir": str(labels) if labels else None,
        })

    def open_images_from_menu(self):
        self.view.page().runJavaScript(
            "typeof window.confirmClassesForAnnotation === 'function' "
            "? window.confirmClassesForAnnotation() : true",
            self._after_class_confirm_open_images,
        )

    def _after_class_confirm_open_images(self, ok):
        if not ok:
            return
        data = json.loads(self.pick_images_folder_json())
        if not data.get("ok"):
            if data.get("error"):
                QMessageBox.warning(self, "Segri-Labs", data["error"])
            return
        files_js = json.dumps(data["files"])
        dir_js = json.dumps(data["dir"])
        self.view.page().runJavaScript(
            "if (window.applyServerFileList) {"
            f" window.applyServerFileList({files_js}, {dir_js}, true);"
            "}"
        )
        if data.get("labels_dir"):
            self._notify_labels_dir(data["labels_dir"])

    def pick_labels_folder_json(self) -> str:
        import segment_server

        folder = self._choose_directory("Choose folder for labels", str(ROOT))
        if not folder:
            return json.dumps({"ok": False})
        try:
            saved = segment_server.set_labels_dir(folder)
        except (ValueError, OSError) as e:
            return json.dumps({"ok": False, "error": str(e)})
        self._labels_chosen = True
        self._last_labels_dir = str(saved)
        return json.dumps({"ok": True, "dir": str(saved)})

    def pick_dataset_folder_json(self) -> str:
        return self.pick_folder_json("Choose folder for train / val / test dataset")

    def pick_folder_json(self, title: str) -> str:
        folder = self._choose_directory(
            title or "Choose folder",
            self._last_dataset_dir,
        )
        if not folder:
            return json.dumps({"ok": False})
        self._last_dataset_dir = folder
        return json.dumps({"ok": True, "dir": folder, "path": folder})

    def pick_weights_file_json(self) -> str:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose YOLO weights",
            self._last_weights_dir,
            "YOLO weights (*.pt);;All files (*)",
        )
        if not path:
            return json.dumps({"ok": False})
        self._last_weights_dir = str(Path(path).parent)
        return json.dumps({"ok": True, "path": path})

    def pick_yaml_file_json(self) -> str:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose data.yaml",
            self._last_dataset_dir,
            "YAML files (*.yaml *.yml);;All files (*)",
        )
        if not path:
            return json.dumps({"ok": False})
        self._last_dataset_dir = str(Path(path).parent)
        return json.dumps({"ok": True, "path": path})

    def _notify_labels_dir(self, folder: str):
        dir_js = json.dumps(folder)
        self.view.page().runJavaScript(
            "if (window.setLabelsDir) {"
            f" window.setLabelsDir({dir_js});"
            "}"
        )

    def choose_labels_folder_from_menu(self):
        data = json.loads(self.pick_labels_folder_json())
        if not data.get("ok"):
            if data.get("error"):
                QMessageBox.warning(self, "Segri-Labs", data["error"])
            return
        self._notify_labels_dir(data["dir"])


def _windows_app_id() -> None:
    """So the taskbar uses Segriotate.ico instead of the Python icon."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "com.segritech.segriotate"
        )
    except Exception:
        pass


def _app_icon() -> QIcon:
    ico = ROOT / "Segriotate.ico"
    png = ROOT / "Segriotate.app" / "Contents" / "Resources" / "segriotate_icon_1024.png"
    if sys.platform == "darwin" and png.is_file():
        return QIcon(str(png))
    if ico.is_file():
        return QIcon(str(ico))
    if png.is_file():
        return QIcon(str(png))
    return QIcon()


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--run-training":
        sys.path.insert(0, str(ROOT / "labs" / "train"))
        from training_runner import main as train_main
        sys.argv = [sys.argv[0], *sys.argv[2:]]
        raise SystemExit(train_main())

    _windows_app_id()
    already = probe_health()
    if already and already.get("app") != "segriotate":
        sys.exit(
            f"Port {PORT} is already in use (probably an old python scripts/segment_server.py).\n"
            "Stop that process with Ctrl+C, then start Segri-Labs again."
        )
    flask_up = bool(already) and already.get("app") == "segriotate"
    if not flask_up:
        threading.Thread(target=run_flask, daemon=True).start()
    editor_ready = flask_up and already.get("ready") is True

    try:
        QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    except AttributeError:
        pass
    app = QApplication(sys.argv)
    app.setApplicationName("Segri-Labs")
    icon = _app_icon()
    if not icon.isNull():
        app.setWindowIcon(icon)
    window = MainWindow(editor_ready)
    if not icon.isNull():
        window.setWindowIcon(icon)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
