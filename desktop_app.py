# Copyright 2026 Don Allen III
# Licensed under the Apache License, Version 2.0. See the LICENSE file.
"""Lingbot Studio, the native macOS shell.

Runs the FastAPI backend in-process and hosts the UI in a real Mac window
(pywebview wraps Apple's WKWebView). No browser, no terminal. Launched by
"Lingbot Studio.app" or directly: .venv/bin/python desktop_app.py
"""

import os
import shutil
import socket
import sys
import threading
import time

PROJECT = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT)
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
# Finder-launched apps get a bare launchd PATH without Homebrew; add the usual
# locations so ffprobe and friends resolve just like in a terminal.
os.environ["PATH"] = "/opt/homebrew/bin:/usr/local/bin:" + os.environ.get("PATH", "")

APP_NAME = "Lingbot Studio"
API_PORT = 8000

# Best-effort: make the macOS menu bar say "Lingbot Studio" instead of "Python".
try:
    from Foundation import NSBundle  # provided by pywebview's pyobjc dependency
    _info = NSBundle.mainBundle().localizedInfoDictionary() or NSBundle.mainBundle().infoDictionary()
    if _info is not None:
        _info["CFBundleName"] = APP_NAME
        _info["CFBundleDisplayName"] = APP_NAME
except Exception:
    pass

import webview  # noqa: E402

import server  # noqa: E402  (our FastAPI app; import also prepares dirs)


def _port_healthy(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _run_server() -> None:
    import uvicorn
    config = uvicorn.Config(server.app, host="127.0.0.1", port=API_PORT, log_level="warning")
    uvicorn.Server(config).run()


class Api:
    """Functions exposed to the page as window.pywebview.api.*"""

    def save_export(self, kind: str = "splat"):
        try:
            started = server._run_meta.get("started_at")
            src = server._exports_on_disk(started).get(kind)
            if not src:
                return {"ok": False, "error": "No export available yet"}
            dialog_kind = getattr(getattr(webview, "FileDialog", None), "SAVE", None)
            if dialog_kind is None:
                dialog_kind = webview.SAVE_DIALOG  # pywebview < 5 fallback
            dest = webview.windows[0].create_file_dialog(
                dialog_kind,
                directory=os.path.expanduser("~/Downloads"),
                save_filename=os.path.basename(src),
            )
            if not dest:
                return {"ok": False, "cancelled": True}
            if isinstance(dest, (list, tuple)):
                dest = dest[0]
            shutil.copy2(src, dest)
            return {"ok": True, "path": str(dest)}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def reveal_file(self, path: str):
        import subprocess
        p = os.path.abspath(os.path.expanduser(path))
        if os.path.exists(p):
            subprocess.Popen(["open", "-R", p] if os.path.isfile(p) else ["open", p])
            return {"ok": True}
        return {"ok": False}


def main() -> None:
    # Reuse an already-running backend (e.g. dev server); otherwise start our own.
    if not _port_healthy(API_PORT):
        threading.Thread(target=_run_server, daemon=True).start()
        for _ in range(60):
            if _port_healthy(API_PORT):
                break
            time.sleep(0.25)

    # Liquid Glass: a transparent webview over the window's NSVisualEffectView
    # (vibrancy), so the page's translucent surfaces show the blurred desktop.
    common = dict(
        js_api=Api(),
        width=1180,
        height=780,
        min_size=(960, 640),
    )
    try:
        window = webview.create_window(
            APP_NAME, f"http://127.0.0.1:{API_PORT}",
            transparent=True, vibrancy=True, **common,
        )
    except TypeError:
        window = webview.create_window(
            APP_NAME, f"http://127.0.0.1:{API_PORT}",
            background_color="#1a1a1c", **common,
        )

    def _on_closed():
        # Take the reconstruction subprocess (and its viser server) down with us.
        try:
            server._kill_current("app closed")
        except Exception:
            pass
        os._exit(0)

    window.events.closed += _on_closed
    webview.start()
    _on_closed()


if __name__ == "__main__":
    main()
