# Copyright 2026 Don Allen III
# Licensed under the Apache License, Version 2.0. See the LICENSE file.
"""Lingbot-Desktop, local FastAPI wrapper around Lingbot-Map's demo.py.

Serves a single-page UI (web/index.html) on http://localhost:8000. The user drops a
local video in, picks options, and hits Run. The backend saves the upload, launches
`demo.py --use_sdpa ...` as a subprocess in its own process group, streams the logs to
the page (SSE + a /logs poll fallback), and, once viser answers on :8080, the page
embeds the 3D viewer in an iframe.

Everything is local. No cloud, no remote GPU. demo.py runs on Apple-Silicon MPS.
"""

import asyncio
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from fastapi import FastAPI, Form, UploadFile, File
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    StreamingResponse,
    FileResponse,
)

# ── Paths / config ───────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
APP_DIR = ROOT / "app"
DEMO = APP_DIR / "demo.py"
VENV_PY = ROOT / ".venv" / "bin" / "python"
CHECKPOINT = ROOT / "checkpoints" / "lingbot-map-long.pt"
UPLOADS = ROOT / "uploads"
WEB = ROOT / "web"

VISER_PORT = 8080
API_PORT = 8000

UPLOADS.mkdir(exist_ok=True)

PYTHON = str(VENV_PY) if VENV_PY.exists() else sys.executable

# ── Run state (single run at a time) ─────────────────────────────────────────
_state_lock = threading.Lock()
_proc: subprocess.Popen | None = None
_log_lines: list[str] = []
_run_meta: dict = {"running": False, "returncode": None, "started_at": None,
                   "cmd": None, "video": None}

# Live progress parsed from the subprocess output (tqdm lines and stage markers).
_PROGRESS_IDLE = {"stage": "idle", "label": "", "percent": 0, "current": 0,
                  "total": 0, "eta_seconds": None}
_progress: dict = dict(_PROGRESS_IDLE)
# Expected auto-export paths for the current run (set in /run, confirmed on disk).
_expected_exports: dict = {"ply": None, "splat": None}

_TQDM_RE = re.compile(
    r"^(?P<label>[^:|]+):\s+(?P<pct>\d+)%\|.*?\|\s*(?P<cur>\d+)/(?P<tot>\d+)"
    r"(?:\s*\[(?P<elapsed>[\d:]+)<(?P<remaining>[\d:?,]+))?"
)

# Overall percent = stage base + tqdm-within-stage mapped into the stage's span.
_STAGE_SPANS = {
    "extract": (0, 6),
    "load": (6, 10),
    "prepare": (10, 12),
    "reconstruct": (12, 92),
    "finalize": (92, 100),
}


def _hms_to_seconds(text: str) -> int | None:
    try:
        parts = [int(p) for p in text.strip().split(":")]
    except ValueError:
        return None
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    return None


def _stage_for_label(label: str) -> str:
    low = label.strip().lower()
    if low.startswith("extracting"):
        return "extract"
    if low.startswith("loading images"):
        return "load"
    if "inference" in low:
        return "reconstruct"
    return "reconstruct"


def _update_progress_from_tqdm(line: str) -> bool:
    """Parse a tqdm progress line into _progress. Returns True if it matched."""
    m = _TQDM_RE.match(line)
    if not m:
        return False
    stage = _stage_for_label(m.group("label"))
    pct_in_stage = int(m.group("pct"))
    lo, hi = _STAGE_SPANS[stage]
    overall = lo + (hi - lo) * pct_in_stage / 100.0
    eta = None
    if stage == "reconstruct" and m.group("remaining"):
        rem = _hms_to_seconds(m.group("remaining").rstrip(","))
        if rem is not None:
            eta = rem + 25  # tail: postprocess + auto-export + viewer build
    with _state_lock:
        _progress.update({
            "stage": stage,
            "label": m.group("label").strip(),
            "percent": round(overall, 1),
            "current": int(m.group("cur")),
            "total": int(m.group("tot")),
        })
        if eta is not None:
            _progress["eta_seconds"] = eta
    return True


def _set_stage(stage: str, label: str, percent: float | None = None) -> None:
    with _state_lock:
        _progress["stage"] = stage
        _progress["label"] = label
        if percent is not None:
            _progress["percent"] = percent
        if stage in ("finalize", "ready"):
            _progress["eta_seconds"] = 20 if stage == "finalize" else 0
        if stage == "ready":
            _progress["percent"] = 100


def _append_log(line: str) -> None:
    with _state_lock:
        _log_lines.append(line.rstrip("\n"))


def _handle_proc_line(line: str, state: dict) -> None:
    """Route one output line: progress parse, stage markers, noise suppression, log."""
    if not line.strip():
        return
    # viser websocket-handshake noise (triggered by the bare-socket readiness probe):
    # suppress the whole traceback block.
    if not state["suppressing"] and "opening handshake failed" in line:
        state["suppressing"] = True
        return
    if state["suppressing"]:
        if ("did not receive a valid HTTP request" in line
                or "InvalidMessage" in line):
            state["suppressing"] = False
        return

    # tqdm progress lines update _progress; log only every 25% bucket to avoid flood.
    if "%|" in line and _update_progress_from_tqdm(line):
        with _state_lock:
            pct = _progress["percent"]
            label = _progress["label"]
            cur, tot = _progress["current"], _progress["total"]
        bucket = int(pct // 25)
        if bucket != state["last_bucket"].get(label):
            state["last_bucket"][label] = bucket
            _append_log(f"{label}: {cur}/{tot}")
        return

    # Stage markers.
    if "Building model" in line or "Loading checkpoint" in line:
        _set_stage("prepare", "Loading model", percent=10)
    elif line.startswith("Running") and "inference" in line:
        _set_stage("reconstruct", "Reconstructing", percent=12)
    elif "Moving results to CPU" in line or "Auto-exporting" in line:
        _set_stage("finalize", "Finishing up", percent=94)
    elif "3D viewer at" in line:
        _set_stage("ready", "Scene ready")
    elif "[wrapper] exported" in line:
        m = re.search(r"exported .*?: (\S+\.ply)", line)
        if m:
            path = m.group(1)
            key = "splat" if path.endswith("_splat.ply") else "ply"
            with _state_lock:
                _expected_exports[key] = path
    _append_log(line)


def _reader_thread(proc: subprocess.Popen) -> None:
    """Drain the subprocess's merged stdout/stderr into the shared log buffer.

    Splits on both newlines and carriage returns: tqdm redraws its bar with '\\r', so
    line-based reads would only surface progress after the bar completes.
    """
    state = {"suppressing": False, "last_bucket": {}}
    buf = b""
    try:
        while True:
            chunk = os.read(proc.stdout.fileno(), 8192)
            if not chunk:
                break
            buf += chunk
            while True:
                idx_n = buf.find(b"\n")
                idx_r = buf.find(b"\r")
                idxs = [i for i in (idx_n, idx_r) if i != -1]
                if not idxs:
                    break
                cut = min(idxs)
                raw, buf = buf[:cut], buf[cut + 1:]
                _handle_proc_line(raw.decode("utf-8", errors="replace"), state)
        if buf:
            _handle_proc_line(buf.decode("utf-8", errors="replace"), state)
    except Exception as e:  # pragma: no cover - defensive
        _append_log(f"[server] reader error: {e!r}")
    finally:
        proc.wait()
        with _state_lock:
            _run_meta["running"] = False
            _run_meta["returncode"] = proc.returncode
        _append_log(f"[server] process exited with code {proc.returncode}")


def _kill_current(reason: str = "") -> None:
    """Kill the entire process group of the current run, if any."""
    global _proc
    with _state_lock:
        proc = _proc
    if proc is None:
        return
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        # Give it a moment, then hard-kill.
        for _ in range(20):
            if proc.poll() is not None:
                break
            time.sleep(0.1)
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
    if reason:
        _append_log(f"[server] previous run killed ({reason})")


def _viser_ready() -> bool:
    """True if something is listening on the viser port (reconstruction is viewable).

    A bare TCP connect is the reliable readiness signal (viser's HTTP does not answer a
    plain GET cleanly). The connect-then-close makes viser log a websocket-handshake
    traceback, which is suppressed in `_reader_thread` so the run log stays readable.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.25)
        return s.connect_ex(("127.0.0.1", VISER_PORT)) == 0


# Streaming mode's per-frame cost grows with the KV cache and OOM-kills on MPS
# (see REPORT.md, Stage A; and Phase 3: even 40 frames of portrait 518x518 got
# SIGKILLed at 80%). Streaming is only proven for tiny inputs, so anything above
# ~16 sampled frames runs windowed with SMALL windows (w16 at 518x518 thrashed;
# w8 is stable at ~2.3 s/frame).
WINDOWED_THRESHOLD = 16
WINDOW_SIZE = 8
OVERLAP_SIZE = 2


# Resolve ffprobe by absolute path: apps launched from Finder get a bare launchd PATH
# (/usr/bin:/bin:...) that does not include Homebrew, so a bare "ffprobe" fails there.
FFPROBE = (shutil.which("ffprobe")
           or next((p for p in ("/opt/homebrew/bin/ffprobe", "/usr/local/bin/ffprobe")
                    if os.path.exists(p)), None))


def _estimate_sampled_frames(path: Path, fps: int) -> int | None:
    """duration * fps, rough count of frames demo.py will sample. None if unknown."""
    if FFPROBE:
        try:
            out = subprocess.run(
                [FFPROBE, "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=nokey=1:noprint_wrappers=1", str(path)],
                capture_output=True, text=True, timeout=20,
            )
            return int(float(out.stdout.strip()) * fps)
        except Exception:
            pass
    # Fallback: read duration with OpenCV (no ffmpeg binaries needed).
    try:
        import cv2
        cap = cv2.VideoCapture(str(path))
        try:
            n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
            src_fps = cap.get(cv2.CAP_PROP_FPS) or 0
        finally:
            cap.release()
        if n > 0 and src_fps > 0:
            return int(n / src_fps * fps)
    except Exception:
        pass
    return None


# ── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(title="Lingbot-Desktop")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((WEB / "index.html").read_text())


@app.get("/health")
def health() -> JSONResponse:
    return JSONResponse({
        "checkpoint_present": CHECKPOINT.exists(),
        "checkpoint_path": str(CHECKPOINT),
        "demo_present": DEMO.exists(),
        "python": PYTHON,
        "viser_port": VISER_PORT,
    })


@app.post("/run")
async def run(
    video: UploadFile = File(...),
    fps: int = Form(10),
    mask_sky: bool = Form(False),
    keyframe_interval: str = Form(""),      # "" = auto
    rotate_cw90: bool = Form(False),
    camera_num_iterations: int = Form(4),
) -> JSONResponse:
    global _proc, _log_lines

    if not CHECKPOINT.exists():
        return JSONResponse({"ok": False, "error": f"Checkpoint missing at {CHECKPOINT}"}, status_code=400)

    # Stop any prior run and clear the previous log + progress.
    _kill_current("new run requested")
    with _state_lock:
        _log_lines = []
        _run_meta.update({"running": False, "returncode": None})
        _progress.clear()
        _progress.update(_PROGRESS_IDLE)
        _progress.update({"stage": "extract", "label": "Preparing"})
        _expected_exports.update({"ply": None, "splat": None})

    # Save the uploaded bytes (browsers never expose the real local path).
    safe_name = os.path.basename(video.filename or "input.mp4").replace(" ", "_")
    if not safe_name:
        safe_name = "input.mp4"
    dest = UPLOADS / safe_name
    data = await video.read()
    dest.write_bytes(data)

    # Build the command. Always --use_sdpa; never --compile. Always --offload_to_cpu
    # (keeps per-frame predictions off the GPU, required for anything but tiny clips).
    cmd = [
        PYTHON, "-u", str(DEMO),
        "--model_path", str(CHECKPOINT),
        "--video_path", str(dest),
        "--use_sdpa",
        "--offload_to_cpu",
        "--auto_export",
        "--port", str(VISER_PORT),
        "--fps", str(int(fps)),
        "--camera_num_iterations", str(int(camera_num_iterations)),
    ]
    # Auto-export writes results/<stem>.ply and results/<stem>_splat.ply.
    stem = os.path.splitext(safe_name)[0]
    with _state_lock:
        _expected_exports["ply"] = str(ROOT / "results" / f"{stem}.ply")
        _expected_exports["splat"] = str(ROOT / "results" / f"{stem}_splat.ply")

    # Pick mode by estimated frame count. Streaming is only safe for tiny inputs;
    # anything larger (or UNKNOWN, the safe default) runs windowed, because streaming
    # OOM-kills on MPS as the KV cache grows.
    est = _estimate_sampled_frames(dest, int(fps))
    if est is not None and est <= WINDOWED_THRESHOLD:
        _append_log(f"[server] ~{est} sampled frames → streaming mode")
    else:
        cmd += ["--mode", "windowed",
                "--window_size", str(WINDOW_SIZE),
                "--overlap_size", str(OVERLAP_SIZE)]
        shown = est if est is not None else "unknown"
        _append_log(f"[server] ~{shown} sampled frames → windowed mode "
                    f"(window={WINDOW_SIZE}, overlap={OVERLAP_SIZE})")

    if mask_sky:
        cmd.append("--mask_sky")
    ki = keyframe_interval.strip()
    if ki:
        cmd += ["--keyframe_interval", str(int(ki))]
    if rotate_cw90:
        cmd.append("--rotate_clockwise_90")

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    # Safety net for the app: let any stray unsupported MPS op fall back to CPU
    # rather than crash a user's run. (The compatibility gate measured CLEAN MPS
    # separately, with fallback OFF.)
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

    _append_log(f"[server] launching: {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd, cwd=str(ROOT),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        start_new_session=True,  # own process group → killpg on rerun
        env=env, bufsize=0,
    )
    with _state_lock:
        _proc = proc
        _run_meta.update({
            "running": True, "returncode": None, "started_at": time.time(),
            "cmd": " ".join(cmd), "video": safe_name,
        })
    threading.Thread(target=_reader_thread, args=(proc,), daemon=True).start()

    return JSONResponse({"ok": True, "video": safe_name, "cmd": " ".join(cmd)})


@app.post("/stop")
def stop() -> JSONResponse:
    _kill_current("stop requested")
    # Reset the parsed scene state, otherwise /status keeps reporting the old run's
    # stage ("ready") and the UI immediately bounces back to a dead viewer.
    with _state_lock:
        _progress.clear()
        _progress.update(_PROGRESS_IDLE)
    return JSONResponse({"ok": True})


@app.get("/logs")
def logs(offset: int = 0) -> JSONResponse:
    with _state_lock:
        total = len(_log_lines)
        chunk = _log_lines[offset:] if offset < total else []
        running = _run_meta["running"]
        rc = _run_meta["returncode"]
    return JSONResponse({
        "lines": chunk,
        "next_offset": total,
        "running": running,
        "returncode": rc,
        "viser_ready": _viser_ready(),
    })


def _exports_on_disk(started_at: float | None) -> dict:
    """Expected export paths that actually exist (and postdate this run)."""
    out = {}
    with _state_lock:
        expected = dict(_expected_exports)
    for kind, path in expected.items():
        ok = None
        if path and os.path.exists(path):
            if started_at is None or os.path.getmtime(path) >= started_at - 5:
                ok = path
        out[kind] = ok
    return out


@app.get("/status")
def status() -> JSONResponse:
    with _state_lock:
        running = _run_meta["running"]
        rc = _run_meta["returncode"]
        started = _run_meta["started_at"]
        video = _run_meta.get("video")
        progress = dict(_progress)
    return JSONResponse({
        "running": running,
        "returncode": rc,
        "elapsed": (time.time() - started) if started else None,
        "video": video,
        "progress": progress,
        "exports": _exports_on_disk(started),
        "viser_ready": _viser_ready(),
        "viser_url": f"http://localhost:{VISER_PORT}",
    })


@app.post("/save_export")
def save_export(kind: str = "splat") -> JSONResponse:
    """Copy the latest export of `kind` (ply | splat) into ~/Downloads."""
    if kind not in ("ply", "splat"):
        return JSONResponse({"ok": False, "error": "kind must be ply or splat"}, status_code=400)
    with _state_lock:
        started = _run_meta["started_at"]
    src = _exports_on_disk(started).get(kind)
    if not src:
        return JSONResponse({"ok": False, "error": "No export available yet"}, status_code=409)
    dest = os.path.join(os.path.expanduser("~/Downloads"), os.path.basename(src))
    shutil.copy2(src, dest)
    return JSONResponse({"ok": True, "path": dest})


@app.post("/reveal_path")
def reveal_path(path: str = Form(...)) -> JSONResponse:
    """Reveal a file in Finder. Restricted to results/ and ~/Downloads."""
    p = os.path.abspath(os.path.expanduser(path))
    allowed = (str(ROOT / "results"), os.path.expanduser("~/Downloads"))
    if not any(p.startswith(a) for a in allowed):
        return JSONResponse({"ok": False, "error": "path not allowed"}, status_code=400)
    subprocess.Popen(["open", "-R", p] if os.path.isfile(p) else ["open", p])
    return JSONResponse({"ok": True})


@app.get("/stream")
async def stream():
    """Server-Sent Events: push new log lines + a periodic status frame."""
    async def gen():
        sent = 0
        last_status = 0.0
        # Replay whatever's already buffered so a late subscriber isn't blank.
        while True:
            with _state_lock:
                total = len(_log_lines)
                new = _log_lines[sent:total]
                running = _run_meta["running"]
                rc = _run_meta["returncode"]
            for ln in new:
                yield f"event: log\ndata: {ln}\n\n"
            sent = total

            now = time.time()
            if now - last_status > 1.0:
                last_status = now
                ready = _viser_ready()
                yield (
                    "event: status\n"
                    f"data: {{\"running\": {str(running).lower()}, "
                    f"\"returncode\": {('null' if rc is None else rc)}, "
                    f"\"viser_ready\": {str(ready).lower()}}}\n\n"
                )
            await asyncio.sleep(0.3)

    return StreamingResponse(gen(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    })


@app.post("/reveal")
def reveal() -> JSONResponse:
    """Open Finder at the uploads folder (where demo.py writes extracted frames)."""
    target = str(UPLOADS)
    try:
        subprocess.Popen(["open", target])
        return JSONResponse({"ok": True, "path": target})
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=API_PORT, log_level="info")
