#!/usr/bin/env bash
#
# Lingbot-Desktop installer (Apple Silicon macOS).
# Copyright 2026 Don Allen III. Licensed under the Apache License, Version 2.0.
#
# Conservative by design: it DETECTS Homebrew / ffmpeg / a Python 3.10 toolchain
# and ASKS before installing anything. It never installs FlashInfer or kaolin and
# never builds CUDA extensions. PyTorch comes from the default PyPI index (the
# Apple-Silicon / MPS wheels), never a CUDA index.
#
# You are encouraged to read this file before running it. The README lists the
# equivalent manual steps if you would rather not run a piped script.
#
# Usage (piped):
#   curl -fsSL https://raw.githubusercontent.com/donalleniii/lingbot-desktop-mac/main/install.sh | bash
# Usage (after cloning the repo):
#   ./install.sh
#
# Advanced / testing env overrides:
#   LINGBOT_REPO_URL         git URL to clone this app repo from (piped mode)
#   LINGBOT_DIR              install location (default: ~/Projects/lingbot-desktop)
#   LINGBOT_ASSUME_YES=1     auto-confirm prompts (non-interactive)
#   LINGBOT_SKIP_CHECKPOINT=1 skip the ~4.6 GB checkpoint download

set -euo pipefail

# ---- constants --------------------------------------------------------------
REPO_URL="${LINGBOT_REPO_URL:-https://github.com/donalleniii/lingbot-desktop-mac.git}"
INSTALL_DIR="${LINGBOT_DIR:-$HOME/Projects/lingbot-desktop}"
UPSTREAM_URL="https://github.com/Robbyant/lingbot-map.git"
UPSTREAM_COMMIT="7ae07810ddac6f449f856ca0f6260ab3e1dcaa84"
CKPT_URL="https://huggingface.co/robbyant/lingbot-map/resolve/main/lingbot-map-long.pt"
CKPT_SHA256="832bc82cbae0bc9bbe946ef5ee1f7226abd8c0e183ccf8beddbb3d133576f409"
PYTHON_VERSION="3.10"
PATCH_NAME="lingbot-map-mps-and-viewer.patch"

# ---- ui helpers -------------------------------------------------------------
bold() { printf '\n\033[1m==> %s\033[0m\n' "$1"; }
info() { printf '    %s\n' "$1"; }
warn() { printf '\033[33m !  %s\033[0m\n' "$1"; }
die()  { printf '\033[31mError: %s\033[0m\n' "$1" >&2; exit 1; }

confirm() {
  # confirm "question" -> 0 for yes, 1 for no. Reads from the terminal even when
  # the script itself is piped from curl. No tty and no ASSUME_YES => treated as no.
  if [ "${LINGBOT_ASSUME_YES:-0}" = "1" ]; then return 0; fi
  local ans=""
  if [ -r /dev/tty ]; then
    printf '%s [y/N] ' "$1" > /dev/tty
    read -r ans < /dev/tty || ans=""
  else
    return 1
  fi
  case "$ans" in
    [yY] | [yY][eE][sS]) return 0 ;;
    *) return 1 ;;
  esac
}

# ---- 0. platform ------------------------------------------------------------
[ "$(uname -s)" = "Darwin" ] || die "This installer targets macOS."
if [ "$(uname -m)" != "arm64" ]; then
  warn "This does not look like Apple Silicon (arm64). The build is tuned for M-series Macs."
fi

# ---- 1. system tooling (detect, ask before installing) ----------------------
bold "Checking system tools"

HAS_BREW=0
if command -v brew >/dev/null 2>&1; then HAS_BREW=1; info "Homebrew: found"; else warn "Homebrew: not found"; fi

if command -v ffprobe >/dev/null 2>&1 && command -v ffmpeg >/dev/null 2>&1; then
  info "ffmpeg/ffprobe: found"
else
  warn "ffmpeg/ffprobe not found (used to read video duration for frame estimates)."
  if [ "$HAS_BREW" = "1" ]; then
    if confirm "Install ffmpeg via 'brew install ffmpeg' now?"; then
      brew install ffmpeg
    else
      die "ffmpeg is required. Install it (brew install ffmpeg) and re-run."
    fi
  else
    info "Install Homebrew first (https://brew.sh), then: brew install ffmpeg"
    die "ffmpeg is required and Homebrew is not available to install it."
  fi
fi

# uv provisions Python 3.10 and the venv without touching the system Python.
if command -v uv >/dev/null 2>&1; then
  info "uv: found"
else
  warn "uv not found (used to provision Python ${PYTHON_VERSION} and the venv)."
  if confirm "Install uv now (user-space, no sudo, via the official installer)?"; then
    curl -fsSL https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
    command -v uv >/dev/null 2>&1 || die "uv installed but is not on PATH; open a new shell and re-run."
  else
    die "This installer uses uv for Python ${PYTHON_VERSION}. Install it (https://docs.astral.sh/uv/) or follow the manual steps in the README."
  fi
fi

# ---- 2. get this app repo (use local checkout, else clone) ------------------
SELF_DIR=""
if [ -n "${BASH_SOURCE:-}" ] && [ "${BASH_SOURCE[0]:-bash}" != "bash" ]; then
  SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi

if [ -n "$SELF_DIR" ] && [ -f "$SELF_DIR/patch/$PATCH_NAME" ] && [ -f "$SELF_DIR/requirements-lock.txt" ]; then
  INSTALL_DIR="$SELF_DIR"
  bold "Using existing checkout at $INSTALL_DIR"
else
  bold "Fetching the app repository"
  if [ -d "$INSTALL_DIR/.git" ]; then
    info "Repo already at $INSTALL_DIR; pulling latest."
    git -C "$INSTALL_DIR" pull --ff-only || warn "Could not fast-forward; using the existing checkout."
  elif [ -e "$INSTALL_DIR" ] && [ -n "$(ls -A "$INSTALL_DIR" 2>/dev/null || true)" ]; then
    die "$INSTALL_DIR exists and is not a git checkout. Move it aside or set LINGBOT_DIR."
  else
    info "Cloning $REPO_URL -> $INSTALL_DIR"
    git clone "$REPO_URL" "$INSTALL_DIR"
  fi
fi
cd "$INSTALL_DIR" || die "Cannot cd into $INSTALL_DIR"
PATCH="$INSTALL_DIR/patch/$PATCH_NAME"

# ---- 3. clone upstream Lingbot-Map at the pinned commit, apply patches -------
bold "Cloning Lingbot-Map (upstream) at pinned commit ${UPSTREAM_COMMIT:0:12}"
if [ -d app/.git ]; then
  CUR="$(git -C app rev-parse HEAD 2>/dev/null || echo none)"
  if [ "$CUR" = "$UPSTREAM_COMMIT" ]; then
    info "app/ already at the pinned commit."
  else
    warn "app/ is at $CUR (expected $UPSTREAM_COMMIT)."
    if confirm "Remove app/ and re-clone upstream at the pinned commit?"; then
      rm -rf app
    else
      die "Cannot guarantee the patch applies to a different commit. Aborting."
    fi
  fi
fi
if [ ! -d app/.git ]; then
  git clone "$UPSTREAM_URL" app
  git -C app checkout --quiet "$UPSTREAM_COMMIT"
fi

bold "Applying Mac/MPS patches"
if git -C app apply --reverse --check "$PATCH" >/dev/null 2>&1; then
  info "Patches already applied."
elif git -C app apply --check "$PATCH" >/dev/null 2>&1; then
  git -C app apply "$PATCH"
  info "Patches applied (demo.py, rope.py, point_cloud_viewer.py)."
else
  die "Patch does not apply cleanly to upstream $UPSTREAM_COMMIT. Aborting rather than guessing."
fi
cp "$INSTALL_DIR/patch/presentation.py" app/lingbot_map/vis/presentation.py
info "Installed presentation.py overlay."

# ---- 4. venv + pinned dependencies ------------------------------------------
bold "Creating the Python ${PYTHON_VERSION} virtual environment (.venv)"
if [ -x .venv/bin/python ]; then
  info ".venv already exists."
else
  uv venv --python "$PYTHON_VERSION" .venv
fi

bold "Installing pinned dependencies"
info "Default PyPI = Apple-Silicon (MPS) PyTorch wheels. No CUDA index, no FlashInfer, no kaolin."
uv pip install --python "$INSTALL_DIR/.venv/bin/python" -r requirements-lock.txt
# Register the patched package without disturbing the pinned dependency set.
uv pip install --python "$INSTALL_DIR/.venv/bin/python" --no-deps -e app
info "Dependencies installed."

# ---- 5. model checkpoint ----------------------------------------------------
bold "Model checkpoint"
cat <<'NOTE'
    The reconstruction checkpoint (lingbot-map-long.pt, ~4.63 GB) is downloaded
    from Hugging Face: robbyant/lingbot-map. It is NOT part of this repository
    and carries its OWN license terms, which may be more restrictive than this
    project's Apache-2.0 code (the model lineage includes VGGT, which is
    non-commercial). Review the checkpoint's license on Hugging Face before use.
NOTE

mkdir -p checkpoints
CKPT="checkpoints/lingbot-map-long.pt"

verify_ckpt() {
  [ -f "$CKPT" ] || return 1
  local got
  got="$(shasum -a 256 "$CKPT" | awk '{print $1}')"
  [ "$got" = "$CKPT_SHA256" ]
}

if [ "${LINGBOT_SKIP_CHECKPOINT:-0}" = "1" ]; then
  warn "LINGBOT_SKIP_CHECKPOINT=1 set; skipping checkpoint download."
elif verify_ckpt; then
  info "Checkpoint already present and sha256 verified; skipping download."
else
  [ -f "$CKPT" ] && warn "Existing checkpoint failed sha256; it will be re-downloaded."
  if confirm "Download the ~4.63 GB checkpoint now?"; then
    curl -fL --retry 3 -o "$CKPT.part" "$CKPT_URL"
    mv "$CKPT.part" "$CKPT"
    verify_ckpt || die "Downloaded checkpoint sha256 mismatch. Delete $CKPT and retry."
    info "Checkpoint downloaded and sha256 verified."
  else
    warn "Skipped. Download it later with:"
    info "curl -fL -o \"$CKPT\" \"$CKPT_URL\""
  fi
fi

# ---- 6. finish --------------------------------------------------------------
chmod +x launch.command install.sh 2>/dev/null || true

bold "Done."
info "Launch it:   cd \"$INSTALL_DIR\" && ./launch.command"
info "That starts the server and opens http://localhost:8000."
info "Drop a video into the window, then click Create 3D Scene."
info "Capture tip: translate the camera THROUGH the scene; avoid pure rotations."
