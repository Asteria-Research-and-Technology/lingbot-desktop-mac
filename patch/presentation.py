# Copyright 2026 Don Allen III
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# New file authored for Lingbot-Desktop (a Mac-native wrapper around Lingbot-Map).
# Not part of upstream Lingbot-Map; the installer copies it into lingbot_map/vis/.
"""Presentation layer for the Mac wrapper: scene upright alignment, orientation
caching, and the playback control strip served into the viser client.

Everything here is additive; the reconstruction pipeline is untouched.
"""

import http.server
import json
import os
import threading
import time
import urllib.parse

import numpy as np

# numpy on macOS Accelerate emits spurious matmul RuntimeWarnings for some shapes;
# results are exact, so keep the viewer log clean.
np.seterr(all="ignore")

TARGET_UP = np.array([0.0, -1.0, 0.0])  # the viewer's established vertical (bird's-eye = Top(-Y))


# ---------------------------------------------------------------------------
# Upright estimation
# ---------------------------------------------------------------------------

def _rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rodrigues rotation taking unit vector a onto unit vector b."""
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    c = float(np.dot(a, b))
    if c > 1.0 - 1e-9:
        return np.eye(3)
    if c < -1.0 + 1e-9:
        # 180 degrees: rotate about any axis orthogonal to a.
        axis = np.cross(a, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, np.array([0.0, 0.0, 1.0]))
        axis /= np.linalg.norm(axis)
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        return np.eye(3) + 2.0 * (K @ K)
    axis = np.cross(a, b)
    s = np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / (s * s))


def estimate_up(pc_list, cam_dict, max_points: int = 60000):
    """Estimate the world up direction (toward the sky).

    Primary signal: mean camera up (-R[:, 1] in the OpenCV c2w convention).
    Refinement: RANSAC plane fit on the low band of points; adopt its normal when it
    broadly agrees with the camera estimate. Deterministic (seeded).
    Returns (up unit vector, info dict).
    """
    ups = [-np.asarray(R)[:, 1] for R in cam_dict.get("R", [])]
    if not ups:
        return TARGET_UP.copy(), {"source": "fallback"}
    u_cam = np.mean(ups, axis=0)
    u_cam /= (np.linalg.norm(u_cam) + 1e-12)
    info = {"source": "camera", "cam_up": u_cam.tolist()}

    # Gather a subsample of points.
    chunks = []
    for pc in pc_list:
        p = np.asarray(pc).reshape(-1, 3)
        if len(p):
            stride = max(1, len(p) * len(pc_list) // max_points)
            chunks.append(p[::stride])
    if not chunks:
        return u_cam, info
    P = np.concatenate(chunks, axis=0)
    P = P[np.isfinite(P).all(axis=1)]
    if len(P) > max_points:
        P = P[:: max(1, len(P) // max_points)]
    if len(P) < 500:
        return u_cam, info

    # Low band along the camera-up axis (ground candidates).
    h = P @ u_cam
    lo, hi = np.percentile(h, [2, 98])
    scale = float(hi - lo) or 1.0
    band = P[h < np.percentile(h, 30)]
    if len(band) < 300:
        return u_cam, info

    rng = np.random.default_rng(0)
    thresh = 0.012 * scale
    best_n, best_inliers = None, 0
    for _ in range(250):
        idx = rng.choice(len(band), 3, replace=False)
        p0, p1, p2 = band[idx]
        n = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n = n / norm
        d = np.abs((band - p0) @ n)
        inliers = int((d < thresh).sum())
        if inliers > best_inliers:
            best_inliers, best_n = inliers, n

    if best_n is not None:
        n = best_n if float(np.dot(best_n, u_cam)) >= 0 else -best_n
        agree = float(np.dot(n, u_cam))
        ratio = best_inliers / len(band)
        info.update({"plane_up": n.tolist(), "plane_agreement": agree,
                     "plane_inlier_ratio": round(ratio, 3)})
        if agree > np.cos(np.deg2rad(40)) and ratio > 0.22:
            info["source"] = "ground_plane"
            return n, info
    return u_cam, info


def orient_scene(pc_list, cam_dict, cache_path: str | None):
    """Rotate points and cameras (in place) so the scene loads upright and level.

    The rigid rotation maps the estimated up direction onto the viewer's vertical
    axis, pivoting about the camera centroid. Cached to `cache_path` so the same
    scene always reloads in the same orientation.
    Returns (R 3x3, center 3, info dict).
    """
    R, center, info = None, None, {}
    if cache_path and os.path.exists(cache_path):
        try:
            data = json.load(open(cache_path))
            R = np.array(data["R"], dtype=np.float64)
            center = np.array(data["center"], dtype=np.float64)
            info = {"source": "cache", "path": cache_path}
        except Exception:
            R = None

    if R is None:
        ts = [np.asarray(t, dtype=np.float64) for t in cam_dict.get("t", [])]
        center = np.mean(ts, axis=0) if ts else np.zeros(3)
        up, info = estimate_up(pc_list, cam_dict)
        R = _rotation_between(up, TARGET_UP)
        if cache_path:
            try:
                os.makedirs(os.path.dirname(cache_path), exist_ok=True)
                json.dump({"R": R.tolist(), "center": center.tolist(), "info": info},
                          open(cache_path, "w"), indent=1)
            except Exception as e:
                print(f"[presentation] orientation cache write failed: {e!r}")

    apply_orientation(pc_list, cam_dict, R, center)
    return R, center, info


def apply_orientation(pc_list, cam_dict, R: np.ndarray, center: np.ndarray) -> None:
    """Apply p' = R (p - c) + c to points; R' = R Rc, t' = R (t - c) + c to cameras."""
    for i, pc in enumerate(pc_list):
        p = np.asarray(pc, dtype=np.float32)
        shp = p.shape
        flat = p.reshape(-1, 3)
        flat = (flat - center) @ R.T + center
        pc_list[i] = flat.reshape(shp).astype(np.float32)
    if cam_dict:
        n = len(cam_dict.get("R", []))
        for i in range(n):
            cam_dict["R"][i] = R @ np.asarray(cam_dict["R"][i], dtype=np.float64)
            cam_dict["t"][i] = R @ (np.asarray(cam_dict["t"][i], dtype=np.float64) - center) + center


def save_orientation(cache_path: str, R: np.ndarray, center: np.ndarray, info: dict) -> None:
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    json.dump({"R": np.asarray(R).tolist(), "center": np.asarray(center).tolist(),
               "info": info}, open(cache_path, "w"), indent=1)


# ---------------------------------------------------------------------------
# Playback control API + bottom strip (served into the viser client)
# ---------------------------------------------------------------------------

STRIP_JS_TEMPLATE = r"""
(function () {
  if (window.__lingbotStrip) return;
  window.__lingbotStrip = true;
  var API = location.protocol + '//' + location.hostname + ':__PORT__';
  var DARK = window.matchMedia && matchMedia('(prefers-color-scheme: dark)').matches;
  var ink = DARK ? '#f2f4f8' : '#1d1d1f';
  var glass = DARK ? 'rgba(24,26,32,.68)' : 'rgba(250,250,252,.72)';
  var glassLine = DARK ? 'rgba(255,255,255,.16)' : 'rgba(0,0,0,.10)';
  var css = document.createElement('style');
  css.textContent = `
  .lb-el { font: 500 12px/1 -apple-system, BlinkMacSystemFont, sans-serif; color: ${ink};
    user-select: none; -webkit-user-select: none; }
  .lb-glass { background: ${glass}; -webkit-backdrop-filter: blur(18px) saturate(160%);
    backdrop-filter: blur(18px) saturate(160%); border-radius: 14px;
    box-shadow: inset 0 1px 0 ${DARK ? 'rgba(255,255,255,.16)' : 'rgba(255,255,255,.85)'},
      0 8px 28px rgba(0,0,0,${DARK ? '.45' : '.14'}), 0 0 0 1px ${glassLine}; }
  .lb-fade { transition: opacity .55s ease; }
  body.lb-idle .lb-fade { opacity: 0; pointer-events: none; }
  .lb-btn { border: 0; cursor: pointer; color: ${ink}; border-radius: 8px;
    background: ${DARK ? 'rgba(255,255,255,.10)' : 'rgba(0,0,0,.06)'};
    padding: 7px 11px; font: inherit; }
  .lb-btn:hover { background: ${DARK ? 'rgba(255,255,255,.20)' : 'rgba(0,0,0,.12)'}; }
  .lb-btn.on { background: #0a84ff; color: #fff; }
  input.lb-range { -webkit-appearance: none; appearance: none; height: 4px; border-radius: 2px;
    background: ${DARK ? 'rgba(255,255,255,.24)' : 'rgba(0,0,0,.18)'}; outline: none; margin: 0; }
  input.lb-range::-webkit-slider-thumb { -webkit-appearance: none; width: 13px; height: 13px;
    border-radius: 50%; background: #fff; box-shadow: 0 1px 4px rgba(0,0,0,.45); cursor: pointer; }

  /* vignette overlay above canvas, below controls; variant follows the live
     theme toggle via body.lb-dark (not just the OS preference at load) */
  #lb-vignette { position: fixed; inset: 0; z-index: 900; pointer-events: none;
    background: radial-gradient(ellipse at center, transparent 42%,
      rgba(60,64,72,.10) 100%); }
  body.lb-dark #lb-vignette {
    background: radial-gradient(ellipse at center, transparent 42%,
      rgba(0,0,0,.34) 100%); }

  /* navigation gizmo, upper-left: shrinks at rest instead of hiding */
  #lb-gizmo { position: fixed; top: 14px; left: 14px; z-index: 2001; width: 148px; height: 148px;
    transition: transform .45s ease, opacity .45s ease; transform-origin: top left; cursor: grab; }
  body.lb-idle #lb-gizmo { transform: scale(.52); opacity: .72; }
  #lb-gizmo svg { width: 100%; height: 100%; display: block; }
  #lb-gizmo .knob { cursor: pointer; }
  #lb-gizmo text { font: 700 11px -apple-system, sans-serif; pointer-events: none; }
  #lb-gizmo-extra { position: fixed; top: 166px; left: 14px; z-index: 2001; display: flex; gap: 6px; }

  /* orbit + point cluster, upper-right */
  #lb-cluster { position: fixed; top: 14px; right: 14px; z-index: 2001; width: 212px;
    padding: 12px 14px; display: flex; flex-direction: column; gap: 10px; }
  #lb-cluster .row { display: flex; align-items: center; gap: 8px; }
  #lb-cluster .row label { width: 58px; flex: none; opacity: .75; font-size: 11px; }
  #lb-cluster .row input { flex: 1; }
  #lb-cluster .seg { display: flex; flex: 1; gap: 4px; }
  #lb-cluster .seg .lb-btn { flex: 1; padding: 6px 4px; font-size: 11px; }
  #lb-cluster hr { border: 0; border-top: 1px solid ${glassLine}; margin: 1px 0; }
  #lb-icons { display: flex; gap: 6px; justify-content: flex-end; }
  #lb-icons .lb-btn { padding: 7px 9px; }
  #lb-icons svg { display: block; width: 15px; height: 15px; fill: none; stroke: currentColor;
    stroke-width: 1.6; stroke-linecap: round; stroke-linejoin: round; }

  /* timeline, bottom */
  #lb-strip { position: fixed; left: 12px; right: 12px; bottom: 10px; z-index: 2000;
    display: flex; align-items: center; gap: 12px; padding: 9px 14px;
    transition: opacity .55s ease, transform .55s ease; }
  #lb-strip.lb-recede, body.lb-idle #lb-strip { opacity: 0; transform: translateY(14px);
    pointer-events: none; }
  #lb-seek { flex: 1; }
  #lb-time { min-width: 128px; text-align: center; font-variant-numeric: tabular-nums; opacity: .85; }
  #lb-bubble { position: fixed; z-index: 2002; padding: 4px 9px; border-radius: 8px;
    font: 600 11px -apple-system, sans-serif; transform: translate(-50%, -130%);
    display: none; pointer-events: none; }
  #lb-thumb { position: fixed; z-index: 2002; width: 132px; border-radius: 10px;
    transform: translate(-50%, -112%); display: none; pointer-events: none;
    box-shadow: 0 6px 22px rgba(0,0,0,.45), 0 0 0 1px ${glassLine}; }
  #lb-adv { width: 100%; text-align: center; font-size: 11px; opacity: .85; }

  #lb-toast { position: fixed; bottom: 64px; left: 50%; transform: translateX(-50%);
    z-index: 2003; padding: 9px 18px; border-radius: 999px; font-size: 12px;
    opacity: 0; transition: opacity .3s; pointer-events: none; }
  `;
  document.head.appendChild(css);

  function el(tag, id, cls, html) {
    var e = document.createElement(tag);
    if (id) e.id = id;
    e.className = 'lb-el ' + (cls || '');
    if (html !== undefined) e.innerHTML = html;
    document.body.appendChild(e);
    return e;
  }
  function cmd(op, v) {
    fetch(API + '/cmd?op=' + op + (v === undefined ? '' : '&v=' + encodeURIComponent(v)))
      .catch(function () {});
  }

  el('div', 'lb-vignette');
  var uiDark = DARK;
  document.body.classList.toggle('lb-dark', uiDark);
  cmd('bg', uiDark ? 'dark' : 'light');

  /* ---------- auto-hide manager ---------- */
  var idleTimer = null, stripReleaseAt = 0;
  function wake() {
    document.body.classList.remove('lb-idle');
    if (Date.now() - stripReleaseAt > 900) {
      var st = document.getElementById('lb-strip');
      if (st) st.classList.remove('lb-recede');
    }
    clearTimeout(idleTimer);
    idleTimer = setTimeout(function () { document.body.classList.add('lb-idle'); }, 2200);
  }
  window.addEventListener('mousemove', wake, { passive: true });
  window.addEventListener('pointerdown', wake, { passive: true });
  wake();

  /* ---------- navigation gizmo ---------- */
  var gz = el('div', 'lb-gizmo');
  var GS = 148, GC = GS / 2, GR = 56;
  var AX = [
    { a: [1, 0, 0], n: 'right', l: 'X', c: '#e5484d' },
    { a: [-1, 0, 0], n: 'left', l: 'X', c: '#e5484d', neg: 1 },
    { a: [0, -1, 0], n: 'top', l: 'Y', c: '#46a758' },
    { a: [0, 1, 0], n: 'bottom', l: 'Y', c: '#46a758', neg: 1 },
    { a: [0, 0, 1], n: 'front', l: 'Z', c: '#3e63dd' },
    { a: [0, 0, -1], n: 'back', l: 'Z', c: '#3e63dd', neg: 1 },
  ];
  var camQ = [1, 0, 0, 0];
  function qmatT(q) { /* transpose of c2w rotation from wxyz quat */
    var w = q[0], x = q[1], y = q[2], z = q[3];
    return [
      [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)],
      [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)],
      [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)],
    ];
  }
  function drawGizmo() {
    var R = qmatT(camQ);
    var pts = AX.map(function (ax) {
      var v = ax.a;
      return {
        ax: ax,
        x: GC + GR * (R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2]),
        y: GC + GR * (R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2]),
        z: R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2],
      };
    });
    pts.sort(function (a, b) { return b.z - a.z; });
    var s = '<svg viewBox="0 0 ' + GS + ' ' + GS + '">';
    s += '<circle cx="' + GC + '" cy="' + GC + '" r="' + (GR + 15) + '" fill="' +
      (DARK ? 'rgba(20,22,28,.42)' : 'rgba(250,250,252,.5)') + '" stroke="' + glassLine + '"/>';
    pts.forEach(function (p) {
      if (!p.ax.neg) {
        s += '<line x1="' + GC + '" y1="' + GC + '" x2="' + p.x + '" y2="' + p.y +
          '" stroke="' + p.ax.c + '" stroke-opacity="' + (p.z > 0 ? .35 : .9) +
          '" stroke-width="2"/>';
      }
    });
    pts.forEach(function (p) {
      var r = p.z > 0 ? 7 : 8.5;
      var fill = p.ax.neg
        ? (DARK ? 'rgba(30,32,40,.9)' : 'rgba(255,255,255,.92)')
        : p.ax.c;
      s += '<g class="knob" data-snap="' + p.ax.n + '">' +
        '<circle cx="' + p.x + '" cy="' + p.y + '" r="' + r + '" fill="' + fill +
        '" stroke="' + p.ax.c + '" stroke-width="1.6" opacity="' + (p.z > 0 ? .55 : 1) + '"/>';
      if (!p.ax.neg) {
        s += '<text x="' + p.x + '" y="' + (p.y + 3.6) + '" text-anchor="middle" fill="#fff">' +
          p.ax.l + '</text>';
      }
      s += '</g>';
    });
    s += '<circle class="knob" data-snap="home" cx="' + GC + '" cy="' + GC +
      '" r="6.5" fill="' + (DARK ? '#e8eaf0' : '#3c3f46') + '" opacity=".9"/>';
    s += '</svg>';
    gz.innerHTML = s;
  }
  drawGizmo();
  var gzDrag = null;
  gz.addEventListener('pointerdown', function (e) {
    var k = e.target.closest ? e.target.closest('.knob') : null;
    if (k) { cmd('snap', k.getAttribute('data-snap')); return; }
    gzDrag = { x: e.clientX, y: e.clientY };
    gz.setPointerCapture(e.pointerId);
  });
  gz.addEventListener('pointermove', function (e) {
    if (!gzDrag) return;
    var dx = e.clientX - gzDrag.x, dy = e.clientY - gzDrag.y;
    gzDrag = { x: e.clientX, y: e.clientY };
    cmd('orbit_by', (-dx * 0.55).toFixed(2) + ',' + (-dy * 0.45).toFixed(2));
  });
  gz.addEventListener('pointerup', function () { gzDrag = null; });
  var extra = el('div', 'lb-gizmo-extra', 'lb-fade');
  extra.innerHTML = '<button class="lb-btn lb-el" data-snap="first" title="First camera view">' +
    '&#9635;</button><button class="lb-btn lb-el" data-snap="center" title="Look at scene center">&#8982;</button>';
  extra.addEventListener('click', function (e) {
    var b = e.target.closest('button');
    if (b) cmd('snap', b.getAttribute('data-snap'));
  });

  /* ---------- upper-right cluster ---------- */
  var cluster = el('div', 'lb-cluster', 'lb-glass lb-fade');
  cluster.innerHTML =
    '<div class="row"><label>Auto-orbit</label><div class="seg">' +
    '<button id="lb-orbit" class="lb-btn">On</button></div></div>' +
    '<div class="row"><label>Mode</label><div class="seg">' +
    '<button id="lb-mode-circle" class="lb-btn" title="Circle around the scene">Circle</button>' +
    '<button id="lb-mode-drone" class="lb-btn" title="Fly the stabilized walked path">Path</button>' +
    '<button id="lb-mode-multi" class="lb-btn" title="Cycle through cinematic camera moves">Multi</button>' +
    '</div></div>' +
    '<div class="row"><label>Speed</label><input id="lb-ospeed" class="lb-range lb-el" ' +
    'type="range" min="2" max="30" step="1"></div>' +
    '<hr>' +
    '<div class="row"><label>Point size</label><input id="lb-psize" class="lb-range lb-el" ' +
    'type="range" min="0.0015" max="0.05" step="0.0005"></div>' +
    '<div class="row"><label>Shape</label><div class="seg">' +
    '<button id="lb-shape-square" class="lb-btn" title="Square points">&#9632;</button>' +
    '<button id="lb-shape-circle" class="lb-btn" title="Round points">&#9679;</button>' +
    '</div></div>' +
    '<div class="row"><label>Visibility</label><input id="lb-conf" class="lb-range lb-el" ' +
    'type="range" min="0" max="15" step="0.5"></div>' +
    '<div class="row"><label>FOV</label><input id="lb-fov" class="lb-range lb-el" ' +
    'type="range" min="10" max="125" step="1" title="Low = telephoto zoom-in, high = ultra-wide"></div>' +
    '<div class="row"><label>Cameras</label><div class="seg">' +
    '<button id="lb-cams-icons" class="lb-btn" title="Show per-frame camera icons">Icons</button>' +
    '<button id="lb-cams-line" class="lb-btn" title="One smooth path line instead">Line</button>' +
    '<button id="lb-cams-off" class="lb-btn" title="Hide camera markers">Off</button>' +
    '</div></div>' +
    '<hr>' +
    '<div id="lb-icons">' +
    '<button id="lb-theme" class="lb-btn" title="Toggle light / dark viewport">' +
    '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/>' +
    '<path d="M12 2v2.5M12 19.5V22M2 12h2.5M19.5 12H22M4.6 4.6l1.8 1.8M17.6 17.6l1.8 1.8M19.4 4.6l-1.8 1.8M6.4 17.6l-1.8 1.8"/></svg></button>' +
    '<button id="lb-shot" class="lb-btn" title="Save screenshot to Downloads">' +
    '<svg viewBox="0 0 24 24"><path d="M4 8h3l2-3h6l2 3h3v11H4z"/><circle cx="12" cy="13" r="3.4"/></svg></button>' +
    '<button id="lb-splat" class="lb-btn" title="Save splat (.ply) to Downloads">' +
    '<svg viewBox="0 0 24 24"><circle cx="8" cy="9" r="2.2"/><circle cx="15.5" cy="7" r="1.6"/>' +
    '<circle cx="16.5" cy="13.5" r="2.6"/><circle cx="9.5" cy="15.5" r="1.8"/>' +
    '<path d="M4 19h16"/></svg></button>' +
    '<button id="lb-glb" class="lb-btn" title="Export GLB to Downloads">' +
    '<svg viewBox="0 0 24 24"><path d="M12 3v10m0 0l-3.5-3.5M12 13l3.5-3.5M4 17v3h16v-3"/></svg></button>' +
    '</div>' +
    '<button id="lb-adv" class="lb-btn" title="Full control panel (exports, orientation, helpers)">Advanced</button>';

  var $ = function (id) { return document.getElementById(id); };
  var S = null;
  $('lb-orbit').onclick = function () { cmd('orbit', S && S.orbit ? 0 : 1); };
  $('lb-mode-circle').onclick = function () { cmd('orbit_mode', 'circle'); cmd('orbit', 1); };
  $('lb-mode-drone').onclick = function () { cmd('orbit_mode', 'drone'); cmd('orbit', 1); };
  $('lb-mode-multi').onclick = function () { cmd('orbit_mode', 'multi'); cmd('orbit', 1); };
  $('lb-cams-icons').onclick = function () { cmd('cams', 'icons'); };
  $('lb-cams-line').onclick = function () { cmd('cams', 'line'); };
  $('lb-cams-off').onclick = function () { cmd('cams', 'off'); };
  $('lb-theme').onclick = function () {
    uiDark = !uiDark;
    document.body.classList.toggle('lb-dark', uiDark);
    cmd('bg', uiDark ? 'dark' : 'light');
  };
  $('lb-ospeed').addEventListener('input', function () { cmd('orbit_speed', this.value); });
  var psizeLive = null, fovLive = null;
  $('lb-psize').addEventListener('input', function () {
    psizeLive = Date.now();
    cmd('psize', this.value);
  });
  $('lb-conf').addEventListener('change', function () { cmd('conf', this.value); });
  $('lb-fov').addEventListener('input', function () {
    fovLive = Date.now();
    cmd('fov', this.value);
  });
  $('lb-shape-square').onclick = function () { cmd('pshape', 'square'); };
  $('lb-shape-circle').onclick = function () { cmd('pshape', 'circle'); };
  $('lb-shot').onclick = function () { cmd('screenshot'); };
  $('lb-splat').onclick = function () { cmd('export_splat'); };
  $('lb-glb').onclick = function () { cmd('export_glb'); };

  /* ---------- bottom timeline ---------- */
  var bar = el('div', 'lb-strip', 'lb-glass');
  bar.innerHTML = '<button id="lb-play" class="lb-btn" title="Play / Pause"' +
    ' style="width:40px;font-size:13px">&#9654;</button>' +
    '<input id="lb-seek" class="lb-range lb-el" type="range" min="0" max="1" step="1" value="0">' +
    '<span id="lb-time">0 / 0</span>' +
    '<button id="lb-speed" class="lb-btn" title="Playback speed">1x</button>' +
    '<button id="lb-loop" class="lb-btn" title="Loop">Loop</button>' +
    '<button id="lb-pp" class="lb-btn" title="Ping-pong">&#8644;</button>';
  var bubble = el('div', 'lb-bubble', 'lb-glass');
  var thumb = el('img', 'lb-thumb');

  var dragging = false;
  var SPEEDS = [[1, 20], [0.5, 10], [0.25, 5]];
  var speedIx = 0;
  $('lb-play').onclick = function () { if (S && S.playing) cmd('pause'); else cmd('play'); };
  $('lb-loop').onclick = function () { cmd('loop', S && S.loop ? 0 : 1); };
  $('lb-pp').onclick = function () { cmd('pingpong', S && S.pingpong ? 0 : 1); };
  $('lb-speed').onclick = function () {
    speedIx = (speedIx + 1) % SPEEDS.length;
    $('lb-speed').textContent = SPEEDS[speedIx][0] + 'x';
    cmd('fps', SPEEDS[speedIx][1]);
  };
  var seek = $('lb-seek');
  function bubbleAt() {
    var r = seek.getBoundingClientRect();
    var frac = (seek.value - seek.min) / Math.max(1, seek.max - seek.min);
    var x = r.left + frac * r.width;
    bubble.style.left = x + 'px';
    bubble.style.top = r.top + 'px';
    bubble.textContent = 'frame ' + (parseInt(seek.value, 10) + 1);
    bubble.style.display = 'block';
    /* scrubbing thumbnail: the same extracted frame the Video Display preview
       uses, served by the control server (independent of any panel) */
    thumb.src = API + '/frame/' + parseInt(seek.value, 10) + '.jpg';
    thumb.style.left = x + 'px';
    thumb.style.top = (r.top - 26) + 'px';
    thumb.style.display = 'block';
  }
  seek.addEventListener('pointerdown', function () { dragging = true; cmd('pause'); bubbleAt(); });
  seek.addEventListener('input', function () { cmd('seek', seek.value); bubbleAt(); });
  seek.addEventListener('pointerup', function () {
    bubble.style.display = 'none';
    thumb.style.display = 'none';
    stripReleaseAt = Date.now();
    bar.classList.add('lb-recede');
    setTimeout(function () { dragging = false; }, 150);
  });

  /* ---------- toast + state loop ---------- */
  var toast = el('div', 'lb-toast', 'lb-glass');
  var toastSeq = -1, toastTimer = null;
  function fmt(sec) {
    sec = Math.max(0, sec | 0);
    return Math.floor(sec / 60) + ':' + String(sec % 60).padStart(2, '0');
  }
  function tick() {
    fetch(API + '/state').then(function (r) { return r.json(); }).then(function (s) {
      S = s;
      if (s.cam && !gzDrag) { camQ = s.cam.wxyz; drawGizmo(); }
      $('lb-play').innerHTML = s.playing ? '&#10074;&#10074;' : '&#9654;';
      $('lb-loop').className = 'lb-btn' + (s.loop ? ' on' : '');
      $('lb-pp').className = 'lb-btn' + (s.pingpong ? ' on' : '');
      $('lb-orbit').className = 'lb-btn' + (s.orbit ? ' on' : '');
      $('lb-orbit').textContent = s.orbit ? 'On' : 'Off';
      $('lb-mode-circle').className = 'lb-btn' + (s.orbit_mode === 'circle' ? ' on' : '');
      $('lb-mode-drone').className = 'lb-btn' + (s.orbit_mode === 'drone' ? ' on' : '');
      $('lb-mode-multi').className = 'lb-btn' + (s.orbit_mode === 'multi' ? ' on' : '');
      $('lb-cams-icons').className = 'lb-btn' + (s.cams === 'icons' ? ' on' : '');
      $('lb-cams-line').className = 'lb-btn' + (s.cams === 'line' ? ' on' : '');
      $('lb-cams-off').className = 'lb-btn' + (s.cams === 'off' ? ' on' : '');
      /* Reconcile the Advanced-panel dim EVERY tick from the panel's actual
         on-screen state, so closing it via viser's own toggle (or any other
         path) can never leave the cluster stuck looking disabled. */
      var pr = window.__lbPanel;
      var prRect = pr && pr.style.display !== 'none' ? pr.getBoundingClientRect() : null;
      var panelOpen = !!(prRect && prRect.width > 60 && prRect.height > 140);
      cluster.style.opacity = panelOpen ? 0.12 : '';
      $('lb-adv').classList.toggle('on', panelOpen);
      if (document.activeElement !== $('lb-ospeed')) $('lb-ospeed').value = s.orbit_speed;
      if (!psizeLive || Date.now() - psizeLive > 800) $('lb-psize').value = s.psize;
      if (document.activeElement !== $('lb-conf')) $('lb-conf').value = s.conf;
      if (s.fov != null && (!fovLive || Date.now() - fovLive > 800)) $('lb-fov').value = s.fov;
      $('lb-shape-square').className = 'lb-btn' + (s.pshape === 'square' ? ' on' : '');
      $('lb-shape-circle').className = 'lb-btn' + (s.pshape === 'circle' ? ' on' : '');
      if (!dragging) {
        seek.max = Math.max(1, s.n - 1);
        seek.value = s.f;
      }
      $('lb-time').textContent =
        (s.f + 1) + ' / ' + s.n + ' · ' + fmt(s.f / s.fps) + ' / ' + fmt((s.n - 1) / s.fps);
      if (s.toast && s.toast.seq !== toastSeq) {
        toastSeq = s.toast.seq;
        toast.textContent = s.toast.msg;
        toast.style.opacity = 1;
        clearTimeout(toastTimer);
        toastTimer = setTimeout(function () { toast.style.opacity = 0; }, 2600);
      }
    }).catch(function () {});
  }
  setInterval(tick, 120);
  tick();

  /* ---------- tame the built-in viser panel ---------- */
  /* Hidden by default for the minimal look; the gear icon in the cluster toggles
     it for the Advanced folder, exports, and scene helpers. */
  function findPanelRoot() {
    /* Return the highest ancestor of the panel header that does NOT contain the
       WebGL canvas. Walking all the way to a body child (previous version) could
       grab the app root and hide the 3D viewport itself: the canvas kept its
       1768x1520 buffer but rendered into a 0x0 collapsed container, which showed
       up as "light mode looks empty". */
    var hdr = Array.prototype.find.call(document.querySelectorAll('div,p,span'),
      function (d) { return d.textContent.trim() === 'Connected'; });
    if (!hdr) return null;
    var n = hdr, best = hdr;
    while (n && n !== document.body && !n.querySelector('canvas')) {
      best = n;
      n = n.parentElement;
    }
    return best;
  }
  function findPanelRootLoose() {
    /* Position-based match that works BEFORE the websocket connects (no
       'Connected' text yet): the control panel is the top-right Paper card
       without a canvas inside. */
    var papers = document.querySelectorAll('.mantine-Paper-root');
    for (var i = 0; i < papers.length; i++) {
      var p = papers[i], r = p.getBoundingClientRect();
      if (!p.querySelector('canvas') && r.width > 120 && r.width < 560 &&
          r.top < 130 && (window.innerWidth - r.right) < 70) return p;
    }
    return null;
  }
  var userWantsPanel = false;
  function climbCanvasFree(n) {
    /* Highest ancestor without the canvas: hides the panel's full wrapper chain
       (the outer positioning Paper paints a gray column if left behind). */
    var best = n;
    while (n && n !== document.body && !n.querySelector('canvas')) {
      best = n;
      n = n.parentElement;
    }
    return best;
  }
  function tamePanel() {
    if (userWantsPanel) return;
    var bits = window.__lbPanelBits || [];
    bits.forEach(function (b) {
      if (document.body.contains(b) && b.style.display !== 'none') b.style.display = 'none';
    });
    /* The panel is not one node, and its pieces mount at DIFFERENT times (the
       content Paper first, a full-height sibling column Paper later). Keep
       sweeping (throttled) and merge every new piece into the hidden set. */
    var now = Date.now();
    if (window.__lbLastSweep && now - window.__lbLastSweep < 300) return;
    window.__lbLastSweep = now;
    var found = findPanelRoot() || findPanelRootLoose();
    var roots = found ? [climbCanvasFree(found)] : [];
    var papers = document.querySelectorAll('.mantine-Paper-root');
    for (var i = 0; i < papers.length; i++) {
      var p = papers[i], r = p.getBoundingClientRect();
      if (!p.querySelector('canvas') && r.width > 100 && r.width < 600 &&
          (window.innerWidth - r.right) < 40 && r.height > window.innerHeight * 0.4) {
        roots.push(climbCanvasFree(p));
      }
    }
    roots.forEach(function (n) {
      if (n && bits.indexOf(n) < 0) bits.push(n);
    });
    bits.forEach(function (b) { if (b.style.display !== 'none') b.style.display = 'none'; });
    window.__lbPanelBits = bits;
    window.__lbPanel = bits[0] || null;
  }
  tamePanel();
  /* Hide panel pieces the instant React mounts (or remounts) them, and keep a slow
     safety interval for anything that mounts without a caught mutation. */
  new MutationObserver(tamePanel).observe(document.body, { childList: true, subtree: true });
  setInterval(tamePanel, 500);
  document.getElementById('lb-adv').onclick = function () {
    var bits = window.__lbPanelBits;
    if (!bits || !bits.length) { tamePanel(); bits = window.__lbPanelBits; }
    if (!bits || !bits.length) return;
    var open = bits[0].style.display === 'none';
    userWantsPanel = open;
    bits.forEach(function (b) { b.style.display = open ? '' : 'none'; });
    /* dim/highlight state is reconciled by the tick loop from the panel's real
       on-screen state, never set one-shot here */
  };
})();
"""


def bootstrap_html(port: int) -> str:
    """HTML for gui.add_html that loads the strip script from the control server.

    Script tags inserted via innerHTML do not execute, but an img onerror attribute
    does, which is the standard bootstrap for environments like this.
    """
    return (
        '<img src="data:," style="display:none" onerror="'
        "var s=document.createElement('script');"
        f"s.src=location.protocol+'//'+location.hostname+':{port}/strip.js';"
        'document.body.appendChild(s);">'
    )


class ControlServer:
    """Tiny CORS HTTP server inside the viewer process: serves the strip JS and
    bridges strip commands to the viewer's playback engine."""

    def __init__(self, viewer, port: int):
        self.viewer = viewer
        self.port = port
        self._httpd = None

    def start(self) -> bool:
        viewer = self.viewer
        strip_js = STRIP_JS_TEMPLATE.replace("__PORT__", str(self.port))

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):  # noqa: N802
                pass

            def _send(self, body: bytes, ctype: str):
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):  # noqa: N802
                try:
                    url = urllib.parse.urlparse(self.path)
                    if url.path == "/strip.js":
                        self._send(strip_js.encode(), "application/javascript")
                    elif url.path.startswith("/frame/"):
                        try:
                            idx = int(url.path.split("/frame/")[1].split(".")[0])
                        except ValueError:
                            idx = -1
                        data = viewer.frame_jpeg(idx)
                        if data is None:
                            self.send_response(404)
                            self.end_headers()
                        else:
                            self._send(data, "image/jpeg")
                    elif url.path == "/state":
                        self._send(json.dumps(viewer.playback_state()).encode(),
                                   "application/json")
                    elif url.path == "/cmd":
                        q = urllib.parse.parse_qs(url.query)
                        op = (q.get("op") or [""])[0]
                        v = (q.get("v") or [None])[0]
                        viewer.playback_command(op, v)
                        self._send(b'{"ok":true}', "application/json")
                    else:
                        self.send_response(404)
                        self.end_headers()
                except Exception:
                    try:
                        self.send_response(500)
                        self.end_headers()
                    except Exception:
                        pass

        try:
            self._httpd = http.server.ThreadingHTTPServer(("0.0.0.0", self.port), Handler)
        except OSError as e:
            print(f"[presentation] control server port {self.port} unavailable: {e!r}")
            return False
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()
        return True
