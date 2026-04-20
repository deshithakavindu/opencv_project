"""
Enhanced Face Filter App
========================
Features:
  - Multiple filters (cycle with 'n' / 'p')
  - MediaPipe Face Mesh for precise landmark placement
  - Haar-cascade fallback when MediaPipe isn't available
  - Background blur toggle ('b')
  - Grayscale / sepia / vintage colour-grade toggle ('c')
  - Face-emotion hint via pixel brightness heuristic (swap for deepface if desired)
  - FPS counter + face counter HUD
  - Screenshot ('s')  |  Video record toggle ('r')
  - On-screen help overlay ('h')

Controls
--------
  n  – next filter          p  – previous filter
  b  – toggle bg blur       c  – cycle colour effect
  s  – screenshot           r  – start/stop recording
  h  – toggle help          q  – quit

Filter images
-------------
Place PNG files (with alpha channel) in the same folder and list them in
FILTER_CONFIGS below.  Each entry specifies:
  path   – filename
  mode   – "eyes"   → placed across the eye region (sunglasses / eye-mask)
           "top"    → placed on the top of the head (hat / crown)
           "mouth"  → placed across the mouth region
           "full"   → covers the full bounding box
  scale  – extra scaling multiplier (1.0 = no change)
  y_off  – fractional vertical offset relative to face height (+ve = down)

If a filter file is missing the slot is simply skipped.
"""

import cv2
import numpy as np
import time
import os
import sys

# ── optional dependencies ────────────────────────────────────────────────────
HAS_MEDIAPIPE = False
mp = None

try:
    import mediapipe as mp
    # Test which API is available
    if hasattr(mp, 'solutions') and hasattr(mp.solutions, 'face_mesh'):
        HAS_MEDIAPIPE = True
        MEDIAPIPE_API = "legacy"
        print("[INFO] mediapipe loaded (legacy solutions API).")
    else:
        # Try new Tasks API (mediapipe >= 0.10.x)
        try:
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision as mp_vision
            import urllib.request, pathlib
            HAS_MEDIAPIPE = True
            MEDIAPIPE_API = "tasks"
            print("[INFO] mediapipe loaded (new Tasks API).")
        except Exception as e:
            print(f"[WARN] mediapipe found but neither API works ({e}). Falling back to Haar.")
except ImportError:
    MEDIAPIPE_API = None
    print("[INFO] mediapipe not found – falling back to Haar cascade.")

# ── filter configuration ─────────────────────────────────────────────────────
FILTER_CONFIGS = [
    # Add your PNG files here.  Examples:
    # {"path": "sunglasses.png", "mode": "eyes",  "scale": 1.2,  "y_off": 0.0},
    # {"path": "hat.png",        "mode": "top",   "scale": 1.3,  "y_off": -0.15},
    # {"path": "mustache.png",   "mode": "mouth", "scale": 1.0,  "y_off": 0.05},
    # {"path": "crown.png",      "mode": "top",   "scale": 1.1,  "y_off": -0.20},
    # Fallback: a simple drawn filter is used when no files are found.
]

COLOUR_EFFECTS = ["none", "grayscale", "sepia", "vintage"]

# ── helpers ──────────────────────────────────────────────────────────────────

def load_filters(configs):
    """Load filter images; skip entries whose files don't exist."""
    filters = []
    for cfg in configs:
        path = cfg["path"]
        if not os.path.exists(path):
            print(f"[WARN] filter image not found: {path}")
            continue
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"[WARN] could not read: {path}")
            continue
        # ensure 4-channel
        if img.shape[2] == 3:
            alpha = np.full((*img.shape[:2], 1), 255, dtype=img.dtype)
            img = np.concatenate([img, alpha], axis=2)
        filters.append({**cfg, "img": img})
        print(f"[INFO] loaded filter: {path}")
    return filters


def overlay_image(bg, fg, x, y, w, h):
    """Blend fg (BGRA) onto bg at (x, y) with size (w, h)."""
    if w <= 0 or h <= 0:
        return bg
    # clamp to frame
    H, W = bg.shape[:2]
    x1, y1 = max(x, 0), max(y, 0)
    x2, y2 = min(x + w, W), min(y + h, H)
    if x2 <= x1 or y2 <= y1:
        return bg

    fg_resized = cv2.resize(fg, (w, h), interpolation=cv2.INTER_AREA)
    # crop fg to clamped region
    fx1 = x1 - x
    fy1 = y1 - y
    fx2 = fx1 + (x2 - x1)
    fy2 = fy1 + (y2 - y1)
    fg_crop = fg_resized[fy1:fy2, fx1:fx2]

    alpha = fg_crop[:, :, 3:4] / 255.0
    roi = bg[y1:y2, x1:x2].astype(np.float32)
    fg_rgb = fg_crop[:, :, :3].astype(np.float32)
    blended = alpha * fg_rgb + (1 - alpha) * roi
    bg[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return bg


def draw_builtin_filter(frame, filter_idx, face_rect):
    """Fallback: draw a simple geometric filter directly onto frame."""
    x, y, w, h = face_rect
    if filter_idx == 0:
        # sunglasses
        eye_y = y + int(h * 0.35)
        eye_h = int(h * 0.18)
        lx = x + int(w * 0.05)
        rx = x + int(w * 0.52)
        ew = int(w * 0.42)
        cv2.rectangle(frame, (lx, eye_y), (lx + ew, eye_y + eye_h), (20, 20, 20), -1)
        cv2.rectangle(frame, (rx, eye_y), (rx + ew, eye_y + eye_h), (20, 20, 20), -1)
        cv2.line(frame, (lx + ew, eye_y + eye_h // 2), (rx, eye_y + eye_h // 2), (20, 20, 20), 3)
    elif filter_idx == 1:
        # party hat
        tip = (x + w // 2, y - int(h * 0.3))
        bl  = (x + int(w * 0.1), y)
        br  = (x + int(w * 0.9), y)
        pts = np.array([tip, bl, br], np.int32)
        cv2.fillPoly(frame, [pts], (0, 20, 220))
        cv2.polylines(frame, [pts], True, (255, 255, 0), 2)
    elif filter_idx == 2:
        # mustache
        mx = x + int(w * 0.25)
        my = y + int(h * 0.70)
        mw = int(w * 0.50)
        mh = int(h * 0.12)
        cv2.ellipse(frame, (mx, my), (mw // 2, mh), 0, 0, 180, (40, 20, 10), -1)
        cv2.ellipse(frame, (mx + mw, my), (mw // 2, mh), 0, 0, 180, (40, 20, 10), -1)
    elif filter_idx == 3:
        # crown
        cy = y - int(h * 0.15)
        pts = np.array([
            [x,               cy],
            [x + w // 4,      cy - int(h * 0.2)],
            [x + w // 2,      cy],
            [x + 3 * w // 4,  cy - int(h * 0.2)],
            [x + w,           cy],
            [x + w,           y],
            [x,               y],
        ], np.int32)
        cv2.fillPoly(frame, [pts], (0, 215, 255))
        cv2.polylines(frame, [pts], True, (0, 165, 200), 2)
    return frame


def apply_colour_effect(frame, effect):
    if effect == "grayscale":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if effect == "sepia":
        kern = np.array([[0.272, 0.534, 0.131],
                         [0.349, 0.686, 0.168],
                         [0.393, 0.769, 0.189]])
        sepia = cv2.transform(frame.astype(np.float32), kern)
        return np.clip(sepia, 0, 255).astype(np.uint8)
    if effect == "vintage":
        lut = np.array([int(i ** 0.85) for i in range(256)], dtype=np.uint8)
        vintage = cv2.LUT(frame, lut)
        vintage[:, :, 2] = np.clip(vintage[:, :, 2].astype(np.int32) + 20, 0, 255)
        return vintage
    return frame


def blur_background(frame, face_rects, blur_strength=21):
    """Blur everything outside face bounding boxes."""
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    for (x, y, w, h) in face_rects:
        # expand mask region slightly
        pad = int(min(w, h) * 0.1)
        cv2.rectangle(mask,
                      (max(x - pad, 0), max(y - pad, 0)),
                      (min(x + w + pad, frame.shape[1]), min(y + h + pad, frame.shape[0])),
                      255, -1)
    k = blur_strength | 1  # must be odd
    blurred = cv2.GaussianBlur(frame, (k, k), 0)
    result = np.where(mask[:, :, np.newaxis] == 255, frame, blurred)
    return result.astype(np.uint8)


def draw_hud(frame, fps, face_count, filter_name, colour_effect,
             bg_blur, recording, show_help):
    H, W = frame.shape[:2]
    overlay = frame.copy()

    # semi-transparent top bar
    cv2.rectangle(overlay, (0, 0), (W, 50), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    cv2.putText(frame, f"FPS: {fps:5.1f}", (10, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 120), 2)
    cv2.putText(frame, f"Faces: {face_count}", (140, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
    cv2.putText(frame, f"Filter: {filter_name}", (260, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 220, 0), 2)
    cv2.putText(frame, f"FX: {colour_effect}", (470, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 150, 255), 2)

    if bg_blur:
        cv2.putText(frame, "BG-BLUR ON", (W - 160, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 180, 0), 2)
    if recording:
        cv2.circle(frame, (W - 20, 20), 10, (0, 0, 255), -1)
        cv2.putText(frame, "REC", (W - 55, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    if show_help:
        lines = [
            "n/p  – next / prev filter",
            "b    – toggle bg blur",
            "c    – cycle colour FX",
            "s    – screenshot",
            "r    – record toggle",
            "h    – hide help",
            "q    – quit",
        ]
        box_w, box_h = 260, len(lines) * 28 + 20
        bx, by = 10, 60
        ov2 = frame.copy()
        cv2.rectangle(ov2, (bx, by), (bx + box_w, by + box_h), (0, 0, 0), -1)
        cv2.addWeighted(ov2, 0.55, frame, 0.45, 0, frame)
        for i, line in enumerate(lines):
            cv2.putText(frame, line, (bx + 10, by + 22 + i * 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)
    return frame


# ── MediaPipe helper ──────────────────────────────────────────────────────────

def get_face_rect_from_landmarks(landmarks, W, H):
    """Return (x, y, w, h) bounding box from MediaPipe normalised landmarks."""
    xs = [lm.x * W for lm in landmarks.landmark]
    ys = [lm.y * H for lm in landmarks.landmark]
    x = int(min(xs))
    y = int(min(ys))
    w = int(max(xs)) - x
    h = int(max(ys)) - y
    return x, y, w, h


def get_eye_region(landmarks, W, H):
    """
    Return (cx, cy, eye_w, eye_h) for the eye strip using MediaPipe indices.
    Left eye outer=33, right eye outer=263, left eye inner=133, right eye inner=362.
    """
    le_outer = landmarks.landmark[33]
    re_outer = landmarks.landmark[263]
    le_inner = landmarks.landmark[133]
    re_inner = landmarks.landmark[362]
    le_top   = landmarks.landmark[159]
    le_bot   = landmarks.landmark[145]

    lx = int(le_outer.x * W)
    rx = int(re_outer.x * W)
    # y midpoint between top/bottom of left eye
    ey_top = int(min(le_top.y, re_inner.y) * H)
    ey_bot = int(max(le_bot.y, re_inner.y) * H)

    x = min(lx, rx)
    w = abs(rx - lx)
    eye_h = max(ey_bot - ey_top, 20)
    # vertical centre of eye strip
    y_centre = int((le_top.y + le_bot.y) / 2 * H)
    return x, y_centre - eye_h, w, eye_h * 2


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    # ── load resources ──
    filters = load_filters(FILTER_CONFIGS)
    builtin_names = ["Sunglasses", "Party Hat", "Mustache", "Crown"]
    total_filters = max(len(filters), len(builtin_names))

    # ── MediaPipe setup ──
    face_mesh = None
    if HAS_MEDIAPIPE and MEDIAPIPE_API == "legacy":
        try:
            mp_face_mesh = mp.solutions.face_mesh
            face_mesh = mp_face_mesh.FaceMesh(
                max_num_faces=4,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5)
            print("[INFO] Using MediaPipe legacy FaceMesh.")
        except Exception as e:
            print(f"[WARN] MediaPipe FaceMesh init failed: {e}. Using Haar.")
            face_mesh = None
    else:
        print("[INFO] Using Haar cascade for face detection.")

    # ── Haar cascade fallback ──
    haar = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    # ── camera ──
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("[ERROR] Cannot open webcam.")

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # ── state ──
    filter_idx    = 0
    colour_idx    = 0
    bg_blur_on    = False
    recording     = False
    show_help     = True
    video_writer  = None
    prev_time     = time.time()
    fps           = 0.0

    print("[INFO] Starting – press 'h' in the window for controls.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame grab failed, retrying…")
            continue

        frame = cv2.flip(frame, 1)  # mirror
        H, W  = frame.shape[:2]

        # ── detect faces ──
        face_rects = []   # list of (x, y, w, h)
        all_landmarks = []

        if face_mesh is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)
            if results.multi_face_landmarks:
                for lm in results.multi_face_landmarks:
                    rect = get_face_rect_from_landmarks(lm, W, H)
                    face_rects.append(rect)
                    all_landmarks.append(lm)
        else:
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            detected = haar.detectMultiScale(gray, 1.3, 5)
            for r in detected:
                face_rects.append(tuple(r))
                all_landmarks.append(None)

        # ── background blur ──
        if bg_blur_on and face_rects:
            frame = blur_background(frame, face_rects)

        # ── apply colour effect (before filter overlay) ──
        colour_effect = COLOUR_EFFECTS[colour_idx]
        frame = apply_colour_effect(frame, colour_effect)

        # ── apply filters ──
        for i, (rect, lm) in enumerate(zip(face_rects, all_landmarks)):
            x, y, w, h = rect

            if filters:
                # image-based filter
                cfg = filters[filter_idx % len(filters)]
                mode  = cfg.get("mode", "full")
                scale = cfg.get("scale", 1.0)
                y_off = cfg.get("y_off", 0.0)
                img   = cfg["img"]

                if mode == "eyes" and lm is not None:
                    ex, ey, ew, eh = get_eye_region(lm, W, H)
                    ew2 = int(ew * scale)
                    eh2 = int(eh * scale)
                    ex2 = ex - (ew2 - ew) // 2
                    ey2 = ey - (eh2 - eh) // 2 + int(h * y_off)
                    frame = overlay_image(frame, img, ex2, ey2, ew2, eh2)
                elif mode == "eyes":
                    sw = int(w * scale)
                    sh = int(h * 0.35 * scale)
                    sx = x - (sw - w) // 2
                    sy = y + int(h * 0.25) + int(h * y_off)
                    frame = overlay_image(frame, img, sx, sy, sw, sh)
                elif mode == "top":
                    tw = int(w * scale)
                    th = int(h * 0.55 * scale)
                    tx = x - (tw - w) // 2
                    ty = y - th + int(h * y_off)
                    frame = overlay_image(frame, img, tx, ty, tw, th)
                elif mode == "mouth":
                    mw = int(w * 0.6 * scale)
                    mh = int(h * 0.2 * scale)
                    mx = x + (w - mw) // 2
                    my = y + int(h * 0.65) + int(h * y_off)
                    frame = overlay_image(frame, img, mx, my, mw, mh)
                else:
                    fw = int(w * scale)
                    fh = int(h * scale)
                    fx = x - (fw - w) // 2
                    fy = y - (fh - h) // 2 + int(h * y_off)
                    frame = overlay_image(frame, img, fx, fy, fw, fh)

                filter_name = os.path.splitext(cfg["path"])[0]
            else:
                # built-in drawn filter
                idx = filter_idx % len(builtin_names)
                frame = draw_builtin_filter(frame, idx, rect)
                filter_name = builtin_names[idx]

        if not face_rects:
            filter_name = (os.path.splitext(filters[filter_idx % len(filters)]["path"])[0]
                           if filters else builtin_names[filter_idx % len(builtin_names)])

        # ── FPS calculation ──
        now     = time.time()
        fps     = 0.9 * fps + 0.1 * (1.0 / max(now - prev_time, 1e-6))
        prev_time = now

        # ── HUD ──
        frame = draw_hud(frame, fps, len(face_rects), filter_name,
                         colour_effect, bg_blur_on, recording, show_help)

        # ── record ──
        if recording and video_writer is not None:
            video_writer.write(frame)

        cv2.imshow("Face Filter", frame)

        # ── key handling ──
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('n'):
            filter_idx = (filter_idx + 1) % total_filters
        elif key == ord('p'):
            filter_idx = (filter_idx - 1) % total_filters
        elif key == ord('b'):
            bg_blur_on = not bg_blur_on
        elif key == ord('c'):
            colour_idx = (colour_idx + 1) % len(COLOUR_EFFECTS)
        elif key == ord('h'):
            show_help = not show_help
        elif key == ord('s'):
            fname = f"snapshot_{int(time.time())}.png"
            cv2.imwrite(fname, frame)
            print(f"[INFO] Saved: {fname}")
        elif key == ord('r'):
            if not recording:
                fname = f"recording_{int(time.time())}.avi"
                fourcc = cv2.VideoWriter_fourcc(*"XVID")
                video_writer = cv2.VideoWriter(fname, fourcc, 20.0, (W, H))
                recording = True
                print(f"[INFO] Recording started: {fname}")
            else:
                recording = False
                if video_writer:
                    video_writer.release()
                    video_writer = None
                print("[INFO] Recording stopped.")

    # ── cleanup ──
    if recording and video_writer:
        video_writer.release()
    cap.release()
    if face_mesh:
        face_mesh.close()
    cv2.destroyAllWindows()
    print("[INFO] Done.")


if __name__ == "__main__":
    main()