"""Record the webcam and the BNO085 glove at the same time, to see where they disagree.

Both measure the same two hand angles, relative to one shared calibration pose
(open hand held up, palm toward the camera, fingers up):
  yaw  = turning the hand like a clock hand
  roll = turning the palm away from the camera / back (about the fingers' axis)
No gains, offsets or limits are applied, so 30 deg of real hand motion should read
30 deg on both. The camera values are the same smoothed ones the camera mode uses.

A guided sequence of short motions runs on screen (SPACE skips to the next one).
Every frame is written to logs/glove_compare/compare_<date>_<time>.csv and a short
summary is printed at the end (see glove/compare_stats.py).

Keys: SPACE next step, C recalibrate both, ESC finish and save.
Usage: python glove/compare_camera_glove.py [--camera 0] [--port COM3]
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "glove"))

WIN = "camera vs glove"
CHART_W, BANNER_H, SPAN = 520, 56, 10.0   # chart width (px), banner height (px), seconds shown

# (name, seconds, instruction); step "setup" waits until both camera and glove see the hand
STEPS = [
    ("setup", 4, "Hold your open hand up, palm to the camera, fingers up. Keep still."),
    ("still", 10, "STILL: keep the hand completely still."),
    ("roll_slow", 15, "ROLL slowly: turn the palm away from the camera and back, again and again."),
    ("roll_fast", 10, "ROLL fast: the same palm turn, as fast as you comfortably can."),
    ("yaw_slow", 15, "TURN slowly: rotate the hand like a clock hand, left and right."),
    ("yaw_fast", 10, "TURN fast: the same clock-hand turn, fast."),
    ("edge", 10, "EDGE: little finger toward the camera, hold; then back of the hand to camera."),
    ("mixed", 15, "MIXED: turn, roll, make a fist, open, wiggle fingers, all together."),
    ("out", 15, "OUT: move the hand out of the camera view and back in, several times."),
    ("still_end", 10, "STILL again: back to the start pose (palm to camera), keep still."),
]
FREE = ("free", None, "FREE: do anything you like. ESC = finish and save.")

COLS = ["t", "step", "calib",
        "cam_new", "cam_valid", "cam_yaw_deg", "cam_roll_deg", "cam_x", "cam_y",
        "cam_b0", "cam_b1", "cam_b2", "cam_b3", "cam_b4",
        "glove_new", "glove_age", "game_yaw_deg", "game_roll_deg",
        "cmp_yaw_deg", "cmp_roll_deg", "flex0", "flex1", "flex2", "flex3", "flex4"]

GREEN, ORANGE, BLUE, GRAY = (80, 220, 80), (0, 165, 255), (255, 170, 60), (90, 90, 90)


def draw_panel(img, y0, h, title, t, series, now):
    """One chart panel. series: list of (values, valid_mask, color, thickness)."""
    w = img.shape[1]
    vals = [v[m] for v, m, _, _ in series if m.any()]
    big = max([np.abs(v).max() for v in vals] + [90.0])
    lim = 90.0 * np.ceil(big / 90.0)
    def ypix(v):
        v = np.clip(np.nan_to_num(v), -lim, lim)
        return (y0 + h / 2 - v / lim * (h / 2 - 14)).astype(np.int32)
    for g in np.arange(-lim, lim + 1, 90.0):
        yy = int(ypix(np.array([g]))[0])
        cv2.line(img, (40, yy), (w - 5, yy), (70, 70, 70) if g else (120, 120, 120), 1)
        cv2.putText(img, f"{g:+.0f}", (2, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160, 160, 160), 1)
    cv2.putText(img, title, (45, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
    if len(t) < 2:
        return
    x = (40 + (t - (now - SPAN)) / SPAN * (w - 45)).astype(np.int32)
    for v, m, color, th in series:
        y = ypix(v)
        # break the line wherever the source had no valid data
        start = None
        for i in range(len(m) + 1):
            if i < len(m) and m[i]:
                start = i if start is None else start
            elif start is not None:
                if i - start >= 2:
                    pts = np.stack([x[start:i], y[start:i]], axis=1)
                    cv2.polylines(img, [pts], False, color, th, cv2.LINE_AA)
                start = None


def draw_chart(hist, h, now):
    img = np.full((h, CHART_W, 3), 30, np.uint8)
    if hist:
        a = np.array(hist, dtype=np.float64)
        a = a[a[:, 0] >= now - SPAN]
    else:
        a = np.zeros((0, 8))
    t = a[:, 0]
    cam_ok, glove_ok = a[:, 1] > 0, a[:, 4] > 0
    ph = (h - 30) // 2
    draw_panel(img, 0, ph, "yaw (clock-hand turn), deg", t,
               [(a[:, 2], cam_ok, GREEN, 2), (a[:, 7], glove_ok, BLUE, 1),
                (a[:, 5], glove_ok, ORANGE, 2)], now)
    draw_panel(img, ph, ph, "roll (palm turn), deg", t,
               [(a[:, 3], cam_ok, GREEN, 2), (a[:, 6], glove_ok, ORANGE, 2)], now)
    ly = h - 10
    for x0, color, label in ((10, GREEN, "camera"), (120, ORANGE, "glove (game)"),
                             (270, BLUE, "glove (compass)")):
        cv2.line(img, (x0, ly - 4), (x0 + 22, ly - 4), color, 2)
        cv2.putText(img, label, (x0 + 28, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0, help="webcam index")
    ap.add_argument("--port", default=None, help="glove serial port (default: find the Pico)")
    args = ap.parse_args()

    from handwm.camera_source import CameraSource
    from handwm.glove_source import GloveSource
    from compare_stats import summarize

    out_dir = ROOT / "logs" / "glove_compare"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / time.strftime("compare_%Y%m%d_%H%M%S.csv")

    glove = GloveSource(port=args.port, home_yaw=0.0, calib_roll=0.0, roll_limit=np.inf)
    cam = CameraSource(cam_index=args.camera, yaw_gain=1.0, roll_gain=1.0)
    print(__doc__)
    print("recording to", path)

    cv2.namedWindow(WIN)
    hist = deque(maxlen=4000)
    step_i, step_t0, calib = 0, None, 0
    last_cam_t, last_glove_n = None, -1
    t_start = time.monotonic()
    shown = False
    f = open(path, "w", newline="")
    wr = csv.writer(f)
    wr.writerow(COLS)
    try:
        while True:
            now = time.monotonic()
            t = now - t_start
            ci = cam.read(now)
            snap = glove.snapshot()
            name, secs, text = STEPS[step_i] if step_i < len(STEPS) else FREE

            # step timing; "setup" only counts down while both sources see the hand
            if name == "setup":
                ready = ci.valid and snap is not None and now - snap[0] < 0.5
                step_t0 = (step_t0 or now) if ready else None
            elif step_t0 is None:
                step_t0 = now
            left = None if secs is None or step_t0 is None else secs - (now - step_t0)
            key = cv2.waitKey(1) & 0xFF
            next_step = key == ord(" ") or (left is not None and left <= 0)
            if key == 27 or (shown and cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1):
                break
            if key in (ord("c"), ord("C")) or (next_step and name == "setup"):
                cam.calibrate()
                glove.calibrate()
                calib = 1
                hist.clear()
            if next_step and step_i < len(STEPS):
                step_i, step_t0 = step_i + 1, None

            # one CSV row per loop
            cam_new = int(ci.timestamp != last_cam_t)
            last_cam_t = ci.timestamp
            bends = ci.bends if ci.bends is not None else (np.nan,) * 5
            row = [f"{t:.4f}", name, calib, cam_new, int(ci.valid),
                   f"{np.degrees(ci.yaw):.2f}", f"{np.degrees(ci.roll):.2f}",
                   f"{ci.x:.4f}", f"{ci.y:.4f}", *(f"{b:.3f}" for b in bends)]
            calib = 0
            if snap is None:
                row += [0, "", "", "", "", "", "", "", "", "", ""]
                glove_ok, g, c = 0, (np.nan, np.nan), (np.nan, np.nan)
            else:
                gt, n, ang, flex = snap
                g, c = np.degrees(ang["game"]), np.degrees(ang["compass"])
                glove_ok = int(now - gt < 0.5)
                row += [int(n != last_glove_n), f"{now - gt:.3f}",
                        f"{g[0]:.2f}", f"{g[1]:.2f}", f"{c[0]:.2f}", f"{c[1]:.2f}",
                        *(flex if flex else [""] * 5)]
                last_glove_n = n
            wr.writerow(row)
            hist.append((t, int(ci.valid), np.degrees(ci.yaw), np.degrees(ci.roll),
                         glove_ok, g[0], g[1], c[0]))

            # screen: banner on top, camera left, chart right
            frame = cam.preview()
            if frame is None:
                frame = np.zeros((480, 640, 3), np.uint8)
                cv2.putText(frame, "waiting for the camera...", (20, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            frame = cv2.resize(frame, (640, 480))
            chart = draw_chart(hist, 480, t)
            banner = np.full((BANNER_H, 640 + CHART_W, 3), 45, np.uint8)
            n_steps = len(STEPS)
            head = (f"step {min(step_i + 1, n_steps)}/{n_steps}" if step_i < n_steps else "done")
            cv2.putText(banner, f"{head}  {text}", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 255), 1, cv2.LINE_AA)
            if name == "setup" and step_t0 is None:
                status = "waiting until both camera and glove see the hand..."
                if snap is None:
                    status = f"glove: {glove.status}"
            elif left is not None:
                status = f"{left:4.1f} s left"
            else:
                status = "recording"
            glove_txt = (f"glove {glove.hz:.0f} Hz" if glove_ok else "glove: NO DATA")
            cv2.putText(banner, f"{status}   |   rec {t:5.0f} s   camera {cam.fps:.0f} fps   "
                        f"{glove_txt}   |   SPACE next  C calibrate  ESC finish",
                        (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
            cv2.imshow(WIN, np.vstack([banner, np.hstack([frame, chart])]))
            shown = True
    finally:
        f.close()
        cam.close()
        glove.close()
        cv2.destroyAllWindows()
    print("\nsaved", path)
    summarize(path)
    print("\nSend this file to Claude for the full analysis:", path)


if __name__ == "__main__":
    main()
