"""Summary numbers for a camera-vs-glove recording (glove/compare_camera_glove.py).

Usage: python glove/compare_stats.py logs/glove_compare/compare_<date>_<time>.csv

All angles in degrees, "glove" = the BNO085 game rotation vector (gyro + accelerometer).
Per step:
  lost %      share of the time the camera did not see the hand
  rms yaw/roll  root-mean-square camera-minus-glove difference while both had data
  max         largest single difference
  jumps       camera frames whose angle jumped > 30 deg while the glove moved < 10 deg
  still std   (still steps) wobble of each source while the hand is held still
Overall: sample rates, direction agreement (correlation; -1 = opposite sign),
camera delay relative to the glove, and glove heading drift between the two still steps.
"""
from __future__ import annotations

import csv
import sys

import numpy as np

JUMP_CAM, JUMP_GLOVE = 30.0, 10.0


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{path}: no data")
    d = {}
    for k in rows[0]:
        if k == "step":
            d[k] = np.array([r[k] for r in rows])
        else:
            d[k] = np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in rows])
    # keep only what came after the first (shared) calibration
    c = np.flatnonzero(d["calib"] > 0)
    if len(c):
        d = {k: v[c[0]:] for k, v in d.items()}
    return d


def both_ok(d):
    return (d["cam_valid"] > 0) & (d["glove_age"] < 0.5) & np.isfinite(d["game_yaw_deg"])


def sign_of(d, ok, cam_key, glove_key):
    a, b = d[cam_key][ok], d[glove_key][ok]
    if len(a) < 10 or a.std() < 1e-6 or b.std() < 1e-6:
        return 1.0, np.nan
    r = float(np.corrcoef(a, b)[0, 1])
    return (1.0 if r >= 0 else -1.0), r


def delay_ms(d, sel, cam_key, glove_key, sign):
    """Delay of the camera behind the glove (ms) from the best-matching time shift."""
    t = d["t"]
    cm = sel & (d["cam_new"] > 0) & (d["cam_valid"] > 0)
    gm = sel & (d["glove_new"] > 0) & np.isfinite(d[glove_key])
    if cm.sum() < 20 or gm.sum() < 20:
        return np.nan
    grid = np.arange(t[sel].min() + 0.5, t[sel].max() - 0.5, 0.005)
    if len(grid) < 200:
        return np.nan
    cam = np.interp(grid, t[cm], d[cam_key][cm])
    glv = np.interp(grid, t[gm], sign * d[glove_key][gm])
    if cam.std() < 2 or glv.std() < 2:          # no real motion in this step
        return np.nan
    lags = np.arange(-80, 81)                    # +-400 ms in 5 ms steps
    # camera sample at time t + lag matched against the glove sample at time t
    score = [np.corrcoef(cam[k:], glv[:len(glv) - k])[0, 1] if k >= 0 else
             np.corrcoef(cam[:k], glv[-k:])[0, 1] for k in lags]
    return float(lags[int(np.nanargmax(score))] * 5)


def summarize(path):
    d = load(path)
    t, step = d["t"], d["step"]
    ok = both_ok(d)
    sy, ry = sign_of(d, ok, "cam_yaw_deg", "game_yaw_deg")
    sr, rr = sign_of(d, ok, "cam_roll_deg", "game_roll_deg")
    dur = t[-1] - t[0] if len(t) > 1 else 0.0
    print(f"\n=== {path}")
    print(f"duration {dur:.0f} s, camera {d['cam_new'].sum() / max(dur, 1e-9):.1f} samples/s, "
          f"glove {np.nansum(d['glove_new']) / max(dur, 1e-9):.1f} samples/s")
    print(f"direction agreement (correlation camera vs glove): yaw {ry:+.2f}, roll {rr:+.2f}"
          + ("   <- opposite sign, glove flipped for the numbers below" if min(sy, sr) < 0 else ""))
    dy = d["cam_yaw_deg"] - sy * d["game_yaw_deg"]
    dr = d["cam_roll_deg"] - sr * d["game_roll_deg"]

    print(f"\n{'step':10s} {'secs':>5s} {'lost%':>6s} {'rms yaw':>8s} {'rms roll':>9s} "
          f"{'max yaw':>8s} {'max roll':>9s} {'jumps':>6s}   still std cam / glove (yaw, roll)")
    names = list(dict.fromkeys(step))
    delays = {}
    for name in names:
        s = step == name
        so = s & ok
        secs = t[s].max() - t[s].min() if s.sum() > 1 else 0.0
        if secs < 0.5:
            continue
        lost = 100.0 * np.mean(d["cam_valid"][s] == 0)
        def rms(x):
            return np.sqrt(np.mean(x[so] ** 2)) if so.any() else np.nan
        def mx(x):
            return np.abs(x[so]).max() if so.any() else np.nan
        # camera jumps: consecutive valid camera samples
        ci = np.flatnonzero(s & (d["cam_new"] > 0) & (d["cam_valid"] > 0))
        jumps = 0
        for key_c, key_g, sg in (("cam_yaw_deg", "game_yaw_deg", sy), ("cam_roll_deg", "game_roll_deg", sr)):
            if len(ci) > 1:
                dc = np.abs(np.diff(d[key_c][ci]))
                dg = np.abs(np.diff(sg * d[key_g][ci]))
                jumps += int(np.sum((dc > JUMP_CAM) & (np.nan_to_num(dg, nan=1e9) < JUMP_GLOVE)))
        line = (f"{name:10s} {secs:5.0f} {lost:6.1f} {rms(dy):8.1f} {rms(dr):9.1f} "
                f"{mx(dy):8.1f} {mx(dr):9.1f} {jumps:6d}")
        if name.startswith("still") and so.any():
            line += (f"   cam {d['cam_yaw_deg'][so].std():.2f}, {d['cam_roll_deg'][so].std():.2f}"
                     f" / glove {d['game_yaw_deg'][so].std():.2f}, {d['game_roll_deg'][so].std():.2f}")
        print(line)
        if name.startswith("roll"):
            delays[name] = delay_ms(d, s, "cam_roll_deg", "game_roll_deg", sr)
        elif name.startswith("yaw"):
            delays[name] = delay_ms(d, s, "cam_yaw_deg", "game_yaw_deg", sy)

    if delays:
        print("\ncamera delay behind the glove (ms, + = camera later): "
              + ", ".join(f"{k} {v:+.0f}" for k, v in delays.items()))
    a, b = (step == "still") & ok, (step == "still_end") & ok
    if a.any() and b.any():
        for key, label in (("game_yaw_deg", "game"), ("cmp_yaw_deg", "compass")):
            g0 = np.nanmean(sy * d[key][a] - d["cam_yaw_deg"][a])
            g1 = np.nanmean(sy * d[key][b] - d["cam_yaw_deg"][b])
            print(f"glove {label} yaw drift relative to the camera between the two still steps "
                  f"({t[b].mean() - t[a].mean():.0f} s apart): {g1 - g0:+.1f} deg")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for p in sys.argv[1:]:
        summarize(p)
