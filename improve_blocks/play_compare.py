"""Split-screen play: ONE hand drives three learned worlds side by side
(main model | fix 1 | fix 2). Same idea as scripts/play_wm.py, which is not changed.

  python improve_blocks/play_compare.py              # keyboard / mouse
  python improve_blocks/play_compare.py --camera     # your real hand

Every panel: solid blocks = that model's world, translucent blocks + hand = MuJoCo truth
(the same truth in all three panels). The numbers under each title are that panel's mean
distance to the truth and how many blocks the hand / another block cuts into by more than 5 mm.
Keys: arrows / drag in a panel (keyboard mode), Q/E yaw, A/D roll, 1-4 hand shapes,
  C calibrate (camera mode), V top view <-> 3D view, G show / hide the truth,
  S snap all three worlds to the truth, R new random scene, ESC quit
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import mujoco
import numpy as np

from model_fix3 import register   # reads fix-2 and fix-3 checkpoints too
register()

from handwm.control import monotonic
from handwm.hand_env import HandEnv
from handwm.hand_scene import MAX_BLOCKS, ROLL_LIMIT, SHAPE_NAMES, build_hand_xml
from handwm.predictors import HandStep, make_predictor
from handwm.wm_metrics import Grader
from play_wm import block_poses, block_states
from teleop_hand import KEY_DOWN, KEY_LEFT, KEY_RIGHT, KEY_UP, HandKeyboardSource, top_view_to_world

P = 420            # panel size (pixels)
HEAD = 44          # title strip above each panel
WIN = "hand-wm: main model | fix 1 | fix 2   (solid = model, ghost = MuJoCo truth)"
ALL_MODELS = {"main": ("main model", "models/main_seed0/model.pt"),
              "fix1": ("fix 1", "improve_blocks/runs/train_20261128_145545_fix1/model.pt"),
              "fix2": ("fix 2", "improve_blocks/runs/train_20261129_124749_fix2/model.pt")}
_fix3 = sorted((ROOT / "improve_blocks" / "runs").glob("train_*_fix3/model.pt"))
if _fix3:
    ALL_MODELS["fix3"] = ("fix 3", str(_fix3[-1].relative_to(ROOT)))
MODELS = [ALL_MODELS[k] for k in ("main", "fix1", "fix2")]


class Worlds:
    """One truth simulation, one hand-only simulation, three sets of predicted blocks."""

    def __init__(self, preds, seed, n_blocks):
        self.preds, self.n_req = preds, n_blocks
        self.rng = np.random.default_rng(seed)
        self.truth = HandEnv(source_name="play_compare_truth")
        self.hand = HandEnv(source_name="play_compare_hand")
        self.reset()

    def reset(self):
        self.truth.rng = np.random.default_rng(self.rng.integers(1 << 31))
        self.truth.reset(n_blocks=self.n_req)
        self.hand.reset(n_blocks=0)
        self.n = self.truth.n_blocks
        self.mask = np.arange(MAX_BLOCKS) < self.n
        start = block_states(self.truth)
        self.blocks = [start.copy() for _ in self.preds]
        self.prev_true = block_poses(self.truth)
        self.true = start.copy()

    def snap(self):
        self.blocks = [self.true.copy() for _ in self.preds]

    def step(self, ci):
        kp0, pose0 = self.hand.keypoints(), self.hand.state()["hand_pose"]
        self.truth.step(ci, log=False)
        self.hand.step(ci, log=False)
        hs = HandStep(kp0, self.hand.keypoints(), pose0, self.hand.state()["hand_pose"],
                      self.hand.action.copy())
        self.blocks = [p.step(b, self.mask, hs) for p, b in zip(self.preds, self.blocks)]
        true = block_states(self.truth, self.prev_true)
        self.prev_true, self.true = block_poses(self.truth), true


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--camera", nargs="?", const=0, type=int, default=None)
    ap.add_argument("--yaw-gain", type=float, default=2.0)
    ap.add_argument("--roll-gain", type=float, default=1.0)
    ap.add_argument("--models", default="main,fix1,fix2", help="comma list from: main, fix1, fix2, fix3")
    args = ap.parse_args()
    global MODELS, P
    MODELS = [ALL_MODELS[k] for k in args.models.split(",")]
    P = 420 if len(MODELS) <= 3 else 340

    preds = [make_predictor(f"model:{ROOT / path}") for _, path in MODELS]
    if args.camera is not None:
        from handwm.camera_source import CameraSource
        src = CameraSource(cam_index=args.camera, yaw_gain=args.yaw_gain, roll_gain=args.roll_gain)
    else:
        src = HandKeyboardSource()
    use_keys = isinstance(src, HandKeyboardSource)

    worlds = Worlds(preds, args.seed, args.blocks)
    dm = mujoco.MjModel.from_xml_string(build_hand_xml(ghosts=True))
    dd = mujoco.MjData(dm)
    ghost_mocap = [dm.body_mocapid[dm.body(f"ghost{i}").id] for i in range(MAX_BLOCKS)]
    sm = worlds.truth.model
    ghost_hand = [(dm.jnt_qposadr[dm.joint("g_" + sm.joint(j).name).id], sm.jnt_qposadr[j])
                  for j in range(sm.njnt) if not sm.joint(j).name.startswith("block")]
    g_x = dm.jnt_qposadr[dm.joint("g_hand_x").id]
    n_sim = sm.nq
    grader = Grader(build_hand_xml())
    renderer = mujoco.Renderer(dm, P, P)
    state = {"ghost": True, "top": True, "down": False}

    def on_mouse(event, u, v, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["down"] = True
        elif event == cv2.EVENT_LBUTTONUP:
            state["down"] = False
        if use_keys and state["down"] and state["top"] and v >= HEAD:
            src.pose[:2] = top_view_to_world((u % P) * 480 // P, (v - HEAD) * 480 // P, sm)

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 3 * P, P + HEAD + 24)
    cv2.setMouseCallback(WIN, on_mouse)
    print(__doc__)
    try:
        while True:
            t0 = time.perf_counter()
            key = cv2.waitKeyEx(1)
            if key == 27:
                break
            if key in (ord("r"), ord("R")):
                src.reset() if use_keys else src.calibrate()
                worlds.reset()
                continue
            if key in (ord("g"), ord("G")):
                state["ghost"] = not state["ghost"]
            if key in (ord("v"), ord("V")):
                state["top"] = not state["top"]
            if key in (ord("s"), ord("S")):
                worlds.snap()
            if use_keys:
                p = src.pose
                if key in KEY_LEFT:    p[0] -= src.STEP_XY
                elif key in KEY_RIGHT: p[0] += src.STEP_XY
                elif key in KEY_UP:    p[1] += src.STEP_XY
                elif key in KEY_DOWN:  p[1] -= src.STEP_XY
                elif key in (ord("q"), ord("Q")): p[2] += src.STEP_YAW
                elif key in (ord("e"), ord("E")): p[2] -= src.STEP_YAW
                elif key in (ord("a"), ord("A")): src.roll = max(src.roll - src.STEP_ROLL, -ROLL_LIMIT)
                elif key in (ord("d"), ord("D")): src.roll = min(src.roll + src.STEP_ROLL, ROLL_LIMIT)
                elif ord("1") <= key <= ord("4"):
                    src.shape = SHAPE_NAMES[key - ord("1")]
            elif key in (ord("c"), ord("C")):
                src.calibrate()

            worlds.step(src.read(monotonic()))
            true, n = worlds.true, worlds.n

            # shared part of the scene: model hand + translucent truth (hand and blocks)
            dd.qpos[:n_sim] = worlds.hand.data.qpos
            for gadr, sadr in ghost_hand:
                dd.qpos[gadr] = worlds.truth.data.qpos[sadr]
            if not state["ghost"]:
                dd.qpos[g_x] = 10.0
            for i in range(MAX_BLOCKS):
                on = state["ghost"] and i < n
                dd.mocap_pos[ghost_mocap[i]] = true[i, :3] if on else [2 + 0.2 * i, 3, -1]
                dd.mocap_quat[ghost_mocap[i]] = true[i, 3:7] if on else [1, 0, 0, 0]

            panels = []
            for (label, _), blocks in zip(MODELS, worlds.blocks):
                for i in range(n):
                    a = worlds.hand._bq[i]
                    dd.qpos[a:a + 3] = blocks[i, :3]
                    dd.qpos[a + 3:a + 7] = blocks[i, 3:7]
                mujoco.mj_kinematics(dm, dd)
                mujoco.mj_camlight(dm, dd)
                renderer.update_scene(dd, camera="top" if state["top"] else "persp")
                img = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                err = np.linalg.norm(blocks[:n, :3] - true[:n, :3], axis=1).mean() * 100
                ph, pb = grader.violations(worlds.truth.data.qpos, blocks[:, :3], blocks[:, 3:7], n)
                head = np.zeros((HEAD, P, 3), np.uint8)
                cv2.putText(head, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(head, f"error {err:.1f} cm   hand-in-block {int(ph.sum())}   "
                            f"block-overlap {int(pb.sum())}", (8, 37), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (220, 220, 220), 1)
                panels.append(np.vstack([head, img]))
            for k in range(1, len(panels)):              # thin divider between panels
                panels[k][:, :2] = 255
            frame = np.hstack(panels)
            if not use_keys:
                cam = src.preview()
                if cam is not None:
                    small = cv2.resize(cam, (160, 160 * cam.shape[0] // cam.shape[1]))
                    frame[HEAD:HEAD + small.shape[0], :small.shape[1]] = small
            foot = np.zeros((24, frame.shape[1], 3), np.uint8)
            cv2.putText(foot, f"{n} blocks   solid = model   ghost = MuJoCo truth   "
                        "V top/3D   G ghost   S snap   R new scene   ESC quit",
                        (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            cv2.imshow(WIN, np.vstack([frame, foot]))
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            spare = worlds.truth.CTRL_DT - (time.perf_counter() - t0)
            if spare > 0:
                time.sleep(spare)
    finally:
        renderer.close()
        if not use_keys:
            src.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
