"""Step 0 of the ball-pretraining comparison: build the finger-only test scenes (MuJoCo truth).

Each scene: one block resting on the table next to the hand. The palm is held completely still
(x, y, yaw, roll fixed); only the fingers move: bend from open to the target over 1 s
(20 steps), then back to open over 1 s (20 steps). 40 steps = 2 s in total.

  finger modes : thumb, index, middle, ring, little alone, and all five together ("fist")
  palm rolls   : chop (vertical, 0), palm down (-90 deg), palm up (+90 deg)
  placements   : 30 random block positions per (mode, roll), sampled around the path the
                 moving finger sweeps, so some are hit and some are just out of reach

6 x 3 x 30 = 540 scenes. Fixed random seed -> every run builds exactly the same scenes, so the
pretrained (B) and control (C) models are later graded on the same set.

Nothing in the existing project is modified: this only imports handwm/ and writes to
pretrain_balls/finger_test/scenes.npz.

  python pretrain_balls/finger_test_make.py [--per-combo 30] [--out ...]
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mujoco
import numpy as np

from handwm.hand_env import HandEnv, SPAWN_HALF
from handwm.hand_only import replay_hand_only
from handwm.hand_scene import BLOCK_HALF
from handwm.wm_data import canon_quat, finite_diff_velocity

MODES = {   # target bends [thumb, index, middle, ring, little]
    "thumb":  [1.0, 0, 0, 0, 0],
    "index":  [0, 1.0, 0, 0, 0],
    "middle": [0, 0, 1.0, 0, 0],
    "ring":   [0, 0, 0, 1.0, 0],
    "little": [0, 0, 0, 0, 1.0],
    "fist":   [0.9, 1.0, 1.0, 1.0, 1.0],      # same as the "fist" shape in the training data
}
FINGER_KP = {"thumb": range(1, 5), "index": range(5, 9), "middle": range(9, 13),
             "ring": range(13, 17), "little": range(17, 21), "fist": range(1, 21)}
ROLLS = {"chop": 0.0, "palm_down": -np.pi / 2, "palm_up": np.pi / 2}
# extra set (approved 2026-11-28): palm tilted 45 deg towards palm-down, so the index and middle
# fingers come low enough to reach a 5 cm block. Built separately into scenes_tilt45.npz.
EXTRA_ROLLS = {"tilt45_down": -np.pi / 4}
SETTLE, HALF = 10, 20          # settle ticks before recording; ticks per curl / uncurl
T = 2 * HALF
PLACE_TRIES = 300              # block positions tried per hand pose before drawing a new pose


def actions_for(pose, target):
    ramp = np.r_[np.arange(1, HALF + 1) / HALF, np.arange(HALF - 1, -1, -1) / HALF]   # 0.05..1..0
    a = np.tile(np.asarray(pose, float), (T, 1))
    a[:, 4:9] = ramp[:, None] * np.asarray(target)[None]
    return a


def settle(env, action, n):
    env.action = np.asarray(action, float)
    for _ in range(n):
        env._apply(env.action)
        env._physics_tick()


def block_touches_hand(env):
    d, m = env.data, env.model
    bg = m.body("block0").id
    hand = set(env._hand_geoms.tolist())
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = c.geom1, c.geom2
        if (m.geom_bodyid[g1] == bg and g2 in hand) or (m.geom_bodyid[g2] == bg and g1 in hand):
            if c.dist < 0.003:
                return True
    return False


def make_scene(env, env_h, rng, mode, roll):
    """Returns a dict, or None if this random draw had to be rejected."""
    pose = np.r_[rng.uniform(-0.06, 0.06, 2), rng.uniform(-np.pi, np.pi), roll, np.zeros(5)]
    acts = actions_for(pose, MODES[mode])
    # 1) hand alone: settle, then replay the finger motion to see where the finger sweeps
    env_h.reset(n_blocks=0, hand_pose=pose)
    settle(env_h, pose, SETTLE)
    q0 = env_h.data.qpos.copy()
    kp_pre, _ = replay_hand_only(env_h, q0, acts)
    # 2) block centre: near a random point the moving finger passes through, and not touching
    #    the hand at the start (cheap check, so try many positions for this hand pose)
    a = env._bq[0]
    for _ in range(PLACE_TRIES):
        t = rng.integers(0, T + 1)
        k = rng.choice(list(FINGER_KP[mode]))
        ang, r = rng.uniform(0, 2 * np.pi), rng.uniform(0.0, 0.06)
        c = kp_pre[t, k, :2] + r * np.array([np.cos(ang), np.sin(ang)])
        if np.abs(c).max() > SPAWN_HALF:
            continue
        yaw = rng.uniform(-np.pi, np.pi)
        q = q0.copy()
        q[a:a + 3] = [c[0], c[1], BLOCK_HALF]
        q[a + 3:a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        env.reset(n_blocks=1, init_qpos=q, init_qvel=np.zeros(env.model.nv))
        if not block_touches_hand(env):
            break
    else:
        return None
    # 3) full simulation with the block
    w0 = int(env.data.warning.number.sum())
    bpos, bquat, qpos = [env.data.qpos[a:a + 3].copy()], [env.data.qpos[a + 3:a + 7].copy()], \
        [env.data.qpos.copy()]
    for act in acts:
        env.action = act.copy()
        env._apply(env.action)
        env._physics_tick()
        bpos.append(env.data.qpos[a:a + 3].copy())
        bquat.append(env.data.qpos[a + 3:a + 7].copy())
        qpos.append(env.data.qpos.copy())
    if int(env.data.warning.number.sum()) > w0:
        return None
    # 4) the model's hand input: the same actions replayed without the block (as in training)
    kp, hp = replay_hand_only(env_h, q, acts)
    pos, quat = np.array(bpos), canon_quat(np.array(bquat))
    vel = np.zeros((T + 1, 6))
    lv, av = finite_diff_velocity(pos[1:], quat[1:], pos[:-1], quat[:-1])
    vel[1:, :3], vel[1:, 3:] = lv, av
    return dict(block=np.concatenate([pos, quat, vel], -1), keypoints=kp, hand_pose=hp,
                action=acts, qpos=np.array(qpos), init_qpos=q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-combo", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--rolls", default="chop,palm_down,palm_up",
                    help="comma list; tilt45_down for the extra set")
    ap.add_argument("--out", default=str(ROOT / "pretrain_balls" / "finger_test" / "scenes.npz"))
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists - not overwriting it. Delete it by hand to rebuild.")
    out.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    env, env_h = HandEnv(log_dir=out.parent / "_unused_logs"), HandEnv(log_dir=out.parent / "_unused_logs")
    rng = np.random.default_rng(args.seed)
    keys = ["block", "keypoints", "hand_pose", "action", "qpos", "init_qpos"]
    acc = {k: [] for k in keys}
    meta_mode, meta_roll = [], []
    t0, rejected = time.time(), 0
    all_rolls = {**ROLLS, **EXTRA_ROLLS}
    rolls = {k: all_rolls[k] for k in args.rolls.split(",")}
    total = len(MODES) * len(rolls) * args.per_combo
    for mode in MODES:
        for rname, roll in rolls.items():
            got = 0
            while got < args.per_combo:
                s = make_scene(env, env_h, rng, mode, roll)
                if s is None:
                    rejected += 1
                    continue
                for k in keys:
                    acc[k].append(s[k])
                meta_mode.append(mode)
                meta_roll.append(rname)
                got += 1
            done = len(meta_mode)
            print(f"  {mode:6s} {rname:9s} done  ({done}/{total}, {time.time() - t0:.0f} s, "
                  f"{rejected} draws rejected)", flush=True)
    np.savez_compressed(out, **{k: np.array(v, np.float64 if k in ("qpos", "init_qpos", "action")
                                            else np.float32) for k, v in acc.items()},
                        mode=np.array(meta_mode), roll=np.array(meta_roll),
                        seed=args.seed, steps=T)
    print(f"{total} scenes -> {out}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
