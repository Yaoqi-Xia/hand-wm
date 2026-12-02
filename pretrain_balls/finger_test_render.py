"""Step 0: short comparison animations for the finger-only test (model vs MuJoCo).

For each finger mode, the pushed scene where MuJoCo moved the block the most (if the finger
never pushes the block, the untouched scene where the model wrongly moves it the most). Solid blue block = the
model's prediction, solid hand = the hand the model is fed (block-free replay); translucent block
and hand = MuJoCo truth. Writes <results>/videos/<mode>.gif and .mp4.

  python pretrain_balls/finger_test_render.py [--name main_seed0]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import mujoco
import numpy as np

from handwm.hand_env import HandEnv
from handwm.hand_scene import BLOCK_HALF, MAX_BLOCKS, build_hand_xml

MODE_EN = {"thumb": "thumb", "index": "index", "middle": "middle", "ring": "ring",
           "little": "little", "fist": "all five (fist)"}


def hand_only_qpos(env, init_qpos, actions):
    q = np.array(init_qpos, float).copy()
    for i in range(MAX_BLOCKS):
        a = env._bq[i]
        q[a:a + 3] = [2 + 0.2 * i, 2, BLOCK_HALF]
        q[a + 3:a + 7] = [1, 0, 0, 0]
    env.reset(n_blocks=0, init_qpos=q, init_qvel=np.zeros(env.model.nv))
    out = [env.data.qpos.copy()]
    for a in actions:
        env.action = np.asarray(a, float)
        env._apply(env.action)
        env._physics_tick()
        out.append(env.data.qpos.copy())
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main_seed0")
    ap.add_argument("--scenes", default=str(ROOT / "pretrain_balls" / "finger_test" / "scenes.npz"))
    args = ap.parse_args()
    stem = Path(args.scenes).stem
    res = Path(args.scenes).parent / "results" / (args.name if stem == "scenes" else f"{args.name}_{stem}")
    sc = np.load(args.scenes)
    pred = np.load(res / "predictions.npz")["pred"]
    true = sc["block"]
    out = res / "videos"
    out.mkdir(exist_ok=True)
    env = HandEnv(log_dir=out / "_unused_logs")
    dm = mujoco.MjModel.from_xml_string(build_hand_xml(ghosts=True))
    # clearer colours: model block = solid blue, MuJoCo truth block = translucent red
    dm.geom_rgba[dm.geom("block0").id] = [0.15, 0.45, 1.0, 1.0]
    dm.geom_rgba[dm.geom("ghost0").id] = [1.0, 0.1, 0.1, 0.45]
    dd = mujoco.MjData(dm)
    sm = mujoco.MjModel.from_xml_string(build_hand_xml())
    gm0 = dm.body_mocapid[dm.body("ghost0").id]
    ghost_mocap = [dm.body_mocapid[dm.body(f"ghost{i}").id] for i in range(MAX_BLOCKS)]
    ghost_hand = [(dm.jnt_qposadr[dm.joint("g_" + sm.joint(j).name).id], sm.jnt_qposadr[j])
                  for j in range(sm.njnt) if not sm.joint(j).name.startswith("block")]
    bq0 = sm.joint("block0").qposadr[0]
    W, Hh = 560, 420
    r3d, rtop = mujoco.Renderer(dm, Hh, W), mujoco.Renderer(dm, Hh, Hh)
    peak = np.linalg.norm(true[:, :, :3] - true[:, :1, :3], axis=-1).max(1)
    for mode in MODE_EN:
        idx = np.flatnonzero(sc["mode"] == mode)
        if peak[idx].max() > 0.005:
            i, kind = int(idx[np.argmax(peak[idx])]), "pushed"
        else:   # this finger never reaches the block: show the model's biggest false alarm instead
            pk = np.linalg.norm(pred[idx, :, :3] - pred[idx, :1, :3], axis=-1).max(1)
            i, kind = int(idx[np.argmax(pk)]), "not touched (false alarm)"
        q_hand = hand_only_qpos(env, sc["init_qpos"][i], sc["action"][i])
        q_true = sc["qpos"][i]
        vw = cv2.VideoWriter(str(out / f"{mode}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W + Hh, Hh))
        gif = []
        for k in range(len(q_true)):
            dd.qpos[:sm.nq] = q_hand[k]
            dd.qpos[bq0:bq0 + 3] = pred[i, k, :3]
            dd.qpos[bq0 + 3:bq0 + 7] = pred[i, k, 3:7]
            for g, s in ghost_hand:
                dd.qpos[g] = q_true[k][s]
            for j, gm in enumerate(ghost_mocap):
                dd.mocap_pos[gm] = true[i, k, :3] if gm == gm0 else [2 + 0.2 * j, 3, -1]
                dd.mocap_quat[gm] = true[i, k, 3:7] if gm == gm0 else [1, 0, 0, 0]
            mujoco.mj_kinematics(dm, dd)
            mujoco.mj_camlight(dm, dd)
            r3d.update_scene(dd, camera="persp")
            rtop.update_scene(dd, camera="top")
            frame = cv2.cvtColor(np.hstack([r3d.render(), rtop.render()]), cv2.COLOR_RGB2BGR)
            err = np.linalg.norm(pred[i, k, :3] - true[i, k, :3]) * 100
            cv2.putText(frame, f"{MODE_EN[mode]} / {sc['roll'][i]} / {kind}   t = {k * 0.05:3.1f} s   "
                        f"error {err:.1f} cm", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, "BLUE solid: world model    RED translucent: MuJoCo truth",
                        (10, Hh - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            vw.write(frame)
            gif.append(cv2.cvtColor(cv2.resize(frame, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA),
                                    cv2.COLOR_BGR2RGB))
        vw.release()
        from PIL import Image
        imgs = [Image.fromarray(f).quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in gif]
        imgs[0].save(out / f"{mode}.gif", save_all=True, append_images=imgs[1:], duration=100, loop=0,
                     optimize=True)
        print(f"  {mode}: scene {i} ({kind}, {sc['roll'][i]}, MuJoCo push {peak[i] * 100:.1f} cm) -> {out / mode}.gif")


if __name__ == "__main__":
    main()
