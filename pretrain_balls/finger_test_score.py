"""Step 0: grade a world model on the finger-only test scenes (built by finger_test_make.py).

For every scene the model rolls out the 40 steps (2 s) from the true start state, fed the same
block-free hand keypoints it was trained with. The model checkpoint is only read.

Scenes are split by what MuJoCo did with the block:
  pushed     - the block's largest displacement during the 2 s is more than 5 mm
  untouched  - less than 1 mm (in between: "grazed", counted only in the overall rows)

Numbers (per finger mode and palm roll, and overall):
  response ratio     sum of the model's largest block displacements / sum of MuJoCo's, on pushed
                     scenes. 1 = right amount, ~0 = the model ignores the fingers.
  no reaction        share of pushed scenes where the model moves the block less than 1 mm
  direction error    median angle between the model's and MuJoCo's final displacement (pushed
                     scenes where both moved at least 5 mm / 1 mm)
  error at 2 s       mean distance between the model's and MuJoCo's block (pushed scenes),
                     next to the "block never moves" baseline (= how far MuJoCo moved it)
  false alarm        share of untouched scenes where the model moves the block more than 5 mm
  still-hand drift   control run: same scene, but the whole hand frozen at its start pose (no
                     finger motion at all). Median largest block displacement the model predicts.
                     MuJoCo's answer here is 0, so this is the model drifting on its own.

  python pretrain_balls/finger_test_score.py [--model models/main_seed0/model.pt] [--name main_seed0]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from handwm.predictors import HandStep, rollout
from handwm.wm_model import ModelPredictor

sys.path.insert(0, str(ROOT / "improve_blocks"))
from model_fix3 import register   # lets the loader read fix-2 and fix-3 checkpoints (no handwm edit)
register()

PUSHED_MM, UNTOUCHED_MM = 5.0, 1.0
MODE_ZH = {"thumb": "拇指", "index": "食指", "middle": "中指", "ring": "无名指", "little": "小指",
           "fist": "五指握拳"}
ROLL_ZH = {"chop": "手刀(竖)", "palm_down": "掌心朝下", "palm_up": "掌心朝上", "tilt45_down": "斜 45° 朝下"}


def run(pred, sc):
    n = len(sc["mode"])
    T = int(sc["steps"])
    trajs = np.zeros((n, T + 1, 13))
    mask = np.zeros(8, bool)
    mask[0] = True
    for i in range(n):
        s0 = np.zeros((8, 13))
        s0[:, 3] = 1.0
        s0[0] = sc["block"][i, 0]
        kp, hp, act = sc["keypoints"][i], sc["hand_pose"][i], sc["action"][i]
        hands = [HandStep(kp[t], kp[t + 1], hp[t], hp[t + 1], act[t]) for t in range(T)]
        trajs[i] = rollout(pred, s0, mask, hands)[:, 0]
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{n} scenes", flush=True)
    return trajs


def frozen(sc):
    """Same scenes with the hand frozen at step 0 (fingers stay open)."""
    f = dict(sc)
    f["keypoints"] = np.repeat(sc["keypoints"][:, :1], sc["keypoints"].shape[1], 1)
    f["hand_pose"] = np.repeat(sc["hand_pose"][:, :1], sc["hand_pose"].shape[1], 1)
    f["action"] = sc["action"].copy()
    f["action"][:, :, 4:] = 0
    return f


def per_scene(true, pred):
    """true / pred (n, T+1, 13) -> dict of per-scene numbers (metres, degrees)."""
    dt = true[:, :, :3] - true[:, :1, :3]
    dp = pred[:, :, :3] - pred[:, :1, :3]
    peak_t, peak_p = np.linalg.norm(dt, axis=-1).max(1), np.linalg.norm(dp, axis=-1).max(1)
    ft, fp = dt[:, -1, :2], dp[:, -1, :2]
    cos = (ft * fp).sum(-1) / np.maximum(np.linalg.norm(ft, axis=-1) * np.linalg.norm(fp, axis=-1), 1e-12)
    ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    ok_dir = (np.linalg.norm(ft, axis=-1) > 0.005) & (np.linalg.norm(fp, axis=-1) > 0.001)
    return dict(peak_true=peak_t, peak_pred=peak_p, angle=np.where(ok_dir, ang, np.nan),
                err_end=np.linalg.norm(pred[:, -1, :3] - true[:, -1, :3], axis=-1),
                static_end=np.linalg.norm(dt[:, -1], axis=-1))


def summarize(m, sel):
    pushed = sel & (m["peak_true"] > PUSHED_MM / 1000)
    untouched = sel & (m["peak_true"] < UNTOUCHED_MM / 1000)
    r = dict(scenes=int(sel.sum()), pushed=int(pushed.sum()), untouched=int(untouched.sum()))
    if pushed.any():
        r["response_ratio"] = float(m["peak_pred"][pushed].sum() / m["peak_true"][pushed].sum())
        r["no_reaction"] = float((m["peak_pred"][pushed] < UNTOUCHED_MM / 1000).mean())
        a = m["angle"][pushed]
        r["direction_err_deg"] = float(np.nanmedian(a)) if np.isfinite(a).any() else None
        r["err_end_cm"] = float(m["err_end"][pushed].mean() * 100)
        r["static_end_cm"] = float(m["static_end"][pushed].mean() * 100)
        r["true_push_cm"] = float(m["peak_true"][pushed].mean() * 100)
    r["still_drift_mm"] = float(np.median(m["still_drift"][sel]) * 1000)
    if untouched.any():
        r["false_alarm"] = float((m["peak_pred"][untouched] > PUSHED_MM / 1000).mean())
    return r


def fmt(r, k, f):
    v = r.get(k)
    return "-" if v is None else f.format(v)


def table(rows):
    head = ("| 组 | 场景 | 被推动 | 未碰到 | 真实推动距离 | 反应比例 | 完全没反应 | 方向误差 | "
            "2 秒误差 (模型 / 不动基线) | 误报 | 手完全不动时的漂移 |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|\n")
    lines = []
    for name, r in rows:
        lines.append(f"| {name} | {r['scenes']} | {r['pushed']} | {r['untouched']} | "
                     f"{fmt(r, 'true_push_cm', '{:.1f} cm')} | {fmt(r, 'response_ratio', '{:.2f}')} | "
                     f"{fmt(r, 'no_reaction', '{:.0%}')} | {fmt(r, 'direction_err_deg', '{:.0f}°')} | "
                     f"{fmt(r, 'err_end_cm', '{:.2f}')} / {fmt(r, 'static_end_cm', '{:.2f}')} cm | "
                     f"{fmt(r, 'false_alarm', '{:.0%}')} | {fmt(r, 'still_drift_mm', '{:.1f} mm')} |")
    return head + "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "main_seed0" / "model.pt"))
    ap.add_argument("--name", default=None, help="results folder name (default: from the model path)")
    ap.add_argument("--scenes", default=str(ROOT / "pretrain_balls" / "finger_test" / "scenes.npz"))
    args = ap.parse_args()
    model = Path(args.model)
    name = args.name or model.parent.name + ("" if model.stem == "model" else "_" + model.stem)
    stem = Path(args.scenes).stem
    out = Path(args.scenes).parent / "results" / (name if stem == "scenes" else f"{name}_{stem}")
    if out.exists():
        raise SystemExit(f"{out} already exists - not overwriting it. Use another --name.")
    sc = dict(np.load(args.scenes))
    print(f"model {model}  ->  {out}")
    pred = ModelPredictor(str(model))
    print("rollouts with the finger motion ...")
    trajs = run(pred, sc)
    print("control rollouts with the hand frozen ...")
    still = run(pred, frozen(sc))
    true = sc["block"].astype(np.float64)
    m = per_scene(true, trajs)
    m["still_drift"] = np.linalg.norm(still[:, :, :3] - still[:, :1, :3], axis=-1).max(1)
    modes, rolls = sc["mode"], sc["roll"]
    every = np.ones(len(modes), bool)
    rows_mode = [(MODE_ZH[k], summarize(m, modes == k)) for k in MODE_ZH]
    rows_roll = [(ROLL_ZH[k], summarize(m, rolls == k)) for k in ROLL_ZH if (rolls == k).any()]
    rows_all = [("全部", summarize(m, every))]
    cross = {f"{a}/{b}": summarize(m, (modes == a) & (rolls == b)) for a in MODE_ZH for b in ROLL_ZH
             if ((modes == a) & (rolls == b)).any()}
    out.mkdir(parents=True)
    np.savez_compressed(out / "predictions.npz", pred=trajs.astype(np.float32), still=still.astype(np.float32))
    (out / "results.json").write_text(json.dumps({
        "model": str(model), "scenes": str(args.scenes), "overall": rows_all[0][1],
        "by_mode": dict(zip(MODE_ZH, [r for _, r in rows_mode])),
        "by_roll": {k: summarize(m, rolls == k) for k in ROLL_ZH if (rolls == k).any()}, "by_mode_roll": cross,
        "per_scene": {k: v.tolist() for k, v in m.items()}}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    md = (f"# 只动手指测试：{name}\n\n模型：`{model}`，{len(modes)} 个场景，每个 2 秒（40 步）。\n\n"
          "## 总体\n\n" + table(rows_all) + "\n## 按手指\n\n" + table(rows_mode) +
          "\n## 按手掌翻转\n\n" + table(rows_roll) +
          "\n说明：被推动 = MuJoCo 里积木最大位移 > 5 mm；未碰到 = < 1 mm。反应比例 = 模型预测的积木最大位移之和 ÷ "
          "MuJoCo 的（1 最好，接近 0 = 无视手指）。完全没反应 = 被推动的场景里模型让积木动了不到 1 mm 的比例。"
          "方向误差 = 2 秒时位移方向的夹角（中位数）。2 秒误差旁边是“积木永远不动”这个最笨方法的误差，"
          "模型要比它小才算有用。误报 = 没碰到的场景里模型却让积木动了 5 mm 以上的比例。"
          "手完全不动时的漂移 = 对照：同一场景但整只手冻住不动，模型预测积木自己挪了多少"
          "（中位数，正确答案是 0）。\n")
    (out / "table.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
