"""Train "fix 1" (approved by Xia on 2026-11-28): the main model's recipe with three changes.

  1. contact weights in both stages  (moving x5, still but hand within 6 cm x2, others x1)
  2. block-block overlap penalty in stage 2 (exact cube penetration beyond 1 mm, weight 1)
  3. stage 1 twice as long (60000 steps instead of 30000)

Same data, same architecture (Transformer 4 layers / 128 / 4 heads, keypoint index), same noise,
same stage 2 (15000 steps, rollouts 8 -> 16 -> 32). The original scripts/train_wm.py is not
changed (its helpers are imported). Output: improve_blocks/runs/train_<time>_<tag>/

  python improve_blocks/train_fix.py            # fix 1
  python improve_blocks/train_fix.py --smoke    # short code check
  python improve_blocks/train_fix.py --arch rel --tag fix2   # fix 2 (approved 2026-11-29)
  python improve_blocks/train_fix.py --arch rel3 --still-weight 5 --tag fix3   # fix 3 (2026-11-30)
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from fix_losses import (W_MOVING, W_NEAR, contact_weights, overlap_penalty,
                        weighted_change_loss)
from handwm.wm_data import WindowSampler, excluded_clips, load_states, split_indices, subset
from handwm.wm_model import build_model, save_model
from train_wm import add_noise, hand_at, lr_at, to_dev, validate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "hand_blocks_v2"))
    ap.add_argument("--tag", default="fix1")
    ap.add_argument("--arch", default="transformer", choices=["transformer", "rel", "rel3"],
                    help="rel = fix 2 model (model_fix2.py); rel3 = fix 3 model (model_fix3.py, 256 wide)")
    ap.add_argument("--d-model", type=int, default=None, help="rel3 only: width (default 256)")
    ap.add_argument("--heads", type=int, default=None, help="rel3 only: attention heads (default 8)")
    ap.add_argument("--still-weight", type=float, default=0.0,
                    help="fix 3: stage-2 weight for blocks whose TRUE displacement stays < 1 mm over the "
                         "whole rollout window (0 = off, as in fix 1 / fix 2)")
    ap.add_argument("--max-train-blocks", type=int, default=5)
    ap.add_argument("--stage1-steps", type=int, default=60000)
    ap.add_argument("--batch1", type=int, default=256)
    ap.add_argument("--lr1", type=float, default=3e-4)
    ap.add_argument("--noise-pos", type=float, default=0.001)
    ap.add_argument("--noise-rot", type=float, default=0.01)
    ap.add_argument("--noise-vel", type=float, default=0.02)
    ap.add_argument("--noise-angvel", type=float, default=0.2)
    ap.add_argument("--noise-kp", type=float, default=0.001)
    ap.add_argument("--noise-act-xy", type=float, default=0.002)
    ap.add_argument("--noise-act-angle", type=float, default=0.02)
    ap.add_argument("--noise-act-bend", type=float, default=0.02)
    ap.add_argument("--stage2-steps", type=int, default=15000)
    ap.add_argument("--rollout", default="8,16,32")
    ap.add_argument("--batch2", type=int, default=64)
    ap.add_argument("--lr2", type=float, default=1e-4)
    ap.add_argument("--overlap-weight", type=float, default=1.0)
    ap.add_argument("--no-contact-weights", action="store_true")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--val-horizon", type=int, default=50)
    ap.add_argument("--val-clips", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-cuda-graph", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-shards", type=int, default=None, help="load fewer shards (smoke tests)")
    a = ap.parse_args()
    if a.smoke:
        a.stage1_steps, a.stage2_steps, a.val_every, a.val_clips = 600, 600, 300, 20
        a.tag = a.tag + "_smoke"

    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    a.act_noise_sd = torch.tensor([a.noise_act_xy] * 2 + [a.noise_act_angle] * 2 +
                                  [a.noise_act_bend] * 5, device=device)
    out = Path(__file__).resolve().parent / "runs" / f"train_{time.strftime('%Y%m%d_%H%M%S')}_{a.tag}"
    out.mkdir(parents=True, exist_ok=False)
    print(f"device: {device}   output: {out}", flush=True)

    print("loading data ...", flush=True)
    d = load_states(a.data, max_shards=a.max_shards)
    excl = excluded_clips(a.data)
    sp = split_indices(d, a.max_train_blocks, exclude=excl)
    train, val = subset(d, sp["train"]), subset(d, sp["val"])
    sizes = {k: int(len(v)) for k, v in sp.items()}
    print(f"clips: {sizes}", flush=True)

    if a.arch == "rel":
        from model_fix2 import RelTransformer
        model = RelTransformer().to(device)
    elif a.arch == "rel3":
        from model_fix3 import Rel3Transformer
        kw = {k: v for k, v in (("d_model", a.d_model), ("heads", a.heads)) if v is not None}
        model = Rel3Transformer(**kw).to(device)
    else:
        model = build_model(dict(arch="transformer", hand_input="keypoints", kp_index=True)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    settings = {**{k: v for k, v in vars(a).items() if k != "act_noise_sd"}, "device": device,
                "excluded_clips": excl, "split_sizes": sizes, "parameters": n_params,
                "model_config": model.config, "weights": {"moving": W_MOVING, "near_hand": W_NEAR},
                "recipe": "contact weights + overlap penalty (stage 2) + 2x stage 1"
                + {"rel": " + relative geometry model (fix 2)",
                   "rel3": " + surface distances, 256 wide (fix 3)"}.get(a.arch, " (fix 1)")
                + (f" + never-touched blocks x{a.still_weight:g} in stage 2" if a.still_weight > 0 else "")}
    (out / "settings.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")

    log = open(out / "log.csv", "w", newline="", encoding="utf-8")
    logw = csv.writer(log)
    logw.writerow(["stage", "step", "rollout_K", "lr", "train_loss", "overlap_pen",
                   f"val_err_cm_at_{a.val_horizon}", "minutes"])
    best = float("inf")
    t0 = time.time()

    def train_step_fn(stage, K, b, opt):
        s = b["blocks"][:, 0]
        loss = 0.0
        pen = torch.zeros((), device=s.device)
        if stage == 2 and a.still_weight > 0:   # fix 3: blocks the hand never touches in this window
            p = b["blocks"][:, :, :, :3]
            never = (p - p[:, :1]).norm(dim=-1).max(1).values < 0.001          # (B, N)
        for t in range(K):
            h = hand_at(b, t)
            if a.no_contact_weights:
                w = b["mask"].float()
            else:
                w = contact_weights(b["blocks"][:, t], b["blocks"][:, t + 1], b["keypoints"][:, t], b["mask"])
            if stage == 2 and a.still_weight > 0:
                w = torch.where(never & b["mask"], torch.full_like(w, a.still_weight), w)
            if stage == 1:
                s, h = add_noise(s, h, b["mask"], a)
            s = model(s, b["mask"], h)
            loss = loss + weighted_change_loss(s, b["blocks"][:, t + 1], w)
            if stage == 2 and a.overlap_weight > 0:
                pen = pen + overlap_penalty(s, b["mask"])
        loss, pen = loss / K, pen / K
        total = loss + a.overlap_weight * pen
        opt.zero_grad(set_to_none=False)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
        opt.step()
        return torch.stack([loss.detach(), pen.detach()])

    def run_stage(stage, steps, batch, base_lr, ks):
        nonlocal best
        if steps <= 0:
            return
        use_graph = device == "cuda" and not a.no_cuda_graph
        lr_t = torch.tensor(base_lr, device=device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr_t if use_graph else base_lr,
                                weight_decay=a.weight_decay, capturable=use_graph)
        graphs = {}

        def get_graph(K):
            if K not in graphs:
                bufs = to_dev(WindowSampler(train, K, rng).sample(batch), device)
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    for _ in range(3):
                        train_step_fn(stage, K, bufs, opt)
                torch.cuda.current_stream().wait_stream(side)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    lv = train_step_fn(stage, K, bufs, opt)
                graphs[K] = (g, bufs, lv)
            return graphs[K]

        per_k = steps // len(ks)
        run = None
        for i in range(steps):
            K = ks[min(i // max(per_k, 1), len(ks) - 1)]
            lr = lr_at(i, steps, base_lr)
            batch_np = WindowSampler(train, K, rng).sample(batch)
            if use_graph:
                g, bufs, lv_t = get_graph(K)
                lr_t.fill_(lr)
                for k, v in batch_np.items():
                    bufs[k].copy_(torch.as_tensor(v), non_blocking=False)
                g.replay()
            else:
                for gr in opt.param_groups:
                    gr["lr"] = lr
                lv_t = train_step_fn(stage, K, to_dev(batch_np, device), opt)
            last = i == steps - 1
            if (i + 1) % 50 == 0 or last or run is None:
                lv = lv_t.cpu().numpy()
                run = lv if run is None else 0.9 * run + 0.1 * lv
            if (i + 1) % a.val_every == 0 or last:
                v = validate(model, val, device, a.val_horizon, a.val_clips)
                mins = (time.time() - t0) / 60
                logw.writerow([stage, i + 1, K, f"{lr:.2e}", f"{run[0]:.4f}", f"{run[1]:.4f}",
                               f"{v:.3f}", f"{mins:.1f}"])
                log.flush()
                print(f"[stage {stage}] step {i + 1}/{steps}  K={K}  loss {run[0]:.3f}  "
                      f"overlap {run[1]:.3f}  val error after {a.val_horizon} steps {v:.2f} cm  "
                      f"({mins:.1f} min)", flush=True)
                if stage == 2 and v < best:
                    best = v
                    save_model(model, out / "model.pt", {"val_err_cm": v, "settings": settings})

    print("\n=== stage 1: one-step training with input noise + contact weights ===", flush=True)
    run_stage(1, a.stage1_steps, a.batch1, a.lr1, [1])
    save_model(model, out / "model_onestep.pt", {"settings": settings})
    print("\n=== stage 2: rollout training + overlap penalty ===", flush=True)
    run_stage(2, a.stage2_steps, a.batch2, a.lr2, [int(k) for k in a.rollout.split(",")])
    log.close()
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min -> {out}", flush=True)


if __name__ == "__main__":
    main()
