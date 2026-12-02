"""Fix 3 model (approved by Xia on 2026-11-30): fix 2 + signed SURFACE distances, wider network.

Changes against improve_blocks/model_fix2.py (which is not modified):
  * size: 4 layers, d = 256, 8 heads (32 numbers per head, as before)
  * surface distance = shortest distance between the two objects' surfaces; positive = gap,
    negative = how deep they cut into each other; / 5 cm, kept within +-4:
        block - block        separating-axis test over the 15 candidate axes
                             (exact when they overlap; when apart, it can only under-state the gap)
        block - keypoint     exact point-to-box distance (keypoint in the block's own frame)
        keypoint - keypoint  plain distance between the two points
        a token with itself  0
  * block token: 13 + 10 numbers. Nearest keypoint and nearest other real block, now chosen by
    SURFACE distance; for each: relative position in the block's frame (3) + centre distance (1)
    + surface distance (1). No other block -> (0, 0, 0, 4, 4).
  * pair table: 5 numbers per cell (relative position 3, centre distance 1, surface distance 1);
    the two small nets per layer take 5 inputs: 5 -> 16 -> 8 (distance score per head) and
    5 -> 32 -> 256 (extra content, 8 heads x 32).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.utils.checkpoint as ckpt

from handwm import wm_model
from handwm.hand_scene import BLOCK_HALF
from handwm.wm_model import apply_change, block_features, keypoint_features
from model_fix2 import MAX_UNITS, UNIT, RelLayer, _scaled, quat_to_mat, to_local

FEAT = 5


def point_box_distance(R, c, p, half=BLOCK_HALF):
    """Signed distance from points p (..., 3) to boxes (centre c (..., 3), rotation R (..., 3, 3))."""
    q = to_local(R, p - c).abs() - half
    outside = (q.clamp_min(0).pow(2).sum(-1) + 1e-12).sqrt()
    inside = q.max(-1).values.clamp(max=0.0)
    return torch.where(q.max(-1).values > 0, outside, inside)


def box_box_distance(Ra, ca, Rb, cb, half=BLOCK_HALF):
    """Signed surface distance of two equal cubes by the separating-axis test:
    max over the 15 axes of (gap along that axis). > 0: apart (a lower bound of the true gap),
    <= 0: overlapping, = minus the penetration depth (exact)."""
    Ra, Rb = torch.broadcast_tensors(Ra, Rb)
    ca, cb = torch.broadcast_tensors(ca, cb)
    Ax, Bx = Ra.transpose(-1, -2), Rb.transpose(-1, -2)          # rows = box axes
    cross = torch.cross(Ax[..., :, None, :].expand(*Ax.shape[:-2], 3, 3, 3),
                        Bx[..., None, :, :].expand(*Bx.shape[:-2], 3, 3, 3), dim=-1)
    cross = cross.reshape(*Ax.shape[:-2], 9, 3)
    cn = (cross.pow(2).sum(-1, keepdim=True) + 1e-12).sqrt()
    valid = cn.squeeze(-1) > 1e-4
    L = torch.cat([Ax, Bx, cross / cn.clamp_min(1e-4)], -2)         # (..., 15, 3)
    ok = torch.cat([torch.ones_like(valid[..., :6]), valid], -1)
    ra = half * (L @ Ra).abs().sum(-1)
    rb = half * (L @ Rb).abs().sum(-1)
    t = ((cb - ca)[..., None, :] * L).sum(-1).abs()
    gap = torch.where(ok, t - ra - rb, torch.full_like(t, -1e3))
    return gap.max(-1).values


def surface_tables(s, mask, kp):
    """Block-block (B, N, N) and block-keypoint (B, N, 21) signed surface distances in metres."""
    pos, R = s[..., :3], quat_to_mat(s[..., 3:7])
    N = s.shape[1]
    bb = box_box_distance(R[:, :, None], pos[:, :, None], R[:, None, :], pos[:, None, :])
    bb = bb * (1 - torch.eye(N, device=s.device, dtype=s.dtype))[None]
    bk = point_box_distance(R[:, :, None], pos[:, :, None], kp[:, None, :, :])
    return bb, bk


def _five(rel_local, surf):
    """rel (..., 3) metres + surface distance (...) metres -> (..., 5) in 5 cm units."""
    return torch.cat([_scaled(rel_local), (surf / UNIT).clamp(-MAX_UNITS, MAX_UNITS)[..., None]], -1)


def neighbour_features3(s, mask, kp, bb, bk):
    """(B, N, 10): nearest keypoint and nearest other real block, by surface distance."""
    pos, R = s[..., :3], quat_to_mat(s[..., 3:7])
    N = s.shape[1]
    rel_k = kp[:, None, :, :] - pos[:, :, None, :]                   # (B, N, 21, 3)
    i_k = bk.argmin(-1)
    near_k = torch.gather(rel_k, 2, i_k[..., None, None].expand(-1, -1, 1, 3)).squeeze(2)
    s_k = torch.gather(bk, 2, i_k[..., None]).squeeze(-1)
    fk = _five(to_local(R, near_k), s_k)
    rel_b = pos[:, None, :, :] - pos[:, :, None, :]                  # (B, N, N, 3)
    bad = (~mask[:, None, :]) | torch.eye(N, dtype=torch.bool, device=s.device)[None]
    d = bb.masked_fill(bad, float("inf"))
    i_b = d.argmin(-1)
    has = torch.isfinite(d.min(-1).values)[..., None]
    near_b = torch.gather(rel_b, 2, i_b[..., None, None].expand(-1, -1, 1, 3)).squeeze(2)
    s_b = torch.gather(bb, 2, i_b[..., None]).squeeze(-1)
    fb = _five(to_local(R, near_b), s_b)
    none = torch.cat([torch.zeros_like(fb[..., :3]), torch.full_like(fb[..., 3:], MAX_UNITS)], -1)
    return torch.cat([fk, torch.where(has, fb, none)], -1)


def pair_table3(s, kp, bb, bk):
    """(B, 29, 29, 5): row = receiver, column = sender (8 block slots, then 21 keypoints)."""
    pos = torch.cat([s[..., :3], kp], 1)
    N = s.shape[1]
    D = pos[:, None, :, :] - pos[:, :, None, :]
    R = quat_to_mat(s[..., 3:7])
    D = torch.cat([to_local(R[:, :, None], D[:, :N]), D[:, N:]], 1)
    kk = (D[:, N:, N:].pow(2).sum(-1) + 1e-12).sqrt()                  # keypoint-keypoint
    surf = torch.cat([torch.cat([bb, bk], 2),
                      torch.cat([bk.transpose(1, 2), kk], 2)], 1)      # (B, 29, 29)
    eye = torch.eye(surf.shape[1], device=s.device, dtype=s.dtype)[None]
    return _five(D, surf * (1 - eye))


class Rel3Layer(RelLayer):
    def __init__(self, d=256, heads=8, ff=1024, bias_hidden=16, val_hidden=32):
        super().__init__(d, heads, ff, bias_hidden, val_hidden)
        self.bias_net[0] = nn.Linear(FEAT, bias_hidden)
        self.val_in[0] = nn.Linear(FEAT, val_hidden)


class Rel3Transformer(nn.Module):
    def __init__(self, d_model=256, layers=4, heads=8, hand_input="keypoints", kp_index=True):
        super().__init__()
        assert hand_input == "keypoints"
        self.hand_input = hand_input
        self.config = dict(arch="rel3_transformer", hand_input=hand_input, d_model=d_model,
                           layers=layers, heads=heads, kp_index=kp_index)
        self.block_in = nn.Linear(13 + 10, d_model)
        self.hand_in = nn.Linear(6, d_model)
        self.type_emb = nn.Embedding(2, d_model)
        self.kp_id = nn.Embedding(21, d_model) if kp_index else None
        self.layers = nn.ModuleList([Rel3Layer(d_model, heads, 4 * d_model) for _ in range(layers)])
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 6))
        self.recompute = True

    def forward(self, s, mask, hand):
        B, N = s.shape[:2]
        kp0 = hand["keypoints_t"]
        bb, bk = surface_tables(s, mask, kp0)
        fb = torch.cat([block_features(s), neighbour_features3(s, mask, kp0, bb, bk)], -1)
        tb = self.block_in(fb) + self.type_emb.weight[0]
        th = self.hand_in(keypoint_features(kp0, hand["keypoints_t1"])) + self.type_emb.weight[1]
        if self.kp_id is not None:
            th = th + self.kp_id.weight[None]
        x = torch.cat([tb, th], 1)
        F = pair_table3(s, kp0, bb, bk)
        pad = torch.cat([~mask, torch.zeros(B, th.shape[1], dtype=torch.bool, device=s.device)], 1)
        for layer in self.layers:
            if self.training and torch.is_grad_enabled() and self.recompute:
                x = ckpt.checkpoint(layer, x, F, pad, use_reentrant=False)
            else:
                x = layer(x, F, pad)
        return apply_change(s, self.out(x[:, :N]), mask)


def register():
    """Let handwm's loader read fix-3 (and fix-2) checkpoints, without editing handwm/."""
    import model_fix2
    model_fix2.register()
    if getattr(wm_model, "_fix3_registered", False):
        return
    orig = wm_model.build_model

    def build_model(config):
        c = dict(config)
        if c.get("arch") == "rel3_transformer":
            c.pop("arch")
            return Rel3Transformer(**c)
        return orig(config)

    wm_model.build_model = build_model
    wm_model._fix3_registered = True
