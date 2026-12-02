"""Fix 2 model ("方案二", approved by Xia on 2026-11-29): the object Transformer + relative geometry.

Same as handwm/wm_model.py's ObjectTransformer (4 layers, d=128, 4 heads, keypoint name tags,
type flags, same outputs), with three additions:

  (1) every block token gets 8 more input numbers (13 -> 21):
        nearest hand keypoint: its position relative to the block, in the block's own frame (3)
                               + distance (1)
        nearest OTHER real block: same (3 + 1)  (empty slots and the block itself are skipped;
                               no other block -> (0, 0, 0) and distance 4)
      all divided by 5 cm (one block width); vectors longer than 4 units are shortened to 4.
  (2) a table of every pair of tokens (29 x 29: 8 block slots then 21 keypoints, always in that
      order): sender position minus receiver position, turned into the receiver's own frame when
      the receiver is a block (keypoints have no orientation), / 5 cm, + distance -> 4 numbers.
  (3) in every layer, from that table:
        net A (4 -> 16 -> 4)   : a distance score per head, added to the attention scores
        net B (4 -> 32 -> 128) : extra content per head (4 x 32), added to what the sender
                                 passes to the receiver
      Both nets start with their last layer at zero, so training starts from a plain Transformer.

Implementation note for net B: sum_j P_ij (V_j + W2 h_ij + b2) = P V + W2 (sum_j P_ij h_ij) + b2
(the weights of a row sum to 1), so the 29 x 29 x 128 extra-content table is never stored -
identical maths, far less GPU memory.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.utils.checkpoint as ckpt

from handwm import wm_model
from handwm.wm_model import apply_change, block_features, keypoint_features

UNIT = 0.05          # 5 cm
MAX_UNITS = 4.0      # 20 cm


def quat_to_mat(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def _length(v):
    return (v.pow(2).sum(-1, keepdim=True) + 1e-12).sqrt()


def _scaled(v):
    """v in metres -> (v / 5 cm shortened to length <= 4, its length), last dim 3 + 1."""
    u = v / UNIT
    d = _length(u)
    k = (MAX_UNITS / d).clamp(max=1.0)
    return torch.cat([u * k, d * k], -1)


def to_local(R, v):
    """R (..., 3, 3) block rotation (columns = block axes), v (..., 3) world -> block frame."""
    return (R * v[..., :, None]).sum(-2)


def neighbour_features(s, mask, kp):
    """s (B, N, 13), mask (B, N), kp (B, 21, 3) -> (B, N, 8)."""
    pos, R = s[..., :3], quat_to_mat(s[..., 3:7])
    # nearest keypoint
    rel_k = kp[:, None, :, :] - pos[:, :, None, :]                  # (B, N, 21, 3)
    i_k = rel_k.pow(2).sum(-1).argmin(-1)                            # (B, N)
    near_k = torch.gather(rel_k, 2, i_k[..., None, None].expand(-1, -1, 1, 3)).squeeze(2)
    fk = _scaled(to_local(R, near_k))
    # nearest other real block
    N = s.shape[1]
    rel_b = pos[:, None, :, :] - pos[:, :, None, :]                  # (B, N, N, 3) [receiver, sender]
    d2 = rel_b.pow(2).sum(-1)
    bad = (~mask[:, None, :]) | torch.eye(N, dtype=torch.bool, device=s.device)[None]
    d2 = d2.masked_fill(bad, float("inf"))
    i_b = d2.argmin(-1)
    has = torch.isfinite(d2.min(-1).values)[..., None]               # (B, N, 1)
    near_b = torch.gather(rel_b, 2, i_b[..., None, None].expand(-1, -1, 1, 3)).squeeze(2)
    fb = _scaled(to_local(R, near_b))
    none = torch.cat([torch.zeros_like(fb[..., :3]), torch.full_like(fb[..., 3:], MAX_UNITS)], -1)
    fb = torch.where(has, fb, none)
    return torch.cat([fk, fb], -1)


def pair_table(s, kp):
    """(B, 29, 29, 4): row = receiver, column = sender; 8 block slots first, then 21 keypoints."""
    pos = torch.cat([s[..., :3], kp], 1)                              # (B, 29, 3)
    N = s.shape[1]
    D = pos[:, None, :, :] - pos[:, :, None, :]                       # (B, 29, 29, 3)
    R = quat_to_mat(s[..., 3:7])                                      # (B, N, 3, 3)
    blocks = to_local(R[:, :, None], D[:, :N])                        # block receivers: own frame
    D = torch.cat([blocks, D[:, N:]], 1)                              # keypoint receivers: world
    return _scaled(D)


class RelLayer(nn.Module):
    def __init__(self, d=128, heads=4, ff=512, bias_hidden=16, val_hidden=32):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.bias_net = nn.Sequential(nn.Linear(4, bias_hidden), nn.SiLU(), nn.Linear(bias_hidden, heads))
        self.val_in = nn.Sequential(nn.Linear(4, val_hidden), nn.SiLU())
        self.val_out = nn.Linear(val_hidden, d)                        # 128 = heads x 32
        for lin in (self.bias_net[-1], self.val_out):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, x, F, pad):
        B, L, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        score = q @ k.transpose(-1, -2) / math.sqrt(self.dh)            # (B, H, L, L)
        score = score + self.bias_net(F).permute(0, 3, 1, 2)            # net A
        score = score.masked_fill(pad[:, None, None, :], float("-inf"))
        P = score.softmax(-1)
        o = P @ v                                                        # (B, H, L, dh)
        hid = self.val_in(F)                                             # (B, L, L, val_hidden)
        agg = torch.einsum("bhij,bijc->bhic", P, hid)                    # (B, H, L, val_hidden)
        W = self.val_out.weight.view(self.h, self.dh, -1)                # (H, dh, val_hidden)
        o = o + torch.einsum("bhic,hdc->bhid", agg, W) + self.val_out.bias.view(1, self.h, 1, self.dh)
        x = x + self.out(o.transpose(1, 2).reshape(B, L, d))
        return x + self.ff(self.ln2(x))


class RelTransformer(nn.Module):
    """hand = dict(keypoints_t, keypoints_t1: (B, 21, 3), ...). Same call as ObjectTransformer."""

    def __init__(self, d_model=128, layers=4, heads=4, hand_input="keypoints", kp_index=True):
        super().__init__()
        assert hand_input == "keypoints"
        self.hand_input = hand_input
        self.config = dict(arch="rel_transformer", hand_input=hand_input, d_model=d_model,
                           layers=layers, heads=heads, kp_index=kp_index)
        self.block_in = nn.Linear(13 + 8, d_model)
        self.hand_in = nn.Linear(6, d_model)
        self.type_emb = nn.Embedding(2, d_model)
        self.kp_id = nn.Embedding(21, d_model) if kp_index else None
        self.layers = nn.ModuleList([RelLayer(d_model, heads, 4 * d_model) for _ in range(layers)])
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 6))
        self.recompute = True

    def forward(self, s, mask, hand):
        B, N = s.shape[:2]
        kp0 = hand["keypoints_t"]
        fb = torch.cat([block_features(s), neighbour_features(s, mask, kp0)], -1)
        tb = self.block_in(fb) + self.type_emb.weight[0]
        th = self.hand_in(keypoint_features(kp0, hand["keypoints_t1"])) + self.type_emb.weight[1]
        if self.kp_id is not None:
            th = th + self.kp_id.weight[None]
        x = torch.cat([tb, th], 1)
        F = pair_table(s, kp0)
        pad = torch.cat([~mask, torch.zeros(B, th.shape[1], dtype=torch.bool, device=s.device)], 1)
        for layer in self.layers:
            if self.training and torch.is_grad_enabled() and self.recompute:
                # memory saver only (same maths): keep each layer's input, recompute the rest in
                # the backward pass - the 29 x 29 pair tensors no longer pile up over 32-step rollouts
                x = ckpt.checkpoint(layer, x, F, pad, use_reentrant=False)
            else:
                x = layer(x, F, pad)
        return apply_change(s, self.out(x[:, :N]), mask)


def register():
    """Teach handwm's loader (build_model / load_model / ModelPredictor) the new architecture,
    without editing handwm/: patches the module attribute at runtime only."""
    if getattr(wm_model, "_fix2_registered", False):
        return
    orig = wm_model.build_model

    def build_model(config):
        c = dict(config)
        if c.get("arch") == "rel_transformer":
            c.pop("arch")
            return RelTransformer(**c)
        return orig(config)

    wm_model.build_model = build_model
    wm_model._fix2_registered = True
