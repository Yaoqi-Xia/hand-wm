"""Loss pieces for "fix 1" (approved by Xia on 2026-11-28). The original training code is not
changed; these are used only by improve_blocks/train_fix.py.

  contact weights : per block and step, from the TRUE data
                      moving   (true step moves > 0.5 mm or turns > 0.5 deg)     x5
                      still, but a hand keypoint within 6 cm of its centre      x2
                      other still blocks                                        x1
  overlap penalty : block-block penetration depth of the PREDICTED states, exact for two
                    cubes (separating-axis test, uses their orientation). Depth up to 1 mm is
                    free (true MuJoCo contacts overlap about that much); beyond it,
                    ((depth - 1 mm) / 5 mm)^2, summed over pairs, divided by active blocks.
"""
from __future__ import annotations

import itertools

import torch

from handwm.hand_scene import BLOCK_HALF, MAX_BLOCKS

MOVE_POS, MOVE_ROT = 0.0005, 0.5 * 3.141592653589793 / 180
NEAR_HAND = 0.06
W_MOVING, W_NEAR = 5.0, 2.0
PEN_FREE, PEN_UNIT = 0.001, 0.005
PAIRS = torch.tensor(list(itertools.combinations(range(MAX_BLOCKS), 2)))   # (28, 2)
_PAIRS_ON = {}


def contact_weights(s_t, s_t1, keypoints_t, mask):
    """s_t, s_t1 (B, N, 13) true states, keypoints_t (B, 21, 3) -> weights (B, N)."""
    dpos = (s_t1[..., :3] - s_t[..., :3]).norm(dim=-1)
    d = (s_t1[..., 3:7] * s_t[..., 3:7]).sum(-1).abs().clamp(max=1.0)
    dang = 2 * torch.arccos(d)
    moving = (dpos > MOVE_POS) | (dang > MOVE_ROT)
    dist = (s_t[:, :, None, :3] - keypoints_t[:, None, :, :]).norm(dim=-1).min(-1).values
    near = dist < NEAR_HAND
    w = torch.where(moving, torch.full_like(dpos, W_MOVING),
                    torch.where(near, torch.full_like(dpos, W_NEAR), torch.ones_like(dpos)))
    return w * mask.float()


def weighted_change_loss(pred, true, w):
    """change_loss of handwm/wm_model.py, but a weighted average over blocks."""
    lp = ((pred[..., :3] - true[..., :3]) / 0.005).pow(2).sum(-1)
    d = (pred[..., 3:7] * true[..., 3:7]).sum(-1)
    lr = 4 * (1 - d * d).clamp_min(0) / 0.05 ** 2
    return ((lp + lr) * w).sum() / w.sum().clamp_min(1)


def quat_to_mat(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def cube_penetration(pa, qa, pb, qb, half=BLOCK_HALF):
    """Penetration depth (m, >= 0) of two cubes; positions (..., 3), quaternions (..., 4).
    Separating-axis test over the 15 candidate axes; the depth is the smallest overlap."""
    A, B = quat_to_mat(qa), quat_to_mat(qb)                  # columns = box axes
    Ax, Bx = A.transpose(-1, -2), B.transpose(-1, -2)         # rows = box axes (..., 3, 3)
    cross = torch.cross(Ax[..., :, None, :].expand(*Ax.shape[:-2], 3, 3, 3),
                        Bx[..., None, :, :].expand(*Bx.shape[:-2], 3, 3, 3), dim=-1)
    cross = cross.reshape(*Ax.shape[:-2], 9, 3)
    cn = cross.norm(dim=-1, keepdim=True)
    valid = cn.squeeze(-1) > 1e-4                            # parallel edges give no axis
    cross = cross / cn.clamp_min(1e-4)
    L = torch.cat([Ax, Bx, cross], -2)                         # (..., 15, 3)
    ok = torch.cat([torch.ones_like(valid[..., :6]), valid], -1)
    ra = half * (L @ A).abs().sum(-1)                          # projection radius of box A
    rb = half * (L @ B).abs().sum(-1)
    t = ((pb - pa)[..., None, :] * L).sum(-1).abs()
    overlap = torch.where(ok, ra + rb - t, torch.full_like(t, 1e3))
    return overlap.min(-1).values.clamp_min(0)


def overlap_penalty(s, mask):
    """s (B, N, 13) predicted states, mask (B, N) -> scalar penalty."""
    if s.device not in _PAIRS_ON:            # moved once, outside CUDA-graph capture
        _PAIRS_ON[s.device] = (PAIRS[:, 0].to(s.device), PAIRS[:, 1].to(s.device))
    i, j = _PAIRS_ON[s.device]
    depth = cube_penetration(s[:, i, :3], s[:, i, 3:7], s[:, j, :3], s[:, j, 3:7])
    both = (mask[:, i] & mask[:, j]).float()
    pen = ((depth - PEN_FREE).clamp_min(0) / PEN_UNIT).pow(2) * both
    return pen.sum() / mask.float().sum().clamp_min(1)
