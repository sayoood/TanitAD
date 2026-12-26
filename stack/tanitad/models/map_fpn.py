"""refcv9 F1 (``PREREG_F1_MAP_LEVER_2026-11-30.md``, ``REFCV9_DESIGN.md`` R12): an FPN tap into the 10 cm map lift, plus an image-plane auxiliary loss on
the GT map re-projected into the camera image.

Opt-in: ``refc_v3_train.py --r9-map-fpn`` / ``--r9-map-pv-aux --w-map-pv-aux W`` (flag contract: ``tanitad/train/map_f1_flag.py``). OFF builds nothing:
the build, the state_dict, the forward and the loss are the tip's.

WHAT THE TWO PIECES ARE
  * :class:`MapFPNTap` -- ``fused = s8 + lat8(s8) + up(lat16(s16)) + up(lat32(s32))``: layer2 (the stride-8 map the lift reads today) + the up-sampled layer3
    (stride 16) + the up-sampled layer4 (stride 32), each through its own 1x1 projection to the lift's input width, summed RESIDUALLY on top of ``s8``.
    EVERY projection (weight AND bias) is ZERO-INITIALISED, so at step 0 ``fused == s8`` exactly and the lift, the near lift and every consumer read the
    tip's tensor bit for bit. Projecting BEFORE the up-sampling is the concat-then-1x1 of the design (the same linear map) at 1/16 and 1/64 of the memory:
    a 3584-channel s8 concat at B=16 would be ~1.5 GB of activations.
  * :class:`PvAuxHead` -- a small image-plane head (1x1 -> GELU -> 1x1) on the fused map that predicts the map head's classes (the 8 GT codes) per pixel.
    SMALL-init (last layer N(0, 0.01), zero bias; the first layer is torch's default) so the aux loss' gradient already reaches the FPN projections at step 0.
    It is training-only: it feeds NOTHING in the forward.
  * :func:`reproject_codes_to_pixels` -- the GT raster -> the image plane with the lift's OWN tensors: the lift's ``grid[:, ground]`` / ``valid[:, ground]``
    (``bev_lift.build_lift_geometry``: the clip's cylindrical rig camera, the per-clip extrinsic, ``(col, row) = (W-1)/2 + f*atan2(x, z), (H-1)/2 + f*y/hypot(x, z)``).
    NOTHING is re-derived: a pinhole formula here would be wrong on this cylindrical frame (the cylindrical-FOV trap).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from tanitad.data.semantic_map_gt_fine import FINE_CELL_M, N_FINE_CLASSES, NOT_SEEN_CODE

__all__ = ["MapFPNTap", "PvAuxHead", "ground_height_index", "reproject_codes_to_pixels", "pv_aux_loss", "PV_INIT_STD"]

#: the std of the aux head's LAST layer (a SMALL init, not zero: the first backward already moves the head AND reaches the FPN projections)
PV_INIT_STD = 0.01


class MapFPNTap(nn.Module):
    """``(s8 [B,C8,h,w], s16 [B,C16,h/2,w/2], s32 [B,C32,h/4,w/4]) -> [B,C8,h,w]``; every projection zero-initialised (``forward`` at init returns ``s8``)."""

    def __init__(self, d8: int, d16: int, d32: int):
        super().__init__()
        self.d8, self.d16, self.d32 = int(d8), int(d16), int(d32)
        self.lat8 = nn.Conv2d(self.d8, self.d8, 1)
        self.lat16 = nn.Conv2d(self.d16, self.d8, 1)
        self.lat32 = nn.Conv2d(self.d32, self.d8, 1)
        for m in (self.lat8, self.lat16, self.lat32):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, s8: Tensor, s16: Tensor, s32: Tensor) -> Tensor:
        if s16 is None or s32 is None:
            raise ValueError("[map-fpn] --r9-map-fpn is built but the forward handed the branch no stride-16 / stride-32 map: the FPN would fuse nothing "
                             "(the D-REFCV6-F3-WHITELIST class)")
        for name, t, d in (("s8", s8, self.d8), ("s16", s16, self.d16), ("s32", s32, self.d32)):
            if t.dim() != 4 or int(t.shape[1]) != d:
                raise ValueError(f"[map-fpn] {name} must be [B, {d}, h, w], got {tuple(t.shape)}")
        hw = tuple(int(v) for v in s8.shape[-2:])
        up16 = F.interpolate(self.lat16(s16), size=hw, mode="bilinear", align_corners=False)
        up32 = F.interpolate(self.lat32(s32), size=hw, mode="bilinear", align_corners=False)
        return s8 + (self.lat8(s8) + up16 + up32)

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))


class PvAuxHead(nn.Module):
    """``[B, C, h, w] -> [B, 8, h, w]`` image-plane class logits on the fused map (the map head's 8 GT codes)."""

    def __init__(self, d_in: int, d_hid: int = 64, n_classes: int = N_FINE_CLASSES):
        super().__init__()
        self.conv1 = nn.Conv2d(int(d_in), int(d_hid), 1)
        self.conv2 = nn.Conv2d(int(d_hid), int(n_classes), 1)
        nn.init.normal_(self.conv2.weight, std=PV_INIT_STD)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv2(F.gelu(self.conv1(x)))


def ground_height_index(heights_m) -> int:
    """The index of the ground plane (height 0.0 m) in the lift's height list; REFUSES a lift with no ground plane (nothing to re-project onto)."""
    hs = [float(h) for h in heights_m]
    for i, h in enumerate(hs):
        if abs(h) < 1e-9:
            return i
    raise ValueError(f"[map-fpn] the lift's heights {hs} hold no ground plane (0.0 m): the GT map cannot be re-projected")


def reproject_codes_to_pixels(codes: Tensor, grid_g: Tensor, valid_g: Tensor, feat_hw: tuple, *, lift_cell_m: float = 0.25,
                              fine_cell_m: float = FINE_CELL_M, n_classes: int = N_FINE_CLASSES) -> Tensor:
    """The GT 10 cm raster -> a per-pixel class target on the stride-8 feature map, through the lift's own ground-plane projection.

    ``codes`` ``[B, Xf, Yf]`` uint8 (``NOT_SEEN_CODE`` = unlabelled); ``grid_g`` ``[B, X4, Y4, 2]`` and ``valid_g`` ``[B, X4, Y4]`` = the lift's
    ``grid[:, ground]`` / ``valid[:, ground]`` (the SAME tensors the lift samples with: ``grid_sample`` coordinates, ``align_corners=False``).
    Each 0.25 m lift cell takes the 10 cm cell its CENTRE falls in (``floor((i + 0.5) * 0.25 / 0.1)``, the ``lift_valid_to_fine`` rule, so the two
    resolutions agree), lands on the feature pixel the lift would sample for it (nearest: ``k = ((g + 1) * n - 1) / 2``, rounded half up), and the pixel
    takes the MAJORITY class of the labelled cells that land on it (ties -> the lowest code). A pixel no labelled, lift-valid cell lands on is
    ``NOT_SEEN_CODE`` (ignored): a cell BEHIND the camera / outside the field / outside the rows is lift-invalid, so it lands NOWHERE. -> ``[B, h, w]`` long."""
    B, X4, Y4 = (int(v) for v in valid_g.shape)
    h, w = int(feat_hw[0]), int(feat_hw[1])
    if tuple(grid_g.shape) != (B, X4, Y4, 2):
        raise ValueError(f"grid_g must be [B={B}, {X4}, {Y4}, 2], got {tuple(grid_g.shape)}")
    if codes.dim() != 3 or int(codes.shape[0]) != B:
        raise ValueError(f"codes must be [B={B}, Xf, Yf], got {tuple(codes.shape)}")
    r = float(lift_cell_m) / float(fine_cell_m)
    rows = torch.floor((torch.arange(X4, device=codes.device, dtype=torch.float64) + 0.5) * r).long().clamp(max=int(codes.shape[1]) - 1)
    cols = torch.floor((torch.arange(Y4, device=codes.device, dtype=torch.float64) + 0.5) * r).long().clamp(max=int(codes.shape[2]) - 1)
    c = codes.index_select(1, rows).index_select(2, cols).long()                     # [B, X4, Y4]
    ok = valid_g.to(codes.device) & (c != NOT_SEEN_CODE) & (c < int(n_classes))
    g = grid_g.to(codes.device).to(torch.float64)
    px = torch.floor(((g[..., 0] + 1.0) * w - 1.0) / 2.0 + 0.5).long()
    py = torch.floor(((g[..., 1] + 1.0) * h - 1.0) / 2.0 + 0.5).long()
    ok = ok & (px >= 0) & (px < w) & (py >= 0) & (py < h)
    hw = h * w
    flat = (c.clamp(0, int(n_classes) - 1) * hw + py.clamp(0, h - 1) * w + px.clamp(0, w - 1)).reshape(B, -1)
    counts = torch.zeros(B, int(n_classes) * hw, device=codes.device, dtype=torch.float32)
    counts.scatter_add_(1, flat, ok.reshape(B, -1).to(torch.float32))
    counts = counts.reshape(B, int(n_classes), hw)
    tgt = counts.argmax(dim=1)
    tgt = torch.where(counts.sum(dim=1) > 0, tgt, torch.full_like(tgt, NOT_SEEN_CODE))
    return tgt.reshape(B, h, w)


def pv_aux_loss(logits: Tensor, target: Tensor, class_weight: Tensor | None = None) -> dict:
    """Weighted CE over the labelled pixels (``NOT_SEEN_CODE`` ignored). -> ``{loss, n_px}``; no labelled pixel -> an exact 0 ON THE GRAPH."""
    if logits.dim() != 4 or tuple(target.shape) != (int(logits.shape[0]),) + tuple(logits.shape[2:]):
        raise ValueError(f"logits {tuple(logits.shape)} vs target {tuple(target.shape)}")
    n = int((target != NOT_SEEN_CODE).sum())
    if n == 0:
        return {"loss": logits.sum() * 0.0, "n_px": 0}
    w = None if class_weight is None else class_weight.to(device=logits.device, dtype=logits.dtype)
    return {"loss": F.cross_entropy(logits, target.to(logits.device), weight=w, ignore_index=NOT_SEEN_CODE, reduction="mean"), "n_px": n}
