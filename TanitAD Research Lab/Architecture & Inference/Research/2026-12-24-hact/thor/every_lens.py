"""every_lens.py check | half|turned|untold <arguments of hact2_free.py look> : the run read alone with today's front picture as another camera would show it (card H-HACT2-28, reported beside, no marks). Nothing is trained.

half    both front pictures at half the resolution, brought back to scale
turned  the camera turned 3 degrees down and 2 degrees about its own axis: the picture drawn anew for that camera, and its calibration told
untold  the same turned picture with the old calibration; this must cost something, or ``turned`` says nothing
A camera at another height or place cannot be made from a recorded picture (what stands above the road would look different), so it is not tried. What the turned picture no longer holds at its edge repeats the last row or column.
check   the drawing itself, on made-up pictures: a thing seen in the old picture must stand in the new one where the new calibration says"""
import math
import os
import sys

import torch
import torch.nn.functional as F

CODE = os.environ.get("CODE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [CODE + "/stack", CODE + "/stack/scripts"]
import hact2_free as FR  # noqa: E402
import hact2_train as TR  # noqa: E402
from tanitad.models import hact2 as H  # noqa: E402

DOWN, ROLL = 3.0, 2.0


def turn(down: float = DOWN, roll: float = ROLL) -> torch.Tensor:
    """[3, 3]: a direction in the new camera's frame (right, down, ahead) -> in the old one's."""
    a, b = math.radians(down), math.radians(roll)
    x = torch.tensor([[1, 0, 0], [0, math.cos(a), math.sin(a)], [0, -math.sin(a), math.cos(a)]], dtype=torch.float64)      # ahead of the new camera lies below ahead of the old one
    z = torch.tensor([[math.cos(b), -math.sin(b), 0], [math.sin(b), math.cos(b), 0], [0, 0, 1]], dtype=torch.float64)
    return x @ z


def drawn(im: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Pictures [P, 416, 1024, 3] (uint8) of the old camera -> as the new one shows them."""
    h, w = im.shape[1:3]
    v, u = torch.meshgrid(torch.arange(h, dtype=torch.float64), torch.arange(w, dtype=torch.float64), indexing="ij")
    az, dn = (u - (w - 1) / 2) / H.F_REF, (v - (h - 1) / 2) / H.F_REF
    c = torch.stack([torch.sin(az), dn, torch.cos(az)], -1) @ m.T
    x = (w - 1) / 2 + H.F_REF * torch.atan2(c[..., 0], c[..., 2])
    y = (h - 1) / 2 + H.F_REF * c[..., 1] / c[..., [0, 2]].norm(dim=-1)
    g = torch.stack([(x + 0.5) / w * 2 - 1, (y + 0.5) / h * 2 - 1], -1).float().expand(len(im), h, w, 2)
    out = F.grid_sample(im.permute(0, 3, 1, 2).float(), g, mode="bilinear", padding_mode="border", align_corners=False)
    return out.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)


def told(rig: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    return torch.cat([(rig[..., :9].reshape(*rig.shape[:-1], 3, 3) @ m.to(rig)).flatten(-2), rig[..., 9:]], -1)


def coarse(im: torch.Tensor) -> torch.Tensor:
    x = F.avg_pool2d(im.permute(0, 3, 1, 2).float(), 2)
    return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)


def check() -> None:
    rig = torch.tensor([[0.0, 0, 1, -1, 0, 0, 0, -1, 0, 1.5, 0.0, 1.6]])
    g, bad = torch.Generator().manual_seed(0), 0
    v, u = torch.meshgrid(torch.arange(416.0), torch.arange(1024.0), indexing="ij")
    px = lambda q: ((q[0, 0, 0] + 1) / 2 * 1024 - 0.5, (q[0, 0, 1] + 1) / 2 * 416 - 0.5)
    m, off = turn(), []
    for _ in range(40):
        p = torch.tensor([[[8 + 40 * float(torch.rand(1, generator=g)), 30 * float(torch.rand(1, generator=g)) - 15]]])
        z = 2 * torch.rand(1, generator=g)
        (a, ok), (b, ok2) = H.project(p, z, rig), H.project(p, z, told(rig, m))
        if not (ok.all() and ok2.all()):
            continue
        (x0, y0), (x1, y1) = px(a), px(b)
        pic = (255 * torch.exp(-((u - x0) ** 2 + (v - y0) ** 2) / 50)).to(torch.uint8)[None, ..., None].expand(1, 416, 1024, 3)
        q = drawn(pic, m)[0, ..., 0].float()
        d = math.hypot(float((q * u).sum() / q.sum() - x1), float((q * v).sum() / q.sum() - y1))
        off.append(d)
        bad += math.hypot(float(x1 - x0), float(y1 - y0)) < 5                  # the thing must have moved, or the check says nothing
    im = (torch.rand(1, 416, 1024, 3, generator=g) * 255).to(torch.uint8)
    same = torch.equal(drawn(im, turn(0, 0)), im)
    print(f"ZZLENS_CHECK {'PASS' if len(off) >= 25 and max(off) < 1.0 and same and bad < 5 else 'FAIL'}: {len(off)} things, at most {max(off):.2f} pixels off; no turn changes nothing: {same}")


def main() -> int:
    how, argv = sys.argv[1], sys.argv[2:]
    if how == "check":
        check()
        return 0
    if how not in ("half", "turned", "untold") or "--cameras" in argv:
        raise SystemExit("ZZREFUSE_lens: half, turned or untold, with today's picture only")
    m, see = turn(), TR.see

    def other(model, vit, b, im, at, *q, **k):
        if how == "half":
            return see(model, vit, b, coarse(im), at, *q, **k)
        return see(model, vit, {**b, "rig": told(b["rig"], m)} if how == "turned" else b, drawn(im, m), at, *q, **k)
    TR.see = other
    return FR.main(["look", *argv])


if __name__ == "__main__":
    sys.exit(main())
