"""nms_iou.py -- MM 4a3d05 2026-12-21: footprint-overlap NMS for the R10-H box slots (AMENDMENT1_DETFIT.md's named fallback lever).
BEV footprints = rotated rectangles (x, y, l, w, yaw); IoU by convex polygon clipping (Sutherland-Hodgman), exact for rectangles.
Rule (same frame as detection_nms.centre_nms_keep): slots with p < P_FLOOR are always kept; the rest in descending p (stable), a slot is
dropped iff its footprint IoU with an already-kept slot is >= t. Pairs whose centres are farther apart than half the sum of the two
diagonals cannot overlap and are skipped (exact, not an approximation).
"""
import math

import numpy as np

P_FLOOR = 0.05


def rect(x, y, l, w, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + dx * c - dy * s, y + dx * s + dy * c) for dx, dy in ((l / 2, w / 2), (-l / 2, w / 2), (-l / 2, -w / 2), (l / 2, -w / 2))]


def area(P):
    return 0.5 * abs(sum(P[i][0] * P[(i + 1) % len(P)][1] - P[(i + 1) % len(P)][0] * P[i][1] for i in range(len(P)))) if len(P) >= 3 else 0.0


def _ccw(P):
    s = sum(P[i][0] * P[(i + 1) % len(P)][1] - P[(i + 1) % len(P)][0] * P[i][1] for i in range(len(P)))
    return P if s > 0 else P[::-1]


def clip(subj, clp):
    out = list(subj)
    clp = _ccw(clp)
    for i in range(len(clp)):
        a, b = clp[i], clp[(i + 1) % len(clp)]
        inp, out = out, []
        if not inp:
            break

        def inside(p):
            return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0

        def inter(p, q):
            x1, y1, x2, y2 = p[0], p[1], q[0], q[1]
            x3, y3, x4, y4 = a[0], a[1], b[0], b[1]
            den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            if abs(den) < 1e-15:
                return q
            t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
            return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))
        for j in range(len(inp)):
            p, q = inp[j - 1], inp[j]
            if inside(q):
                if not inside(p):
                    out.append(inter(p, q))
                out.append(q)
            elif inside(p):
                out.append(inter(p, q))
    return out


def iou(A, B):
    ia = area(clip(A, B))
    u = area(A) + area(B) - ia
    return ia / u if u > 1e-12 else 0.0


def iou_nms_keep(p, box, yaw, t):
    """p [N]; box [N, >=4] = x, y, l, w; yaw [N]; t = IoU threshold."""
    p = np.asarray(p, np.float64)
    hi = p >= P_FLOOR
    keep = ~hi
    cand = np.nonzero(hi)[0]
    order = cand[np.argsort(-p[cand], kind="mergesort")]
    polys, diag, kept = {}, {}, []
    for i in order:
        x, y, l, w = (float(v) for v in box[i][:4])
        l, w = max(l, 0.4), max(w, 0.4)
        polys[i], diag[i] = rect(x, y, l, w, float(yaw[i])), math.hypot(l, w)
        ok = True
        for j in kept:
            if math.hypot(x - float(box[j][0]), y - float(box[j][1])) > 0.5 * (diag[i] + diag[j]):
                continue
            if iou(polys[i], polys[j]) >= t:
                ok = False
                break
        if ok:
            kept.append(int(i))
    keep[kept] = True
    return keep


if __name__ == "__main__":       # self-checks: identical boxes IoU 1, disjoint 0, half-shifted 1/3, rotated square 45 deg known value
    A = rect(0, 0, 4, 2, 0)
    assert abs(iou(A, A) - 1) < 1e-12
    assert iou(A, rect(10, 0, 4, 2, 0)) == 0.0
    assert abs(iou(A, rect(2, 0, 4, 2, 0)) - 1 / 3) < 1e-12
    S = rect(0, 0, 2, 2, 0)
    R45 = rect(0, 0, 2, 2, math.pi / 4)
    want = (8 * (math.sqrt(2) - 1)) / (8 - 8 * (math.sqrt(2) - 1))   # octagon area 8(sqrt2-1) over union 4+4-oct
    assert abs(iou(S, R45) - want) < 1e-9, (iou(S, R45), want)
    print("nms_iou self-checks OK")
