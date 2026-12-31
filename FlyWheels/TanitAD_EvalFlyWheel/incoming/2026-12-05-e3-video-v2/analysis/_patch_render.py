p="C:/Users/Admin/e3video_work/v2/code/render_r9_video.py"
s=open(p,encoding="utf-8").read()
def rep(a,b,cnt=1):
    global s
    assert s.count(a)>=1,("missing",a[:70]); s=s.replace(a,b,cnt)
# --- boxes(): shipped NMS + per-head gate + class names (remark 5)
rep("""        p = 1.0 / (1.0 + np.exp(-Hh["perc_box_slots_presence_logit"][j].astype(np.float64)))
        sel = np.where(p >= self.box_thr)[0]
        if not len(sel):
            return []
        b = Hh["perc_box_slots_box3d"][j][sel].astype(np.float64)""","""        p = 1.0 / (1.0 + np.exp(-Hh["perc_box_slots_presence_logit"][j].astype(np.float64)))
        # v2 (PI remark 5): the SHIPPED post-hoc NMS (box3d: centre radius 2.5 m, p_floor 0.05, all classes together) THEN the post-NMS gate 0.2165 (refcv8_det_nms_train.json); class = argmax of the 10-way head
        from tanitad.eval.detection_nms import centre_nms_keep
        from tanitad.models.agent_slots import AGENT_CLASSES
        keep = centre_nms_keep(p, Hh["perc_box_slots_box3d"][j][:, :2].astype(np.float64), 2.5, 0.05)
        sel = np.where(keep & (p >= 0.21648472547531128))[0]
        if not len(sel):
            return []
        cn = [AGENT_CLASSES[int(k)] for k in np.argmax(Hh["perc_box_slots_cls_logits"][j][sel], axis=1)]
        b = Hh["perc_box_slots_box3d"][j][sel].astype(np.float64)""")
rep("""        for (cx, cy), yw, l, w, pp in zip(c, yaw, b[:, 3], b[:, 4], p[sel]):""","""        for (cx, cy), yw, l, w, pp, nm_ in zip(c, yaw, b[:, 3], b[:, 4], p[sel], cn):""")
rep("""            out.append((np.stack([cx + cs * co[:, 0] - sn * co[:, 1], cy + sn * co[:, 0] + cs * co[:, 1]], 1), float(pp)))
        return out""","""            out.append((np.stack([cx + cs * co[:, 0] - sn * co[:, 1], cy + sn * co[:, 0] + cs * co[:, 1]], 1), float(pp), nm_))
        return out""")
# camera boxes with class label
rep("""            for corners, pp in self.boxes(j, raw):
                if not (3.0 < corners[:, 0].mean() < 80.0):
                    continue
                for poly in self.cam_polys(corners):
                    d.line(sc(poly), fill=PRED + (int(120 + 135 * min(pp * 2, 1.0)),), width=3)""","""            for corners, pp, nm_ in self.boxes(j, raw):
                if not (3.0 < corners[:, 0].mean() < 80.0):
                    continue
                for pi_, poly in enumerate(self.cam_polys(corners)):
                    d.line(sc(poly), fill=PRED + (int(120 + 135 * min(pp * 2, 1.0)),), width=3)
                    if pi_ == 0 and len(poly):
                        d.text(sc([tuple(poly[0])])[0], "%s %.2f" % (nm_, pp), fill=PRED + (255,))""")
rep("""            for corners, pp in self.boxes(j, raw):
                dd.line(P(corners), fill=PRED + (int(140 + 115 * min(pp * 2, 1.0)),), width=3)""","""            for corners, pp, nm_ in self.boxes(j, raw):
                dd.line(P(corners), fill=PRED + (int(140 + 115 * min(pp * 2, 1.0)),), width=3)
                txt(dd, tuple(P(corners)[0]), "%s %.2f" % (nm_, pp), F_XS, PRED)""")
# --- camera: top-5 candidates only (remark 3)
rep("""            fan = self.fan_cur(j, raw)
            col = score_colors(self.H["out_sel_score"][j].astype(np.float64))
            order = np.argsort(self.H["out_sel_score"][j])             # best drawn last
            for k in order:
                for poly in self.cam_polys(fan[k]):
                    d.line(sc(poly), fill=tuple(int(x) for x in col[k]) + (150,), width=2)""","""            fan = self.fan_cur(j, raw)
            col = score_colors(self.H["out_sel_score"][j].astype(np.float64))
            order = np.argsort(self.H["out_sel_score"][j])[-5:]        # v2 (PI remark 3): the TOP-5 candidates by out_sel_score only (best drawn last); the full fan stays in the BEV
            for k in order:
                for poly in self.cam_polys(fan[k]):
                    d.line(sc(poly), fill=tuple(int(x) for x in col[k]) + (200,), width=3)""")
rep("LEGEND: fan (149 cand., colour = selection score low>high)  SELECTED (orange)  GT future (green dashed)  GT agents (blue)  pred. boxes (amber, p>=0.266 gate)","LEGEND: top-5 of 149 candidates by selection score  SELECTED (orange)  GT future (green dashed)  GT agents (blue)  pred. boxes (amber, NMS 2.5 m + gate 0.2165)")
# --- bilinear map sampling (remark 2)
rep("""        row, col = np.floor(ps[:, 0]).astype(int), np.floor(ps[:, 1] + 30.0).astype(int)
        ok = (row >= 0) & (row < 100) & (col >= 0) & (col < 60)
        rr, cc = np.clip(row, 0, 99), np.clip(col, 0, 59)
        val = ch[:, rr, cc] * ok[None]                                    # [5, N]""","""        # v2: BILINEAR sampling at cell centres (the 1 m grid was sampled nearest-neighbour: 1 m stair-steps = 5 px, a visible judder as the held map scrolls)
        fx, fy = ps[:, 0] - 0.5, ps[:, 1] + 30.0 - 0.5
        ok = (fx >= -0.5) & (fx <= 99.5) & (fy >= -0.5) & (fy <= 59.5)
        x0_, y0_ = np.floor(fx).astype(int), np.floor(fy).astype(int)
        ax, ay = (fx - x0_)[None], (fy - y0_)[None]
        def _g(xi, yi):
            return ch[:, np.clip(xi, 0, 99), np.clip(yi, 0, 59)]
        val = (_g(x0_, y0_) * (1 - ax) * (1 - ay) + _g(x0_ + 1, y0_) * ax * (1 - ay) + _g(x0_, y0_ + 1) * (1 - ax) * ay + _g(x0_ + 1, y0_ + 1) * ax * ay) * ok[None]""")
# --- label the panel honestly (remark 4)
rep('"PRED MAP (map_chan_1m, held)"','"PRED MAP: 1 m channels (map_chan_1m), held; NOT the 10 cm head"')
rep('"BEV (current ego frame): predicted map  blue=drivable white=lane green=sidewalk"','"BEV (current ego frame): predicted map = 1 m channels; blue=drivable white=lane green=sidewalk; FULL candidate fan"')
open(p,"w",encoding="utf-8").write(s)
print("ok")
