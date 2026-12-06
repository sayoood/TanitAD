p="C:/Users/Admin/e3video_work/v3/code/render_r9_video.py"
s=open(p,encoding="utf-8").read()
def rep(a,b,cnt=1):
    global s
    assert s.count(a)==cnt,(s.count(a),a[:80]); s=s.replace(a,b)
rep("import r9v_data as D9  # noqa: E402\n","import r9v_data as D9  # noqa: E402\nimport banded_draw as BD  # noqa: E402\n")
rep('def __init__(self, bank: D9.R9Bank, ci: int, heads_dir: str, box_thr=0.266, tag=""):','def __init__(self, bank: D9.R9Bank, ci: int, heads_dir: str, box_thr=0.266, tag="", roll_dir=None):')
rep("self.T = bank.thor_episode(ci)\n","self.T = bank.local_episode(ci, roll_dir) if roll_dir else bank.thor_episode(ci)      # v3: per-frame dumps carry their OWN roll (GT, labels, fed nav on every row); Thor = control\n        self._bm_cache = {}\n")
rep("        self.ws = self.H[\"ws\"].astype(int)\n        self.n = len(self.ws)\n","        self.ws = self.H[\"ws\"].astype(int)\n        self.n = len(self.ws)\n        self.has_banded = \"mapbanded_logits_0\" in self.H\n        self.win_dt = float(np.median(np.diff(self.ws))) * D.DT if self.n > 1 else 0.5\n")
rep('''"n_fed_token_differs_from_clip": int((T["nav_fed"][self.ti] != T["nav_clip"][self.ti]).sum())}''','''"n_fed_token_differs_from_clip": int((T["nav_fed"][self.ti] != T["nav_clip"][self.ti]).sum())}
        if "ctl_local_vs_thor" in T:
            self.ctl["local_vs_thor"] = T["ctl_local_vs_thor"]
        if "feed_ref" in Hh:
            self.ctl["feed_ref_counts"] = {"2_pf_battery_and_v9": int((Hh["feed_ref"] == 2).sum()), "1_v9_only": int((Hh["feed_ref"] == 1).sum())}
        self.ctl["n_rows_nav_args_unknown"] = int((~Hh["r8_nav_known"].astype(bool)).sum())''')
# precompute controls with masks
rep('''        self.ctl["selected_plan_vs_thor_banked_m"] = float(np.linalg.norm(self.plan8 - T["plan8_thor"][self.ti], axis=-1).mean())
        self.ctl["sel_idx_equal_thor_frac"] = float((Hh["out_sel_idx"].astype(int) == T["sel_idx_thor"][self.ti]).mean())
        self.ctl["tactical_argmax_equal_thor_frac"] = float(np.mean([(Hh["out_tacv6_lat_logits"][j].argmax() == T["lat_logits_thor"][self.ti[j]].argmax()) and
                                                                      (Hh["out_tacv6_lon_logits"][j].argmax() == T["lon_logits_thor"][self.ti[j]].argmax()) for j in range(n)]))''','''        cm = np.asarray(T["thor_common"])[self.ti] if "thor_common" in T else np.ones(n, bool)      # windows that also exist in the Thor bank (v3: off-stride rows have no Thor counterpart)
        self.ctl["n_windows_with_thor_control"] = int(cm.sum())
        if cm.any():
            self.ctl["selected_plan_vs_thor_banked_m"] = float(np.linalg.norm(self.plan8[cm] - T["plan8_thor"][self.ti][cm], axis=-1).mean())
            self.ctl["sel_idx_equal_thor_frac"] = float((Hh["out_sel_idx"].astype(int)[cm] == T["sel_idx_thor"][self.ti][cm]).mean())
            self.ctl["tactical_argmax_equal_thor_frac"] = float(np.mean([(Hh["out_tacv6_lat_logits"][j].argmax() == T["lat_logits_thor"][self.ti[j]].argmax()) and
                                                                          (Hh["out_tacv6_lon_logits"][j].argmax() == T["lon_logits_thor"][self.ti[j]].argmax()) for j in np.where(cm)[0]]))''')
# camera line 2
rep('''("plan snapshot: window ws {} (held {:.1f} s ago)".format(int(self.ws[j]), age * D.DT) if j is not None''','''("plan snapshot: window ws {} ({})".format(int(self.ws[j]), "fresh, age 0 s: no warp" if age == 0 else "held {:.1f} s ago, warped".format(age * D.DT)) if j is not None''')
# new helpers before _chan_rgb
rep("    def _chan_rgb(self, j, raw, px, w, h, cx0, cy0, bg=PANEL):",'''    def bm(self, j):
        """the banded map of window j (cached: consecutive frames reuse it)."""
        if j not in self._bm_cache:
            self._bm_cache = {j: BD.BandedMap([self.H[f"mapbanded_logits_{b}"][j] for b in range(3)], [self.H[f"mapbanded_unobs_{b}"][j] for b in range(3)])}
        return self._bm_cache[j]

    def _grid(self, px, w, h, cx0, cy0):
        u, v = np.meshgrid(np.arange(w, dtype=np.float64) + 0.5, np.arange(h, dtype=np.float64) + 0.5)
        return np.stack([((cy0 - v) / px).ravel(), ((cx0 - u) / px).ravel()], 1)      # current-ego metres of each pixel centre (x fwd up, y left)

    def _band_img(self, j, raw, px, w, h, cx0, cy0, age):
        """v3: the banded head drawn at its NATIVE cells (nearest cell per pixel, no smoothing).  age 0: no warp (pixel -> ego metres -> cell); age > 0: the held snapshot is inverse-warped with the logged poses."""
        pts = self._grid(px, w, h, cx0, cy0)
        ps = pts if age == 0 else D.reframe(pts, self.raw_poses[raw], self.pose_of_window(j))
        bm = self.bm(j)
        rgb, valid, band = bm.rgb(ps, R8.MAP_COL, PANEL)
        return Image.fromarray(np.clip(rgb, 0, 255).reshape(h, w, 3).astype(np.uint8)), valid.reshape(h, w), bm

    def _gt_img(self, raw, px, w, h, cx0, cy0):
        """the GT map (0.5 m cells, [9, 200, 120] class fractions) sampled nearest-cell on the same pixel grid / scale as the pred panel."""
        pts = self._grid(px, w, h, cx0, cy0)
        r, c = np.floor(pts[:, 0] / 0.5).astype(int), np.floor((pts[:, 1] + 30.0) / 0.5).astype(int)
        ok = (r >= 0) & (r < 200) & (c >= 0) & (c < 120)
        fr = self.map_frac[raw].astype(np.float32) / 255.0
        val = fr[:, np.clip(r, 0, 199), np.clip(c, 0, 119)]
        rgb = np.einsum("cn,ck->nk", val, R8.MAP_COL.astype(np.float32))
        rgb[~ok] = np.asarray(PANEL, np.float32)
        return Image.fromarray(np.clip(rgb, 0, 255).reshape(h, w, 3).astype(np.uint8))

    def _chan_rgb(self, j, raw, px, w, h, cx0, cy0, bg=PANEL):''')
# BEV
rep('''        if j is not None:
            canvas, _ = self._chan_rgb(j, raw, px, w, h, cx0, cy0)
        dd = ImageDraw.Draw(canvas, "RGBA")
        dd.rectangle([0, 0, w - 1, h - 1], outline=EDGE)
''','''        bm_ = None
        if j is not None:
            if self.has_banded:
                canvas, _, bm_ = self._band_img(j, raw, px, w, h, cx0, cy0, age)
            else:
                canvas, _ = self._chan_rgb(j, raw, px, w, h, cx0, cy0)
        dd = ImageDraw.Draw(canvas, "RGBA")
        dd.rectangle([0, 0, w - 1, h - 1], outline=EDGE)
''')
rep('''        gb = self.gt_boxes(raw)
        for corners, occ in (gb or []):
            if -5 < corners[:, 0].mean() < 100:''','''        if bm_ is not None:                                            # v3: the band seams (near | mid | far), labelled
            for x0_, cell_, nm_ in bm_.seams()[1:]:
                yy_ = cy0 - x0_ * px
                dashed(dd, [(0, yy_), (w, yy_)], (255, 255, 0, 190), 1, dash=6, gap=5)
                dd.rectangle([w - 176, yy_ - 14, w - 2, yy_ - 1], fill=(0, 0, 0, 150))
                txt(dd, (w - 172, yy_ - 13), f"{x0_:.0f} m: {nm_} band, {cell_:g} m cells", F_XS, (255, 255, 120))
            dd.rectangle([w - 176, cy0 - 14, w - 2, cy0 - 1], fill=(0, 0, 0, 150))
            txt(dd, (w - 172, cy0 - 13), f"0 m: near band, {bm_.geom[0].cell:g} m cells", F_XS, (255, 255, 120))
            if age > 0:                                                # the held snapshot's finite footprint, rotated by the turn since the snapshot
                fp = self.reframe_to(np.array([[0, -30], [100, -30], [100, 30], [0, 30], [0, -30]], np.float64), j, raw)
                dd.line(P(fp), fill=(255, 90, 90, 255), width=2)
                a_ = P(fp)[2]
                dd.rectangle([a_[0] - 300, a_[1] + 2, a_[0] + 4, a_[1] + 15], fill=(0, 0, 0, 170))
                txt(dd, (a_[0] - 296, a_[1] + 3), "edge of the held prediction (rotated by the turn since the snapshot)", F_XS, (255, 130, 130))
        if j is not None:
            txt(dd, (cx0, cy0 + 30), "not predicted (x < 0)", F_XS, (170, 170, 170), "mm")
        gb = self.gt_boxes(raw)
        for corners, occ in (gb or []):
            if -5 < corners[:, 0].mean() < 100:''')
rep('''"BEV (current ego frame): predicted map = 1 m channels; blue=drivable white=lane green=sidewalk; FULL candidate fan"''','''("BEV: BANDED map head, native cells; GT class colours (dark = unobserved); FULL fan" if self.has_banded else "BEV (current ego frame): predicted map = 1 m channels; blue=drivable white=lane green=sidewalk; FULL candidate fan")''')
# maps
rep("    def draw_maps(self, img, raw, j):\n","    def draw_maps(self, img, raw, j, age=0):\n        if self.has_banded:\n            return self.draw_maps_banded(img, raw, j, age)\n        return self.draw_maps_v2(img, raw, j)\n\n    def draw_maps_v2(self, img, raw, j):\n")
rep("    # ------------------------------------------------------------------ tactical\n",'''    def draw_maps_banded(self, img, raw, j, age):
        """v3 (PI remark 3): pred (banded head, native cells) and GT side by side at the SAME scale: crop x 0-44 m, y +-15 m, 10 px/m (a 0.1 m cell is 1 px); the band seams are drawn and labelled."""
        px = 10.0
        bm_ = self.bm(j) if j is not None else None
        seams = [(g.x0, g.cell, g.name) for g in bm_.geom] if bm_ is not None else [(0.0, 0.1, "near"), (20.0, 0.25, "mid"), (40.0, 0.5, "far")]
        for rect, kind in ((PMAP_RECT, "pred"), (GMAP_RECT, "gt")):
            xg, yg, w, h = rect
            cx0, cy0 = w / 2.0, h - 22.0
            canvas = Image.new("RGB", (w, h), PANEL)
            if kind == "pred" and j is not None:
                canvas, _, _ = self._band_img(j, raw, px, w, h, cx0, cy0, age)
            elif kind == "gt" and self.map_frac is not None:
                canvas = self._gt_img(raw, px, w, h, cx0, cy0)
            dd = ImageDraw.Draw(canvas, "RGBA")
            for x0_, cell_, nm_ in seams:
                yy_ = cy0 - x0_ * px
                if x0_ > 0:
                    dashed(dd, [(0, yy_), (w, yy_)], (255, 255, 0, 200), 1, dash=6, gap=5)
                dd.rectangle([w - 132, yy_ - 14, w - 2, yy_ - 1], fill=(0, 0, 0, 150))
                txt(dd, (w - 128, yy_ - 13), f"{x0_:.0f} m: {nm_} {cell_:g} m", F_XS, (255, 255, 120))
            dd.rectangle([0, cy0, w, h], fill=(16, 16, 20, 235))
            txt(dd, (w / 2, cy0 + 11), "not predicted (x < 0)" if kind == "pred" else "no GT (x < 0)", F_XS, (170, 170, 170), "mm")
            if kind == "pred" and j is None:
                txt(dd, (w / 2, h / 2), "no plan window", F_N, DIM, "mm")
            if kind == "gt" and self.map_frac is None:
                txt(dd, (w / 2, h / 2), "no GT map for this clip", F_N, DIM, "mm")
            dd.rectangle([0, 0, w - 1, h - 1], outline=EDGE)
            ego = [(cx0 - y_ * px, cy0 - x_ * px) for x_, y_ in ((2.3, .95), (2.3, -.95), (-2.3, -.95), (-2.3, .95))]
            dd.polygon(ego, outline=(255, 255, 255, 255))
            dd.rectangle([0, 0, w - 1, 33], fill=(0, 0, 0, 190))
            txt(dd, (5, 3), "PRED MAP: banded head, native cells" if kind == "pred" else "GT MAP (SAM3 v3 file, 0.5 m cells)", F_S, FG)
            txt(dd, (5, 19), "crop x 0-44 m, y +-15 m, 10 px/m; same scale as GT" if kind == "pred" else "only per-frame GT; same crop and scale as pred", F_XS, DIM)
            img.paste(canvas, (xg, yg))

    # ------------------------------------------------------------------ tactical
''')
rep('''                ("selected cand. / score",''','''                ("nav row provenance", self._feed_prov(j)),
                ("selected cand. / score",''')
rep("    def draw_tactical(self, img, raw, j, age):",'''    def _feed_prov(self, j):
        fr = int(self.H["feed_ref"][j]) if "feed_ref" in self.H else None
        known = bool(self.H["r8_nav_known"][j])
        base = {None: "pf battery sidecar (E3 read window)", 2: "pf battery sidecar + independent v9", 1: "independent v9 lookup only (not a battery window)"}[fr]
        return base + ("" if known else "  | NO v9 args on this row")

    def draw_tactical(self, img, raw, j, age):''')
rep("        self.draw_maps(img, raw, j)\n","        self.draw_maps(img, raw, j, age)\n")
rep("xx + pw * 0.5 / tmax, sy0 + sh]","xx + max(1.0, pw * self.win_dt / tmax), sy0 + sh]")
# render_episode / main
rep("def render_episode(bank, ci, out, heads_dir, role=\"\", box_thr=0.266, max_frames=None, still=None, png=None, crf=18, fps=10):","def render_episode(bank, ci, out, heads_dir, role=\"\", box_thr=0.266, max_frames=None, still=None, png=None, crf=18, fps=10, roll_dir=None):")
rep("    ep = Episode9(bank, ci, heads_dir, box_thr)\n","    ep = Episode9(bank, ci, heads_dir, box_thr, roll_dir=roll_dir)\n")
rep('    ap.add_argument("--crf", type=int, default=18)\n','    ap.add_argument("--crf", type=int, default=18)\n    ap.add_argument("--roll-dir", default=None, help="v3: <heads_v3>/ep<N>/roll (decisions.npz + extras.npz of the per-frame dump)")\n')
rep("a.max_frames, a.still, a.png, a.crf)","a.max_frames, a.still, a.png, a.crf, roll_dir=a.roll_dir)")
open(p,"w",encoding="utf-8",newline="\n").write(s)
