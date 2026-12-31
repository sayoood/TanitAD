B = "E:/Projects/TanitAD-artifacts/vdactrk/build/b1/refe/"
p = B + "vdt_train.py"
s = open(p, encoding="utf-8", newline="").read()
a = '''    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):'''
b = '''    if cfg.aux_tap != "visual" or cfg.aux_feed != "off":
        raise SystemExit("REFUSED: this trainer feeds the head visual_ctx and no scorer: --aux-tap scene / --aux-feed on are not built here (card section 3: tap visual, feed off)")
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):'''
assert a in s
open(p, "w", encoding="utf-8", newline="").write(s.replace(a, b, 1))
print("ok")
