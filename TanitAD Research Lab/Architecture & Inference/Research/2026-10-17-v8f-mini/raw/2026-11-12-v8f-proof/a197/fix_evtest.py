import io, sys
p = sys.argv[1]
s = io.open(p, encoding="utf-8", newline="").read()
old = s[s.index('    heads = {}\n    for tag, X in (("free", None), ("bnd", 2.0)):'):s.index('    assert not np.array_equal(cl["free"], cl["bnd"]), "the bound changes the closed-loop plans"\n')]
new = '''    heads, out = {}, tmp_path / "out"

    def ev(tag, X):
        cfg = M.V8FMiniConfig(**TINY, kin_mode="yaw", o_speed_feat_clamp=X)
        mu, sd = M.cons_stats(J)
        torch.manual_seed(0)
        model = Orig(cfg, prior, mu, sd)
        with torch.no_grad():
            torch.nn.init.normal_(model.head_o[2].weight, std=0.02, generator=torch.Generator().manual_seed(1))
        torch.save({"cfg": M.ckpt_cfg(cfg), "model": model.state_dict(), "grid": "pool4x10"}, tmp_path / f"{tag}.pt")
        rc = T1.main(["run", "--ckpt", str(tmp_path / f"{tag}.pt"), "--tag", tag, "--tracks", str(root / "native_tracks.pt"),
                      "--eval-cache", str(root), "--eval-grid", str(root / "eval_grid_windows.json"), "--eval-join", str(root / "join_eval.npz"),
                      "--out-dir", str(out), "--replan-steps", "5", "--batch", "6", "--max-windows", "12", "--n-boot", "20"])
        assert rc == 0
        heads[tag] = json.load(open(out / f"t1v8f_{tag}.json", encoding="utf-8"))

    def arr(tag, key):
        return np.concatenate([np.load(out / f"dump_{tag}" / e)[key] for e in sorted(p.name for p in (out / f"dump_{tag}").glob("ep*.npz"))])

    ev("free", None)
    v0 = arr("free", "v0")                                    # the logged ego speed at t0 of each window (the evaluator's own column)
    X = float(np.median(v0))                                  # a bound the eval windows straddle
    ev("bnd", X)
    assert [c.o_speed_feat_clamp for c in built_cfgs] == [None, X], "the evaluator built exactly the checkpoint's bound"
    assert "o_speed_feat_clamp" not in heads["free"]["t1v8f"] and heads["bnd"]["t1v8f"]["o_speed_feat_clamp"] == X
    assert 0 < int((v0 > X).sum()) < len(v0), "the eval windows straddle the bound"
    moved = np.abs(arr("bnd", "ol") - arr("free", "ol")).reshape(len(v0), -1).max(1) > 0
    assert np.array_equal(moved, v0 > X), f"open-loop tick-0 plans: exactly the windows above the bound moved ({moved.tolist()} vs {(v0 > X).tolist()})"
    cl = {t: arr(t, "cl") for t in ("free", "bnd")}
'''
s = s.replace(old, new)
io.open(p, "w", encoding="utf-8", newline="").write(s)
print("ok")
