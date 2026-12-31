# trk_verify (G0-TRK instrument; no selection, no PDMS)
verdict: **PASS [PARTIAL/SMOKE MODE: not the real gate]**
- table/proposal sha256 {'proposals_sha256': 'b258e50a722101c090861c6f1f0c26d05b38de966fffeb84f0ea17c3dce95007', 'full_C1_s0of2.jsonl': '9d1239a250c021b89480b0079f2d66ac7b319a3eaee73c80a3deac208b89b42e', 'full_C1_s1of2.jsonl': '77588849ce5a3080e5ec941f71ba1b52f380fdc04d406849416e8c73c99a99d0'}; tokens 20/12146; parts 1
- **G0-TRK** d0 == table DAC: 1280/1280 (expected 777344), mismatches 0, pass=True
- corner rebuild vs NAVSIM stored corners: 20 tokens, max abs diff 0.0 m, pass=True
- **G0-TRK-DET** first 100 sorted tokens, compared 20/20: states bit-identical=True, d0=True, corner sha equal=True, pass=True
- **C-TRK-LIVE** share of proposals with max point displacement tracked vs raw > 0.01 m: 1.0000 (1280/1280); max 1.884 m; share d0 != d1: 0.0547 (70); pass=True
- trk20 check (0.2 s subsample vs banked trk_c1.npz): {'skipped': False, 'n_tokens': 20, 'max_abs_diff_xy_m': 2.4210312332684225e-06, 'share_xy_diff_gt_1e-4': 0.0, 'max_abs_diff_heading_rad_mod_2pi': 6.715801559309398e-08, 'note': 'trk20 is float32 (rel. eps ~6e-8 * |x|<=~100 m => ~1e-5 m); heading compared modulo 2pi'}
- tracked-corner array sha256 (float64 [20,64,41,4,2], ego frame, table order): `c282cf7fb298c31bb13cfa8502fcf595a67a48c85790fb1cf2c201e6e0e414d6`
- tracked xyh array sha256: `bd46d6f796a9f3654f38460d7faa9c249caccdbaece7422e8981245079784f7f`
