# E3 video v3 (per-frame inference + banded map) -- STATUS: code done, dump + render NOT RUN (memory gate), see HANDOFF.md
Tier of everything shown: T0/open loop on logged eval139 frames, never driving performance. Evidence class in brackets.

## What changed vs v2 (all in v3/code, copies of v2/code)
* `dump_heads_r9.py`: `--all-rows` (every raw row from the first to the last banked window, 10 Hz) and `--ws-range lo:hi` (chunks: bounded memory, resumable). Control vs the banked Thor dump and feed parity run on the banked stride-5 subset; the off-stride rows get the independent v9 lookup only (`r8v_feed.check_v9_only`, new) and a per-row `feed_ref` (2 = pf battery sidecar + v9, 1 = v9 only). Rows with no v9 args are printed as "args UNKNOWN row" / "NO v9 args on this row". No feed value is invented.
* `r9v_data.R9Bank.local_episode`: GT future, pose, labels, fed nav and v0 of EVERY row come from the v3 dump's own roll (the Thor bank only has stride 5); equality with Thor on the shared rows is recorded in the controls.
* `banded_draw.py` (new): draws E3's banded head at native cells with `planes_from_banded`'s decision rule. `test_banded_draw.py`: pixel-sampled class vs `planes_from_banded(...).code` at the same 10 cm cell: [MEASURED, synthetic random logits, 200k points] exact 0.958 (near 10 m layout) / 0.972 (near 20 m layout), within 1 fine cell 1.000, unobserved-mask exact 0.982 / 0.988. The 3-4 % non-exact are band cells whose edge falls inside a 10 cm cell (the 0.25 m / 0.5 m bands are not whole multiples of 10 cm). Real-logit run: pending the dump.
* `render_r9_video.py` (v3 copy): BEV draws the banded map (class colours as the GT panel; unobserved darkened) with the band seams (20 m, 40 m) labelled "mid band, 0.25 m cells" etc. and the empty area behind the ego labelled "not predicted (x < 0)". Row 2: PRED and GT maps side by side at the SAME scale and crop (x 0-44 m, y +-15 m, 10 px/m: a 0.1 m cell is 1 px), seams labelled; the GT file is 0.5 m cells (the only per-frame GT). The 1 m `map_chan_1m` panel is dropped for space (it stays the fallback when a heads file has no banded logits). Age 0 rows are not warped. For held rows (stride-5 dumps, last 4 rows) the held snapshot's 100 x 60 m footprint is outlined in red and labelled "edge of the held prediction (rotated by the turn since the snapshot)". Tactical panel gained a "nav row provenance" line. ADE-strip bar width follows the window spacing.
* `render_all_v3.py`: per-episode MP4, stills at ep60 raw 103 and ep103 raw 140 (standstill), ffprobe frame-count check; an existing MP4 is kept only if its decoded frame count equals the episode's, else deleted BY COUNT and re-rendered. `make_reel_v3.py`, `analysis/finish_v3.sh`.
* `analysis/memwatch.py`, `gate.py`, `pipeline_dump.sh`, `merge_chunks.py`: gated, chunked, resumable dump; kill floor 0.8 GB commit headroom (0.6 for chunks).

## Tested [MEASURED]
* Renderer on SYNTHETIC banded logits attached to the v2 ep60 heads (`work/synth/`): still at raw 103 renders (`work/synth/still_ep60_103.png`; synthetic map, so it shows layout only, not model output); 20 frames in 23 s wall including episode load.
* Not tested on real banded logits, not tested on per-frame heads. No frame counts, no smoke peak, no reel: none exist yet.

## Commands
See HANDOFF.md.
