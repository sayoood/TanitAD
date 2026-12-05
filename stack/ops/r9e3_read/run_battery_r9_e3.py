"""run_battery_r9_e3.py -- the E2 staged battery roll (``r9e2_read/run_battery_r9_e2.py``) with the DEV filter replaced by an ALL-WINDOWS check.  NEW file (E3-READ, 2026-11-29).

The E3 final read scores the four families, W1, W2, W4 and W5 on ALL of eval139 (REFCV9_DESIGN 5.1), so the roll must keep every window; the E2 driver keeps DEV only and
refuses the rest.  Nothing else changes: the same pins, the same staging child (``roll_seed_r9_e2.py``), the same Thor GPU gate.  The only edit is the function the parent installs
on ``r7_roll.s2_window_list``: here it REFUSES unless the kept set is exactly DEV + HOLD of DEV_HOLD_SPLIT.json (139 clips, per-clip window counts, 2397 + 2357 = 4754 windows).
The E2 driver is imported, never edited.  Output census: ``<out-root>/<tag>/r9e3_all_windows.json`` (the E2 file ``r9e2_dev_filter.json`` is also written, by the E2 main; its
``filter`` block is the E2 census and stays empty here -- read the E3 file).

    python run_battery_r9_e3.py --ckpt <run>/model_ema.pt --config <run>/config.json --no-g0 --no-baselines --tag E3_R9_pf --infer-seeds 0,1 --lock-held --out-root <dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "r9e2_read"))
import run_battery_r9_e2 as R9  # noqa: E402

CENSUS: dict = {}


def make_all_window_filter(orig, dev, hold, split=None, census=None):
    """Drop-in for ``R9.make_dev_window_filter``: keeps EVERY window, REFUSES when the roll's window set is not the split's own DEV + HOLD."""
    census = CENSUS if census is None else census

    def s2_window_list(baseline_dump, kit_clip_ids):
        full = orig(baseline_dump, kit_clip_ids)
        keys = {R9.sha12(c) for c in full}
        if keys != (dev | hold):
            raise SystemExit(f"[r9e3] the roll's clips ({len(keys)}) are not exactly the split's DEV + HOLD ({len(dev | hold)}): "
                             f"{len(keys - (dev | hold))} unknown, {len((dev | hold) - keys)} missing -- refusing")
        nw = sum(len(v) for v in full.values())
        if split is not None:
            want = int(split["DEV"]["n_windows_s2"]) + int(split["HOLD"]["n_windows_s2"])
            wpe = {**split["DEV"]["windows_per_episode"], **split["HOLD"]["windows_per_episode"]}
            bad = [R9.sha12(c) for c, w in full.items() if int(wpe[R9.sha12(c)][0]) != len(w)]
            if bad or nw != want:
                raise SystemExit(f"[r9e3] the windows differ from DEV_HOLD_SPLIT.json: {nw} windows (split {want}), per-clip mismatches {bad[:5]}")
        census.update(mode="ALL-WINDOWS (E3 final read; DEV + HOLD of DEV_HOLD_SPLIT.json)", n_clips=len(full), n_windows=nw, n_clips_dev=len(dev), n_clips_hold=len(hold))
        if census is not CENSUS:
            CENSUS.update(census)
        return full
    return s2_window_list


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    R9.make_dev_window_filter = make_all_window_filter          # R9.main looks it up at call time
    rc = R9.main(argv)
    out_root, tag = R9._val("--out-root", argv), R9._val("--tag", argv)
    if out_root and tag and (Path(out_root) / tag).is_dir():
        (Path(out_root) / tag / "r9e3_all_windows.json").write_text(json.dumps({"filter": CENSUS, "child": str(R9.CHILD), "wrapper": Path(__file__).name}, indent=1), encoding="utf-8")
    return rc


if __name__ == "__main__":
    sys.exit(main())
