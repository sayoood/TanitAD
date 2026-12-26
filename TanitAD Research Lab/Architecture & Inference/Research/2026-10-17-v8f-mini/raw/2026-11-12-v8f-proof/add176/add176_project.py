#!/usr/bin/env python3
"""add176_project.py -- card ADD176 section 8: the smoke's MEASURED rates -> the full GPU stage's cost (what goes to the PI).
  python add176_project.py SMOKE_RESULT.json [--clips 14512] [--md] [--train-s-per-step X]
Every output line carries its evidence class: MEASURED (smoke file) or ESTIMATED (arithmetic on those rates, linear in clips; the shared GPU's waiting time is NOT included)."""
import argparse, json, sys

N_CLIPS, FRAMES = 14512, 101
INT_CACHE_MB_PER_CLIP = 4.356585


def project(sm, n=N_CLIPS, train_s_per_step=None, build_workers=2, block=300):
    st, bd = sm["stage"], sm["build"]
    e1 = sm["encode_E1_s0"]
    dl_gb = n * (st["bytes"] / 1e9 / max(sm["clips"]["corpus"] + sm["clips"]["10k"], 1))
    dl_h = dl_gb * 1e3 / max(st["MB_per_s"], 1e-9) / 3600
    build_h = n / max(bd["clips_per_h"], 1e-9)
    gpu_enc_h = n * FRAMES / max(e1["fps"], 1e-9) / 3600
    # the GPU is also held while it loads weights: the smoke's held seconds minus encode seconds, per block
    overhead_s = max(e1["gpu_held_s"] - e1["encode_s"], 0.0)
    n_blocks = -(-n // block)
    gpu_total_h = gpu_enc_h + n_blocks * overhead_s / 3600
    steps_s = 3000 * (train_s_per_step if train_s_per_step else 1020 / 3000)
    train_h = 2 * steps_s / 3600
    seq_wall_h = dl_h + build_h + gpu_total_h
    per_clip_disk_mb = st["mp4_MB_mean"] + bd["v2ep_MB_mean"]
    out = {
        "clips": n, "blocks": n_blocks,
        "download_GB": round(dl_gb, 1), "download_h": round(dl_h, 2),
        "build_wall_h_at_workers": round(build_h, 2), "build_cpu_process_h": round(build_h * build_workers, 2),
        "encode_gpu_h_E1_s0": round(gpu_enc_h, 2), "gpu_h_incl_per_block_load_overhead": round(gpu_total_h, 2),
        "int_training_gpu_h_two_runs": round(train_h, 2), "gpu_h_total_stage": round(gpu_total_h + train_h, 2),
        "wall_h_sequential_stage_build_encode": round(seq_wall_h, 2),
        "wall_h_if_download_and_build_overlap_encode": round(max(dl_h + build_h, gpu_total_h), 2),
        "disk_GB_block_peak": round(block * per_clip_disk_mb / 1e3, 1), "disk_GB_int_cache": round(n * INT_CACHE_MB_PER_CLIP / 1e3, 1),
        "stop_gpu_h": round(min(40.0, 1.3 * (gpu_total_h + train_h)), 1),
        "evidence": {"rates": "MEASURED in the smoke (" + str(sm.get("clips")) + " clips, one block, one run; the first block's weight load is included in gpu_held_s)",
                     "projection": "ESTIMATED: linear in clips, same rates; excludes time waiting for the shared GPU and any slowdown from the Ruled and NAVSIM jobs sharing the CPU"},
        "stop_rule_card": "STOP if realised + projected GPU time exceeds 1.3 x this projection, or 40 pod GPU-h",
        "inputs": {"stage_MB_per_s": st["MB_per_s"], "mp4_MB_mean": st["mp4_MB_mean"], "build_clips_per_h": bd["clips_per_h"], "v2ep_MB_mean": bd["v2ep_MB_mean"], "encode_fps_E1_s0": e1["fps"],
                   "encode_fps_E0": sm["encode_E0"]["fps"], "per_block_load_overhead_s": round(overhead_s, 1)},
    }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("smoke"); ap.add_argument("--clips", type=int, default=N_CLIPS); ap.add_argument("--train-s-per-step", type=float, default=None); ap.add_argument("--md", action="store_true")
    a = ap.parse_args()
    p = project(json.load(open(a.smoke)), a.clips, a.train_s_per_step)
    if a.md:
        for k, v in p.items():
            if k not in ("evidence", "inputs"):
                print(f"| {k} | {v} |")
        print(f"\nEvidence: {p['evidence']['rates']}. {p['evidence']['projection']}.")
    else:
        print(json.dumps(p, indent=1))
