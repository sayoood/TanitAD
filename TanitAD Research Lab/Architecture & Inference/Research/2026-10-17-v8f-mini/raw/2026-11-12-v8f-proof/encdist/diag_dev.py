"""diag_dev.py -- which tensor of ADD175's train_step is on the CPU (coordinator diagnostic; decides nothing)."""
import sys, numpy as np, torch
sys.path.insert(0, "D:/tanitad/encdist/code"); sys.path.insert(0, "D:/tanitad/encdist/code/src")
import encdist_core as C
import v8f_lora_encoder as E
enc = C.build_encoder(0, "cuda"); head = C.make_head(0).to("cuda")
table = C.RowTable.from_npz("D:/tanitad/encdist/work/TRAIN_ROWS.npz", None)
frames = C.SlimFrames("D:/tanitad/encdist/frames/train")
rows = C.sample_batch(table, 0, 0)
fr = C.batch_frames(table, rows, frames)[:8].to("cuda")
f = enc.field(fr)
print("field", f.device, f.dtype)
tok = E.pooled_builder_shaped(enc, fr)
print("pooled", tok.device, tok.dtype, "head param", next(head.parameters()).device)
out = head(tok); print("out", out.device)
print("pres type", type(table.pres) if hasattr(table, "pres") else None)
