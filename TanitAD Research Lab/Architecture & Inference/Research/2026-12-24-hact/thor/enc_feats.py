"""Encoder size probe, step 1 (GPU, shares the machine with my own data job): the present frame of 10,000 HAct training scenes and of all D scenes, 26 x 64 patches in 96 numbers, taken after block 10 and 14 of DINOv3 ViT-L,
at its end, and at the end of DINOv3 ViT-S. Each source gets its own 96 main directions from the same 400 training frames."""
import json, os, sys, time, numpy as np, torch
sys.path[:0] = [open("/home/nvidia/hact/TREE_NT").read().strip() + "/stack/scripts"]
import hact_data as D
O = "/home/nvidia/hact/enc/"; os.makedirs(O, exist_ok=True); torch.set_num_threads(2); WL = "/home/nvidia/tanit-astra-research/models/dinov3_l"; WS = "/home/nvidia/tanit-astra-research/models/dinov3"
def vit_s():
    import timm; from safetensors.torch import load_file
    m = timm.create_model("vit_small_patch16_dinov3", pretrained=False, dynamic_img_size=True, num_classes=0); sd, new, used, tg = load_file(WS + "/model.safetensors"), {}, set(), m.state_dict()
    def k(n): used.add(n); return sd[n]
    new.update({"cls_token": k("embeddings.cls_token"), "reg_token": k("embeddings.register_tokens"), "patch_embed.proj.weight": k("embeddings.patch_embeddings.weight"), "patch_embed.proj.bias": k("embeddings.patch_embeddings.bias"), "norm.weight": k("norm.weight"), "norm.bias": k("norm.bias")})
    for i in range(12):
        s, t = f"layer.{i}.", f"blocks.{i}."
        for q in ("weight", "bias"): new.update({t + f"norm1.{q}": k(s + f"norm1.{q}"), t + f"norm2.{q}": k(s + f"norm2.{q}"), t + f"mlp.fc1.{q}": k(s + f"mlp.up_proj.{q}"), t + f"mlp.fc2.{q}": k(s + f"mlp.down_proj.{q}"), t + f"attn.proj.{q}": k(s + f"attention.o_proj.{q}")})
        new[t + "attn.qkv.weight"] = torch.cat([k(s + f"attention.{c}_proj.weight") for c in "qkv"]); b = {c: sd.get(s + f"attention.{c}_proj.bias") for c in "qkv"}; used.update(s + f"attention.{c}_proj.bias" for c in "qkv" if b[c] is not None)
        if t + "attn.q_bias" in tg: new[t + "attn.q_bias"], new[t + "attn.v_bias"] = b["q"], b["v"]
        elif t + "attn.qkv.bias" in tg: new[t + "attn.qkv.bias"] = torch.cat([b["q"], b["k"] if b["k"] is not None else torch.zeros_like(b["q"]), b["v"]])
        new[t + "gamma_1"], new[t + "gamma_2"] = k(s + "layer_scale1.lambda1"), k(s + "layer_scale2.lambda1")
    r = m.load_state_dict(new, strict=False); left = set(sd) - used - {"embeddings.mask_token"}; miss = [q for q in r.missing_keys if not q.endswith("k_bias")]; assert not left and not miss and not r.unexpected_keys, (left, miss, r.unexpected_keys); return m.eval()
tr = json.load(open("/home/nvidia/hact/work/tokens_train.json"))["tokens"]; tr = sorted(np.random.default_rng(3).choice(tr, 10000, replace=False).tolist()); d = json.load(open("/home/nvidia/hact/work2/tokens_d.json"))["tokens"]; toks = tr + d
json.dump({"tokens": toks, "n_train": len(tr)}, open(O + "tokens.json", "w")); items = [((t, 0), ("v2ep", t, 0)) for t in toks]; n = len(items); np.save(O + "rig.npy", D.rig_rows(items))
L, S = D.dinov3_l(WL).cuda().to(torch.bfloat16), vit_s().cuda().to(torch.bfloat16); mean, std = torch.tensor(D.MEAN).view(1, 3, 1, 1).cuda(), torch.tensor(D.STD).view(1, 3, 1, 1).cuda(); tap = {}
for b in (10, 14): L.blocks[b - 1].register_forward_hook(lambda m, i, o, b=b: tap.__setitem__(f"L{b}", o))
def run(im):
    x = ((im.permute(0, 3, 1, 2).cuda().float() / 255 - mean) / std).to(torch.bfloat16); tap["L24"] = L.forward_features(x); tap["S12"] = S.forward_features(x); return {k: v[:, -26 * 64:].float() for k, v in tap.items()}
dl = lambda idx: torch.utils.data.DataLoader(torch.utils.data.Subset(D.Frames(items), idx), batch_size=16, num_workers=5, prefetch_factor=4); B = {}
with torch.inference_mode():
    X = {}; g = torch.Generator().manual_seed(1); rows = sorted(np.random.default_rng(1).choice(len(tr), 400, replace=False).tolist())
    for _, im, _ in dl(rows):
        p = torch.randperm(26 * 64, generator=g)[:200].cuda()
        for k, v in run(im).items(): X.setdefault(k, []).append(v[:, p].flatten(0, 1))
    for k, v in X.items(): mu, vv, sd, sh = D.basis_of(torch.cat(v), 96); B[k] = (mu, vv, sd); print("ZZENC_BASIS", k, "width", v[0].shape[1], "share of the variance", round(sh, 3), flush=True)
    del X; A = {k: np.lib.format.open_memmap(O + k + ".npy", mode="w+", dtype=np.float16, shape=(n, 26 * 64, 96)) for k in B}; t0 = time.time(); c = 0
    for i, im, _ in dl(range(n)):
        for k, v in run(im).items(): A[k][int(i[0]):int(i[-1]) + 1] = D.reduced(v, *B[k]).clamp(-60000, 60000).cpu().numpy().astype(np.float16)
        c += len(i)
        if c % 1600 == 0: print("ZZENC", c, n, round((time.time() - t0) / c, 4), "s per frame", flush=True)
for a in A.values(): a.flush()
print("ZZENC_DONE", n, round(time.time() - t0), "s; weights L14", sum(p.numel() for p in L.parameters()) - sum(p.numel() for b in L.blocks[14:] for p in b.parameters()), "S12", sum(p.numel() for p in S.parameters()), flush=True)
