"""encdist_core.py -- card ADD175 (PREREG_V8F_PROOF_ADD175.md): shared pieces of the encoder-distance tooling.

Holds: the distance head and loss (card section 3), the row table + clip-level derangement, the train step with exact micro-batch accumulation, the
LoRA / frozen-weight bookkeeping the controls read, and the frame source. No GPU is required to import or test this file; a device argument selects it.
The LoRA encoder is the AR-2 module, copied unedited into src/ (blob sha in BUILD_ADD175.md): src/v8f_lora_encoder.py, with the cache builder's two
files beside it in src/builder/ (the module loads them by file path through V8F_LORA_BUILDER / V8F_LORA_SHIP).
"""
import hashlib, json, math, os, re, sys, time
sys.dont_write_bytecode = True
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
SRC = f"{HERE}/src"
os.environ.setdefault("V8F_LORA_BUILDER", f"{SRC}/builder/pull_encode_pooled.py")
os.environ.setdefault("V8F_LORA_SHIP", f"{SRC}/builder/dinov3_fp8_encode_ship.py")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import v8f_lora_encoder as E  # noqa: E402  (AR-2 module, unedited)

GRID = "8x20"
N_TOK, D_TOK = 160, 1024
LORA_R, LORA_ALPHA, LORA_TARGETS = 32, 32.0, ("q", "v")
HEAD_HEADS = 4
HUBER_DELTA, GAP_SCALE = 0.1, 30.0
CAP_PER_CLIP, N_TRAIN_CLIPS, H_MIN_T = 29, 1200, 10
DERANGE_RNG = 7


def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ------------------------------------------------------------------------------------------------ the distance head and the loss
class DistHead(nn.Module):
    """Card section 3: on the 8 x 20 pooled tokens (fp32): LayerNorm, attention pooling with ONE learned query (4 heads, d 1,024), Linear(d, 2).
    Outputs [presence logit, gap / 30]. Training only; discarded before the read. The head's only input is the pooled tokens."""

    def __init__(self, d=D_TOK, heads=HEAD_HEADS):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.out = nn.Linear(d, 2)

    def forward(self, x):                                   # x [B, 160, d] fp32
        h = self.ln(x.float())
        z, _ = self.attn(self.query.expand(h.shape[0], -1, -1), h, h, need_weights=False)
        return self.out(z[:, 0])


def make_head(seed, d=D_TOK, heads=HEAD_HEADS):
    """The head's init uses the global RNG seeded by ``seed`` (the encoder's LoRA-A init uses a private generator, so neither disturbs the other)."""
    torch.manual_seed(int(seed))
    return DistHead(d, heads)


def dist_loss(out, pres, gap_m, n_rows=None, n_pos=None):
    """Card section 3: BCE(presence) + Huber(gap / 30, delta 0.1) on rows with a lead. ``n_rows`` / ``n_pos`` default to this call's own counts; a
    micro-batch passes the WHOLE batch's counts so that the sum of micro-batch losses is exactly the full-batch loss (exact accumulation).
    out [n, 2]; pres [n] float 0 / 1; gap_m [n] metres (NaN where no lead). Returns (total, bce, huber)."""
    n_rows = int(len(pres)) if n_rows is None else int(n_rows)
    pos = pres > 0.5
    n_pos = int(pos.sum()) if n_pos is None else int(n_pos)
    bce = F.binary_cross_entropy_with_logits(out[:, 0], pres, reduction="sum") / max(n_rows, 1)
    if pos.any():
        hub = F.huber_loss(out[pos, 1], gap_m[pos] / GAP_SCALE, reduction="sum", delta=HUBER_DELTA) / max(n_pos, 1)
    else:
        hub = out.sum() * 0.0
    return bce + hub, bce, hub


# ------------------------------------------------------------------------------------------------ rows and the clip-level derangement
def derangement(n, rng_seed=DERANGE_RNG):
    """A clip-level derangement (no fixed point): d[j] = the clip whose labels clip j receives. One random cycle through all n clips (n >= 2)."""
    if n < 2:
        raise ValueError("a derangement needs at least 2 clips")
    p = np.random.default_rng(rng_seed).permutation(n)
    d = np.empty(n, np.int64)
    d[p] = np.roll(p, -1)
    assert (d != np.arange(n)).all() and len(np.unique(d)) == n
    return d


class RowTable:
    """Training rows of the clips: arrays clips[], clip_idx[], t[], pres[], gap[] (NaN without a lead), sorted by clip then t. ``label_perm`` (EP) maps each clip to the
    clip whose label rows it receives: row i of a clip (n_j rows) takes the label of row floor(i / n_j * n_d) of clip d(j)."""

    def __init__(self, clips, clip_idx, t, pres, gap, label_perm=None):
        self.clips = [str(c) for c in clips]
        self.clip_idx = np.asarray(clip_idx, np.int64)
        self.t = np.asarray(t, np.int64)
        self.pres = np.asarray(pres, np.float32)
        self.gap = np.asarray(gap, np.float32)
        self.starts = np.searchsorted(self.clip_idx, np.arange(len(self.clips) + 1))
        self.lab_pres, self.lab_gap = self.pres.copy(), self.gap.copy()
        if label_perm is not None:
            for j in range(len(self.clips)):
                a, b = self.starts[j], self.starts[j + 1]
                d = int(label_perm[j]); da, db = self.starts[d], self.starts[d + 1]
                src = da + (np.arange(b - a) * (db - da)) // max(b - a, 1)
                self.lab_pres[a:b], self.lab_gap[a:b] = self.pres[src], self.gap[src]

    @classmethod
    def from_npz(cls, path, perm_rng=None):
        z = np.load(path, allow_pickle=True)
        n = len(z["clips"])
        perm = derangement(n, perm_rng) if perm_rng is not None else None
        return cls(z["clips"], z["clip_idx"], z["t"], z["pres"], z["gap"], perm)

    def __len__(self):
        return len(self.t)


def sample_batch(table, seed, step, clips_per_batch=8, rows_per_clip=4):
    """Step ``step``'s rows, a pure function of (seed, step): ``clips_per_batch`` distinct clips, ``rows_per_clip`` rows each (without replacement inside a
    clip, with replacement when the clip has fewer). Clip-grouped so a step loads 8 frame files, not 32. Resume-exact."""
    rng = np.random.default_rng([int(seed), int(step)])
    cl = rng.choice(len(table.clips), size=min(clips_per_batch, len(table.clips)), replace=False)
    rows = []
    for j in cl:
        a, b = int(table.starts[j]), int(table.starts[j + 1])
        rows.extend(a + rng.choice(b - a, size=rows_per_clip, replace=(b - a) < rows_per_clip))
    return np.asarray(rows, np.int64)


# ------------------------------------------------------------------------------------------------ frames
class V2epFrames:
    """``frames(clip, steps) -> uint8 [n, 3, 256, 640]`` from ``<dir>/<clip>.v2ep.pt`` (the production frame builder's files), cache step g <-> raw frame 2 g.
    A one-entry cache keeps the last clip's dict (a batch is clip-grouped)."""

    def __init__(self, directory):
        self.dir, self._k, self._o = directory, None, None

    def __call__(self, clip, steps):
        if self._k != clip:
            self._o = torch.load(f"{self.dir}/{clip}.v2ep.pt", map_location="cpu", weights_only=False)
            self._k = clip
        return E.decode_cache_frames(self._o, steps)


def pack_slim(o, steps):
    """Keep ONLY the PNGs of the given cache steps (raw frame 2 g) of a v2ep dict: the dev box packs the ~29 rows a clip needs, so the shipped file is ~1/7 of the 37 MB v2ep.
    Same PNG bytes, so the decoded pixels are identical; -> {steps, jpeg_buf, jpeg_len, codec}."""
    steps = sorted({int(g) for g in steps})
    buf, lens = o["jpeg_buf"], o["jpeg_len"]
    offs = torch.cat([torch.zeros(1, dtype=lens.dtype), lens.cumsum(0)])
    parts = [buf[offs[2 * g]:offs[2 * g + 1]].clone() for g in steps]
    return {"steps": torch.tensor(steps, dtype=torch.int64), "jpeg_buf": torch.cat(parts), "jpeg_len": torch.tensor([len(x) for x in parts], dtype=torch.int64), "codec": "png"}


def decode_slim(o, steps):
    import torchvision
    idx = {int(g): i for i, g in enumerate(o["steps"].tolist())}
    offs = torch.cat([torch.zeros(1, dtype=torch.int64), o["jpeg_len"].cumsum(0)])
    return torch.stack([torchvision.io.decode_png(o["jpeg_buf"][offs[idx[int(g)]]:offs[idx[int(g)] + 1]].clone()) for g in steps])


class SlimFrames(V2epFrames):
    """``<dir>/<clip>.slim.pt`` (pack_slim output) when present, else the full ``<clip>.v2ep.pt``."""

    def __call__(self, clip, steps):
        sp = f"{self.dir}/{clip}.slim.pt"
        if os.path.exists(sp):
            if self._k != clip:
                self._o = torch.load(sp, map_location="cpu", weights_only=False); self._k = clip
            return decode_slim(self._o, steps)
        return super().__call__(clip, steps)


def batch_frames(table, rows, frames):
    """rows (indices into the table) -> uint8 [len(rows), 3, H, W] in row order (consecutive rows of one clip are fetched together)."""
    out = [None] * len(rows)
    i = 0
    while i < len(rows):
        c = table.clip_idx[rows[i]]
        j = i
        while j < len(rows) and table.clip_idx[rows[j]] == c:
            j += 1
        fr = frames(table.clips[c], [int(x) for x in table.t[rows[i:j]]])
        for k in range(i, j):
            out[k] = fr[k - i]
        i = j
    return torch.stack(out)


# ------------------------------------------------------------------------------------------------ frozen-weight and LoRA bookkeeping
def _norm_name(n):
    return n.replace(".base.", ".")


def frozen_state_sha256(backbone):
    """sha256 over the backbone's state dict MINUS the LoRA keys, names normalised to the plain model's (``.base.`` removed), in sorted-name order: equals the
    plain model's own state-dict hash, so 'bit-identical to the checkpoint' is a hash comparison."""
    sd = {_norm_name(k): v for k, v in backbone.state_dict().items() if "lora_" not in k}
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode()); h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


def lora_named(enc):
    return {n: p for n, p in enc.named_parameters() if "lora_" in n}


def block_of(name):
    m = re.search(r"layer\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def lora_B_nonzero_by_block(enc):
    out = {}
    for n, p in lora_named(enc).items():
        if "lora_B" in n:
            b = block_of(n)
            out[b] = out.get(b, False) or bool(float(p.detach().abs().sum()) > 0.0)
    return out


def lora_snapshot(enc):
    return {n: p.detach().clone() for n, p in lora_named(enc).items()}


def lora_max_abs_change(enc, snap):
    return max((float((p.detach() - snap[n]).abs().max()) for n, p in lora_named(enc).items()), default=0.0)


def lora_grad_norm(enc):
    g = [p.grad for p in lora_named(enc).values()]
    if any(x is None for x in g):
        return None
    return float(torch.sqrt(sum((x.double() ** 2).sum() for x in g)))


# ------------------------------------------------------------------------------------------------ one optimisation step (exact micro-batch accumulation)
def lr_at(step, steps, base_lr, warmup):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(steps - warmup, 1)))


def train_step(enc, head, opt, frames_u8, pres, gap_m, *, loss_weight=1.0, micro=E.BUILDER_BATCH, mutate=None, device="cpu"):
    """ONE optimiser step on the whole batch. The batch's loss is BCE-mean + Huber-mean-over-positives; the encoder runs in micro-batches of ``micro`` frames
    (builder-shaped, 8) and each micro-batch's loss is divided by the WHOLE batch's row / positive counts, so the accumulated gradient equals the full-batch
    gradient. pooled tokens are fp32 and NOT quantised (card section 3).
    mutate (deliberate-regression arms of the controls only): 'detach' feeds the head detached tokens; 'weight_ignored' ignores ``loss_weight``.
    Returns {loss, bce, huber, lora_grad_norm}."""
    n = int(frames_u8.shape[0]); n_pos = int((pres > 0.5).sum())
    w = 1.0 if mutate == "weight_ignored" else float(loss_weight)
    opt.zero_grad(set_to_none=True)
    tot = bce_t = hub_t = 0.0
    for s in range(0, n, micro):
        fr = frames_u8[s:s + micro].to(device)
        tok = E.pooled_builder_shaped(enc, fr)
        if mutate == "detach":
            tok = tok.detach()
        out = head(tok)
        loss, bce, hub = dist_loss(out, pres[s:s + micro].to(device), gap_m[s:s + micro].to(device), n_rows=n, n_pos=n_pos)
        (loss * w).backward()
        tot += float(loss.detach()); bce_t += float(bce.detach()); hub_t += float(hub.detach())
    gn = lora_grad_norm(enc)
    opt.step()
    return {"loss": tot, "bce": bce_t, "huber": hub_t, "lora_grad_norm": gn}


def make_optimizer(enc, head, lr, wd=0.01, mutate=None):
    params = list(head.parameters())
    if mutate != "optimizer_without_lora":
        params = enc.lora_parameters() + params
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd)


def build_encoder(seed, device, dtype=torch.bfloat16, quantize=False):
    """The real DINOv3 ViT-L/16 + LoRA (rank 32, q / v, 24 blocks): weights from the local HF cache only, safetensors sha256 checked against the cache
    builder's. quantize False for training (the head reads fp32 tokens); the re-encode builds its own encoder with quantize True."""
    return E.DinoV3LoRAEncoder.from_pretrained(r=LORA_R, alpha=LORA_ALPHA, targets=LORA_TARGETS, dropout=0.0, seed=seed, grid=GRID, quantize=quantize,
                                               device=device, dtype=dtype, verify_sha=True)


# ------------------------------------------------------------------------------------------------ the tiny stand-in ViT (tests)
class _Out:
    def __init__(self, h):
        self.last_hidden_state = h


class _Attn(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = (nn.Linear(d, d) for _ in range(4))

    def forward(self, x):
        b, n, d = x.shape; h = self.heads
        q, k, v = (f(x).view(b, n, h, d // h).transpose(1, 2) for f in (self.q_proj, self.k_proj, self.v_proj))
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d)
        return self.o_proj(a)


class _Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attention = _Attn(d, heads)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class TinyViT(nn.Module):
    """Same attention naming as the HF DINOv3 (``layer.<i>.attention.{q,k,v,o}_proj``), 5 special tokens, a 16 x 40 patch grid on a 256 x 640 frame: the
    LoRA wiring, the builder's pooling and the controls run on it unchanged. Not a model of DINOv3's quality."""

    def __init__(self, d=16, blocks=3, heads=2, dtype=torch.float32):
        super().__init__()
        self.patch = nn.Conv2d(3, d, 16, 16)
        self.special = nn.Parameter(torch.randn(5, d) * 0.02)
        self.layer = nn.ModuleList([_Block(d, heads) for _ in range(blocks)])
        self.to(dtype)

    def forward(self, pixel_values):
        x = self.patch(pixel_values.to(self.patch.weight.dtype)).flatten(2).transpose(1, 2)
        x = torch.cat([self.special.expand(x.shape[0], -1, -1).to(x.dtype), x], 1)
        for b in self.layer:
            x = b(x)
        return _Out(x)


def tiny_encoder(seed=0, d=16, blocks=3, quantize=False, grid=GRID, init_seed=123):
    torch.manual_seed(init_seed)
    bb = TinyViT(d, blocks, 2)
    m, s = E.mean_std(torch.float32, "cpu")
    enc = E.DinoV3LoRAEncoder(bb, m, s, r=4, alpha=4.0, targets=LORA_TARGETS, seed=seed, grid=grid, quantize=quantize)
    enc._head_heads = 2
    return enc


def tiny_plain_hash(init_seed=123, d=16, blocks=3):
    torch.manual_seed(init_seed)
    return frozen_state_sha256(TinyViT(d, blocks, 2))


def synthetic_frames(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (n, 3, E.FRAME_H, E.FRAME_W), dtype=torch.uint8, generator=g)


def peak_mem_mb(device):
    if str(device).startswith("cuda"):
        return round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 2 ** 20, 1)
    except Exception:
        return None
