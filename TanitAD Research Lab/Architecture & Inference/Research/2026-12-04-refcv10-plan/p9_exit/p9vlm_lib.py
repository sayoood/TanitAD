"""P9 L-VLM shared code (PREREG_P9_EXIT_VLM.md): the question, the option permutation, the answer parse, the call rule, the sampling rules.
Pure python/numpy: no torch import here, so the tests run on CPU."""
from __future__ import annotations
import hashlib
import numpy as np

PROMPT_VERSION = "p9vlm-2026-12-06-a"
OPTS = ("EXIT_L", "EXIT_R", "NONE", "UNSURE")          # canonical meanings
LETTERS = ("A", "B", "C", "D")
# two letter assignments (canonical order, and the reverse): the option order is not inert (vlm_semantic_labels.py measured +8.9 pp recall)
PERMS = ((0, 1, 2, 3), (3, 2, 1, 0))                    # PERMS[p][letter_index] = canonical option index
TEXT = {
    "EXIT_L": "the car leaves the road it is driving on, to the LEFT, onto an exit, a slip road or a ramp (a separate road branching off)",
    "EXIT_R": "the car leaves the road it is driving on, to the RIGHT, onto an exit, a slip road or a ramp (a separate road branching off)",
    "NONE": "the car stays on its road: a bend, a curve, a lane change, or an ordinary junction or side-street turn, with no exit or ramp",
    "UNSURE": "it cannot be told from these images",
}
FRAME_LABELS = ("start of the manoeuvre", "2 s later", "end of the manoeuvre", "4 s after the end")


def build_prompt(perm_idx: int, with_question: bool = True) -> str:
    perm = PERMS[perm_idx]
    head = ("These are 4 frames from the forward camera of a car, in time order: "
            + "; ".join(f"image {k + 1} = {l}" for k, l in enumerate(FRAME_LABELS)) + ". "
            "During this time the car's path turned away from its previous heading.\n")
    if not with_question:
        return head + "Answer with one letter.\n" + "".join(f"{L}\n" for L in LETTERS) + "Answer:"
    q = "Which statement describes what the car did?\n"
    opts = "".join(f"{L}. {TEXT[OPTS[perm[i]]]}\n" for i, L in enumerate(LETTERS))
    return head + q + opts + "Answer with one letter only."


def probs_to_canonical(letter_probs, perm_idx: int):
    """letter_probs: 4 probabilities for the letters A..D (renormalised over the 4). Returns canonical-order probabilities."""
    p = np.asarray(letter_probs, np.float64)
    p = p / p.sum()
    out = np.zeros(4)
    for i, c in enumerate(PERMS[perm_idx]):
        out[c] = p[i]
    return out


def event_call(canon_probs_by_perm):
    """canon_probs_by_perm: list over the two permutations of canonical-order probability vectors.
    Averaged over the permutations; the event is a VLM-EXIT iff the argmax is EXIT_L or EXIT_R. Returns (call 0/1, side +1 L / -1 R / 0, p_exit)."""
    m = np.mean(np.asarray(canon_probs_by_perm, np.float64), axis=0)
    k = int(np.argmax(m))                                     # ties go to the lower index (EXIT_L, EXIT_R first: tie-break is documented, not tuned)
    return (1 if k in (0, 1) else 0), (1 if k == 0 else -1 if k == 1 else 0), float(m[0] + m[1])


def _h(salt: bytes, i: int) -> int:
    return int.from_bytes(hashlib.sha256(salt + str(int(i)).encode()).digest()[:8], "big")


def dry_run_ids(n_events: int, n: int = 20):
    return sorted(int(x) for x in np.random.default_rng(20261207).choice(n_events, n, replace=False))


def shuffle_arm_ids(ref_label, n_total: int = 300):
    """Regression arm subsample: ALL reference-POS events + the NEG events with the smallest sha256(b'P9VLM_SHUF_V1|'+id), up to n_total."""
    ref = np.asarray(ref_label)
    pos = [int(i) for i in np.flatnonzero(ref == 1)]
    neg = sorted((int(i) for i in np.flatnonzero(ref == 0)), key=lambda i: _h(b"P9VLM_SHUF_V1|", i))[: max(0, n_total - len(pos))]
    return sorted(pos + neg)


def shuffle_partner(ids, seed: int = 20261208):
    """Frames of event ids[j] are replaced by the frames of ids[perm[j]] (a derangement of the subsample)."""
    ids = list(ids); r = np.random.default_rng(seed)
    while True:
        p = r.permutation(len(ids))
        if all(p[j] != j for j in range(len(ids))):
            return {ids[j]: ids[int(p[j])] for j in range(len(ids))}


def control_ids(calls, n_each: int = 20):
    """Hand-check control: the n_each events with call==1 and the n_each with call==0 of smallest sha256(b'P9VLM_CTRL_V1|'+id). Seals the RULE, not the result."""
    calls = np.asarray(calls)
    key = lambda i: _h(b"P9VLM_CTRL_V1|", i)
    return (sorted((int(i) for i in np.flatnonzero(calls == 1)), key=key)[:n_each],
            sorted((int(i) for i in np.flatnonzero(calls == 0)), key=key)[:n_each])


def cluster_bootstrap_rate(flags, clusters, n_boot=2000, seed=20261207):
    """Rate of `flags` with a clip-cluster percentile 95 % interval (resample clusters with replacement)."""
    flags = np.asarray(flags, float); cl = np.asarray(clusters)
    u, inv = np.unique(cl, return_inverse=True)
    s = np.bincount(inv, weights=flags, minlength=len(u)); n = np.bincount(inv, minlength=len(u)).astype(float)
    r = np.random.default_rng(seed); out = np.empty(n_boot)
    for b in range(n_boot):
        j = r.integers(0, len(u), len(u)); out[b] = s[j].sum() / max(n[j].sum(), 1)
    return float(s.sum() / n.sum()), (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)))


# ---- seal (the v1/v2/GEOM scheme: sha256 of every byte above the final `sha256:` line) ----
def seal_digest(path):
    b = open(path, "rb").read(); i = b.rstrip(b"\n").rfind(b"\nsha256:")
    return hashlib.sha256(b[:i + 1]).hexdigest() if i >= 0 else None


def verify_seal(path, sha_file=None):
    sha_file = sha_file or path.replace(".md", ".sha256")
    want = open(sha_file).read().split()[0]; got = seal_digest(path)
    last = open(path, "rb").read().rstrip(b"\n").rsplit(b"\n", 1)[-1].decode()
    if got != want or last != "sha256: " + want:
        raise RuntimeError(f"seal mismatch: computed {got} file {want} line {last}")
    return got


def seal_file(path):
    """Append the seal: the file must end with a newline and must not carry a sha256 line yet.  Writes <path>.sha256 as well."""
    b = open(path, "rb").read()
    assert b.endswith(b"\n") and b"\nsha256:" not in b, "already sealed or no final newline"
    dg = hashlib.sha256(b).hexdigest()
    open(path, "wb").write(b + ("sha256: " + dg + "\n").encode())
    open(path.replace(".md", ".sha256"), "wb").write((dg + "  " + path.replace("\\", "/").rsplit("/", 1)[-1] + " (bytes above the final sha256 line)\n").encode())
    return dg
