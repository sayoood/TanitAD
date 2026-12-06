"""P9 L-VLM stage 2 (GPU): one forward pass per (event, letter permutation) over the 4 frames; reads the next-token logits of the letters A..D.
No generation, no sampling, no free text: the answer is the letter distribution. Resumable JSONL (one line per event x perm x arm), STATUS json.
usage: python p9vlm_run.py <events_npz> <frames_dir> <out_dir> --model <path|repo> --arm main|shuffle|noq [--ids i,j,k] [--lock-wait]
UNTESTED ON GPU when written (no weights were cached): the dry run on <= 20 events is the first execution (HANDOFF_P9VLM.md)."""
import argparse, json, os, socket, subprocess, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p9vlm_lib as L

LOCK = "C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock"
IDLE_MIB = 3500


def vram_used_mib():
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return int(o.strip().splitlines()[0])


def take_lock(job, wait=True, poll=60):
    body = json.dumps({"job": job, "pid": os.getpid(), "host": socket.gethostname(), "acquired": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    while True:
        if not os.path.exists(LOCK) and vram_used_mib() < IDLE_MIB:
            try:
                fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, body.encode()); os.close(fd); return body
            except FileExistsError:
                pass
        if not wait:
            raise SystemExit("GPU lock held or GPU busy: " + (open(LOCK).read() if os.path.exists(LOCK) else "vram"))
        time.sleep(poll)


def release_lock(body):
    if os.path.exists(LOCK) and open(LOCK).read() == body:        # exact-content match only
        os.remove(LOCK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("events"); ap.add_argument("frames"); ap.add_argument("out")
    ap.add_argument("--model", required=True); ap.add_argument("--arm", default="main", choices=("main", "shuffle", "noq", "cf"))
    ap.add_argument("--design", default="v1", choices=("v1", "v2"), help="v2: 4 cyclic letter shifts per event + content-free arm 'cf' (PREREG_P9_EXIT_VLM_V2.md); v1 unchanged")
    ap.add_argument("--ids"); ap.add_argument("--lock-wait", action="store_true"); ap.add_argument("--max-seconds-per-event", type=float, default=15.0)
    ap.add_argument("--lock", default="devbox", choices=("devbox", "none"), help="none: the caller (pod_chunk.sh) holds the pod flock /workspace/locks/gpu.lock")
    ap.add_argument("--budget-s", type=float, default=0.0, help="exit cleanly after this many seconds of passes (0 = unlimited); resumable")
    ap.add_argument("--yield-file", default="", help="exit cleanly after the event in hand when this file exists (PRIORITY_refcv9 / STOP)")
    a = ap.parse_args()
    z = np.load(a.events, allow_pickle=False); n = len(z["t0"]); os.makedirs(a.out, exist_ok=True)
    ids = [int(x) for x in a.ids.split(",")] if a.ids else list(range(n))
    partner = {}
    if a.arm == "shuffle":
        ids = L.shuffle_arm_ids(z["ref_label"]); partner = L.shuffle_partner(ids)
    elif a.arm == "noq" and not a.ids:
        ids = L.shuffle_arm_ids(z["ref_label"])                  # the same 300 events (prereg diagnostics)
    NP = 4 if a.design == "v2" else 2
    if a.arm == "cf":
        assert a.design == "v2", "the content-free arm exists only in v2"
        ids = list(range(len(L.CF_KINDS)))                       # "events" = the content-free frame sets
    jl = os.path.join(a.out, f"results_{a.arm}.jsonl"); st = os.path.join(a.out, f"STATUS_{a.arm}.json")
    done = set()
    if os.path.exists(jl):
        for ln in open(jl):
            r = json.loads(ln); done.add((r["ev"], r["perm"]))
    todo = [(i, p) for i in ids for p in range(NP) if (i, p) not in done]
    lock = take_lock(f"p9vlm_{a.arm}", wait=a.lock_wait) if a.lock == "devbox" else None
    try:
        import torch
        from PIL import Image
        from transformers import AutoModelForImageTextToText, AutoProcessor
        proc = AutoProcessor.from_pretrained(a.model)
        model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0}).eval()
        tok = proc.tokenizer
        lid = [tok.encode(x, add_special_tokens=False)[0] for x in L.LETTERS]
        assert len(set(lid)) == 4, lid
        t_start = time.time(); nd = 0; slow = 0
        for (i, p) in todo:
            if (a.budget_s and time.time() - t_start > a.budget_s) or (a.yield_file and os.path.exists(a.yield_file)):
                print("ZZYIELD done_this_chunk", nd); return
            src = partner.get(i, i)
            if a.arm == "cf":
                ims = [Image.new("RGB", (512, 288), (L.CF_GRAY_LEVELS[i],) * 3) for k in range(4)]
            else:
                ims = [Image.open(os.path.join(a.frames, f"e{src:05d}_f{k}.jpg")).convert("RGB") for k in range(4)]
            msg = [{"role": "user", "content": [{"type": "image", "image": im} for im in ims]
                    + [{"type": "text", "text": L.build_prompt(p, with_question=(a.arm != "noq"), design=a.design)}]}]
            inp = proc.apply_chat_template(msg, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(model.device)
            t1 = time.time()
            with torch.no_grad():
                lg = model(**inp).logits[0, -1].float()
            lp = torch.log_softmax(lg, -1)[lid].cpu().numpy()
            dt = time.time() - t1
            rec = {"ev": i, "perm": p, "arm": a.arm, "src_ev": src, "letter_logp": [round(float(x), 5) for x in lp],
                   "mass4": round(float(np.exp(lp).sum()), 5), "s": round(dt, 3), "prompt": L.PROMPT_VERSION, "design": a.design, "n_tok": int(inp["input_ids"].shape[1])}
            with open(jl, "a") as f:
                f.write(json.dumps(rec) + "\n")
            nd += 1; slow += dt > a.max_seconds_per_event
            if nd % 10 == 0 or nd == len(todo):
                json.dump({"arm": a.arm, "done": nd + len(done), "total": len(ids) * NP, "elapsed_s": round(time.time() - t_start), "last_s": rec["s"],
                           "slow_passes": int(slow), "vram_mib_dedicated_hint": vram_used_mib(), "state": "RUNNING"}, open(st, "w"))
            if nd == 20 and slow >= 10:
                raise SystemExit("THROUGHPUT STOP: >= 10 of the first 20 passes above %.0f s (WDDM spill?)" % a.max_seconds_per_event)
        json.dump({"arm": a.arm, "done": len(ids) * NP, "total": len(ids) * NP, "state": "DONE", "elapsed_s": round(time.time() - t_start)}, open(st, "w"))
    finally:
        if lock is not None:
            release_lock(lock)


if __name__ == "__main__":
    main()
