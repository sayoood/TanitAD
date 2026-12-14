"""seal_s3_card.py -- draft PREREG_R10S3.md + the facts that close it -> the sealed card and its sha256 sidecar (what close_s3_pins.py --prereg takes).

    python seal_s3_card.py --draft PREREG_R10S3.md --out-dir DIR --date YYYY-MM-DD --admitted none|r10bev[,..] [--dose r10bev=19] \
        --read-outcome r10wps=<OUTCOME> --read-outcome r10bev=<OUTCOME> --str-labels-md5 M --hier-const-md5 M --xtac-a1 <X-TACK outcome> [--read-kit <tree>/.../2026-12-07-r10-arm-read/code/r10_s3.py]

--read-kit also writes the card's sha256 into the S3 read kit (`CARD_SEALED_SHA256`; while it is None no S3 number is `presentable`); it refuses a kit that already carries another sha.

It only FILLS what the draft names as open (first line, seal paragraph, the four rows R10S3-PREREG / ADMITTED / STR-LABELS / HIER-CONST / XTAC-A1) and adds one facts block; no bar, rule or estimator text is touched.
Refuses (exit 2, nothing written): an admitted lever whose own read outcome is not PASS (the card's admission rule) or that has no outcome; an outcome PASS that is not admitted without --not-admitted-why; a dosed lever without
--dose; a bad md5 / date; X-TACK ADVERSE (Q9: R10-H must be respecified by a pre-fire amendment first); a card that still says PROPOSED / DRAFT / NOT SEALED in sec. 1-8 after the edit. The PI's items (cost cap, Q8, read go's) stay open:
the gate asks for the cost cap itself."""
import argparse, hashlib, re, sys
from pathlib import Path

DOSED = ("r10wps", "r10bev"); LEVERS = ("r10scr", "r10bev", "r10wps", "p3wpi")                    # = launch_gate.R10S3_S2_LEVERS
PASS = ("PASS", "LEVER-PASS")                                                                  # r10_read.py writes LEVER-PASS


class Refused(Exception):
    pass


def kv(items, what):
    d = {}
    for it in items or []:
        k, _, v = it.partition("=")
        if k not in LEVERS or not v or k in d: raise Refused(f"{what} {it!r}: expected one <lever>=<value> per lever of {LEVERS}")
        d[k] = v
    return d


def row(lines, tag, text):
    ix = [i for i, l in enumerate(lines) if l.startswith(f"| **{tag}** |")]
    if len(ix) != 1: raise Refused(f"row {tag}: {len(ix)} hits")
    c = lines[ix[0]].split(" | "); c[1] = f"**CLOSED.** {text} Was: {c[1]}"; lines[ix[0]] = " | ".join(c)


def seal(draft: str, *, date, admitted, dose, outcomes, str_md5, hier_md5, xtac, why="") -> str:
    if not re.fullmatch(r"20\d\d-\d\d-\d\d", date): raise Refused(f"date {date!r}")
    for n, m in (("str-labels", str_md5), ("hier-const", hier_md5)):
        if not re.fullmatch(r"[0-9a-f]{32}", m): raise Refused(f"{n} md5 {m!r} is not 32 lower-case hex digits")
    if any(x not in LEVERS for x in admitted) or len(set(admitted)) != len(admitted): raise Refused(f"admitted {admitted}")
    for x in ("r10wps", "r10bev"):
        if x not in outcomes: raise Refused(f"--read-outcome {x}=... is required: the set is decided by the two S2 reads")
    for x in admitted:
        if outcomes.get(x) not in PASS: raise Refused(f"{x} is admitted but its own read says {outcomes.get(x)!r}: only PASS is admitted (card sec. 8, admission rule)")
        if x in DOSED and not re.fullmatch(r"\d+(\.\d+)?", dose.get(x, "")): raise Refused(f"{x} is dosed: --dose {x}=<w> is required")
    for x, o in outcomes.items():
        if o in PASS and x not in admitted and not why: raise Refused(f"{x} reads PASS but is not admitted: say why (--not-admitted-why)")
    if set(dose) - set(admitted): raise Refused(f"--dose for a lever that is not admitted: {sorted(set(dose) - set(admitted))}")
    if not xtac or "ADVERSE" in xtac.upper(): raise Refused(f"X-TACK outcome {xtac!r}: ADVERSE (or none) needs the Q9 amendment before the seal")
    L = draft.split("\n"); T = "**DRAFT for the MM to seal. NOT SEALED.**"
    if L[0].count(T) != 1: raise Refused("the first line is not the draft's")
    L[0] = L[0].replace(T, f"**SEALED {date} by the Master Mind (MM 4a3d05), before any S3 arm was bound.**")
    adm = ", ".join(admitted) or "none"; ds = "; ".join(f"{k} fixed weight {v}" for k, v in dose.items()) or "no dosed lever"; oc = ", ".join(f"{k} {v}" for k, v in sorted(outcomes.items()))
    row(L, "R10S3-PREREG", f"This file is the sealed card ({date}); its sha256 is in `PREREG_R10S3.sha256`, its git blob in `_R10S3_PREREG_BLOB`.")
    row(L, "R10S3-ADMITTED", f"Admitted: **{adm}** ({ds}). Own-card outcomes: {oc}.{' ' + why if why else ''}")
    row(L, "R10S3-STR-LABELS", f"Built on Thor, md5 `{str_md5}`."); row(L, "R10S3-HIER-CONST", f"Built on Thor, md5 `{hier_md5}`."); row(L, "R10S3-XTAC-A1", f"Read: {xtac}; Q9's ADVERSE branch does not apply.")
    ix = [i for i, l in enumerate(L) if l.startswith("* **Seal (the MM's act, not this draft's).**")]
    if len(ix) != 1: raise Refused("the seal paragraph is not the draft's")
    L[ix[0]] = f"* **Seal.** Sealed {date}. Admitted S2 levers: **{adm}** ({ds}); strategic labels md5 `{str_md5}`; const table md5 `{hier_md5}`; X-TACK on A1: {xtac}. Done at the seal:"
    out = "\n".join(L); body = out[:out.index("\n## 9. MM decisions")]
    left = [w for w in ("PROPOSED", "DRAFT", "NOT SEALED") if w in body]
    if left: raise Refused(f"the text before sec. 9 still says {left}")
    return out


def pin_read_kit(src: bytes, sha: str, date: str) -> bytes:
    """r10_s3.py with the sealed card's sha256 (and CARD's label). The same sha again is a no-op; another sha refuses."""
    if b"\r" in src: raise Refused("r10_s3.py has CR line ends")
    m = re.findall(rb'^CARD_SEALED_SHA256 = (None|"[0-9a-f]{64}")$', src, re.M)
    if len(m) != 1: raise Refused(f"r10_s3.py: {len(m)} CARD_SEALED_SHA256 lines")
    if m[0] == f'"{sha}"'.encode(): return src
    if m[0] != b"None": raise Refused("r10_s3.py already carries another card sha256")
    src = src.replace(b"\nCARD_SEALED_SHA256 = None\n", f'\nCARD_SEALED_SHA256 = "{sha}"\n'.encode())
    out, n = re.subn(rb'^CARD = "PREREG_R10S3\.md \(DRAFT[^"]*"$', f'CARD = "PREREG_R10S3.md (SEALED {date}; 2026-12-11-r10s3-prereg)"'.encode(), src, flags=re.M)
    if n != 1: raise Refused(f"r10_s3.py: {n} draft CARD lines")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("draft", "out-dir", "date", "admitted", "str-labels-md5", "hier-const-md5", "xtac-a1"): ap.add_argument("--" + k, required=True)
    ap.add_argument("--dose", action="append"); ap.add_argument("--read-outcome", action="append"); ap.add_argument("--not-admitted-why", default=""); ap.add_argument("--read-kit"); a = ap.parse_args(argv)
    try:
        adm = () if a.admitted == "none" else tuple(a.admitted.split(","))
        b = seal(Path(a.draft).read_bytes().decode("utf-8"), date=a.date, admitted=adm, dose=kv(a.dose, "--dose"), outcomes=kv(a.read_outcome, "--read-outcome"), str_md5=a.str_labels_md5, hier_md5=a.hier_const_md5,
                 xtac=a.xtac_a1, why=a.not_admitted_why).encode("utf-8")
        h = hashlib.sha256(b).hexdigest(); kit = pin_read_kit(Path(a.read_kit).read_bytes(), h, a.date) if a.read_kit else None
    except Refused as e:
        print(f"REFUSED: {e}"); return 2
    d = Path(a.out_dir); d.mkdir(parents=True, exist_ok=True)
    if kit is not None: Path(a.read_kit).write_bytes(kit)
    (d / "PREREG_R10S3.md").write_bytes(b); (d / "PREREG_R10S3.sha256").write_bytes(f"{h}  PREREG_R10S3.md\n".encode()); print("ZZSEALED", h, len(b), "read kit pinned" if kit is not None else "READ KIT NOT PINNED (--read-kit)"); return 0


if __name__ == "__main__":
    sys.exit(main())
