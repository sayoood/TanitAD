import sys
p = open("launch_gate.py", encoding="utf-8", newline="").read()
_lines = p.split("\n")
_i = [k for k, l in enumerate(_lines) if l.startswith("# refcv8-mapft: the MAP-ONLY")][0] - 1
anchor = "\n".join(_lines[_i:_i + 2]) + "\n"
assert p.count(anchor) == 1, anchor
nl = "\r\n" if "\r\n" in p else "\n"
block = '''# --------------------------------------------------------------------------------------------- #
# refcv8-nt-x4c / refcv8-nt-x4f: the A1 EXTENSION to 4 epochs (PREREG_NT_DECIDE sec. 4.2 UNDERTRAINED)  #
# --------------------------------------------------------------------------------------------- #
#: PREP (a1ext, 2026-12-03). refcv8-nt pins `--steps 12478` / `--snapshot-steps` / `--grad-share-at` as LITERALS, so A1's argv with
#: `--steps 24956` is REFUSED by the argv rules. These two profiles are refcv8-nt with exactly those three literals replaced:
#:   x4c = CONTINUE: resume A1's ckpt.pt (step 12,478) staged into a NEW --out, cosine re-spans 24,956 (a warm restart, see A1EXT_PREP.md);
#:   x4f = FRESH: a new 4-epoch run from theta_DEC, seed 0.
#: Both carry the open item NT-X4-AMENDMENT (the PI's choice and the PREREG amendment that registers the 4-epoch arm and its read)
#: until `_NT_X4_AMENDMENT_BLOB` names that file's git blob -- so no token can be PASS before the PI has decided.
_NT_X4_STEPS = "24956"
_NT_X4_EXT_SNAPS = "15598,18717,21837,24956"
_NT_X4_AMENDMENT_BLOB: str | None = None
_NT_X4_OPEN = ({"id": "NT-X4-AMENDMENT",
                "what": "the PI's choice (continue vs fresh) and the PREREG_NT_DECIDE amendment registering the 4-epoch arm: its steps, "
                        "snapshot set, selection rule and read. Closing it = writing that file's git blob into _NT_X4_AMENDMENT_BLOB",
                "owner": "PI -> the Master Mind"},)


def _nt_x4_profile(kind: str) -> dict:
    base = PROFILES["refcv8-nt"]
    snaps = _NT_X4_EXT_SNAPS if kind == "x4c" else "0,1560,3120,6239,9359,12478," + _NT_X4_EXT_SNAPS
    gsat = "18700,24950" if kind == "x4c" else "1000,6250,12450,18700,24950"
    vals = dict(base["required_values"], **{"--steps": _NT_X4_STEPS, "--snapshot-steps": snaps, "--grad-share-at": gsat})
    why = dict(base["required_values_why"], **{
        "--steps": "A1 extension: 4 epochs = 24,956 steps at batch 16 (PREREG sec. 4.2 UNDERTRAINED next lever)",
        "--snapshot-steps": "A1 extension: the 0.25-epoch grid continued to 4 epochs" + (" (new steps only: a resume writes no step-0 / 12,478)" if kind == "x4c" else ""),
        "--grad-share-at": "A1 extension: K7 readings at multiples of --grad-share-every 50"})
    return dict(base, name="refcv8-nt-" + kind,
                open_items=tuple(base.get("open_items") or ()) + (_NT_X4_OPEN if _NT_X4_AMENDMENT_BLOB is None else ()),
                required_values=vals, required_values_why=why)


PROFILES["refcv8-nt-x4c"] = _nt_x4_profile("x4c")
PROFILES["refcv8-nt-x4f"] = _nt_x4_profile("x4f")


'''.replace("\n", nl)
open("launch_gate_patched.py", "w", encoding="utf-8", newline="").write(p.replace(anchor, block + anchor))
print("ok", repr(nl))
