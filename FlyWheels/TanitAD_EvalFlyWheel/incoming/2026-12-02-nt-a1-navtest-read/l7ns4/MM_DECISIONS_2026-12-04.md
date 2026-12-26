# L7-NS-4: MM decisions on the draft's open items (2026-12-04, before sealing)

The card is still UNSEALED. It is sealed (sha256 and UTC time written into it) only after items 1-3 are closed by the build, and before any Stage A fit exists.

| item (PREREG sec. 15) | decision | why |
|---|---|---|
| 1. masked known values | Closed by the build: the mask and q re-dump runs on the DEV BOX, the bank's own device (the draft's K5 finding: cross-device fans differ), under the dev-box GPU lock (`gpu_lock.acquire`, never pre-empting). Every sec. 2 / sec. 10 known value is recomputed on the masked survivors and written into the card before sealing. K = 16 and the top-32 subset stay fixed whatever they read. | Labels (q) were computed on dev-box fans. A pod re-dump would invalidate them. |
| 2. A-CV (c) comparator | Pinned to the git blob of `l7ns3/code/l7ns3_bankcv.py` at the landing commit. Its re-run uses the same folds and seed. | A code blob is a claim about a file we hold. |
| 3. Stage B module list | Pinned by the build agent from `refc.py`, file:line, before sealing. Stage B's runs keep their own seal amendment for the cache index only. | An architecture pin, not a bar. |
| 4. gate Stage A? | YES, gated. | The PI rule names any training session. REFe gated its head-only refit (`H-REFE-SAFEHEAD-1`). G-LIVE's non-zero-grad and zero-control checks are exactly what catches the "built, tested, unreachable" class. |
| 4b. gate route | PREFERRED: a separate runner and gate module in the L7-NS-4 package that IMPORTS `stack/scripts/launch_gate.py`'s machinery and adds NEW profile dicts, as REFe's own gate does. `stack/scripts/launch_gate.py` is not edited, so no existing fingerprint moves and the A1X-C closure is untouched. FALLBACK, only if the import route is infeasible (say why): a `launch_gate.py` patch, landed only after A1X-C's token is minted and its run has launched. | Avoids voiding A1X-C's bound records. |
| 5. Stage B frame source | Deferred to the Stage B build, and it moves no bar. First choice: a read-only copy of the needed logs' v2ep files from Thor, as L7-NS-2 S1a did, measured on a 10-log pilot first; never while it slows A1X-C's data loading (check A1X-C's s/step before and during). A pod-side public OpenScene download needs its own PI go. Either way, an overlap set of the existing bank logs must match byte for byte (sha256 manifest) before any Stage B token. | Home uplink is slow (memory: home uplink starves pod copies); a download is a PI decision. |

Compute stays on the shared pod's A5000, under `/workspace/SHARING.md` (GPU flock, PRIORITY files). The only exception is the dev-box mask re-dump (~1.3 GPU-h ESTIMATED), which runs queued behind REFe's dev-box job. Thor is not used.
