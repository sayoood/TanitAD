# AMENDMENT_1_SSPOOL, note 1 (MM, 2026-12-06 ~09:15Z): the input byte-identity check, as written, FAILED; contents are equal

`AMENDMENT_1_SSPOOL.md` (sha256 `d4ed4a12...`, unchanged) section 1.1 says the 8 pool logs already local (`F:/vdactrk_trk_hc40/navsim_logs/trainval`)
"must be byte-identical to the pod copies".

- **As written: FAIL.** All 8 differ in bytes (e.g. 6,454,949 B local vs 6,471,921 B pod for `2021.06.14.13.27.42_veh-35_04793_04883.pkl`).
- **Content: equal on 8 of 8** (MEASURED): unpickled with the route's own `ss_common.SafeUnpickler`, every frame of every log compared recursively
  (dict keys, list lengths, ndarray dtype + shape + values, NaN-aware for float arrays): all equal (604 / 179 / 722 / 142 / 346 / 700 / 120 / 846 frames).
  The byte difference is serialisation only.
- The 107 pod copies are verified by a pod-side sha256 manifest (`C:/Users/Admin/ss_label/real_meta/manifest.sha256`, 107 / 107 OK, 668,239,009 B).
- **Handling:** no bar moves. The binding equivalence test of the inputs is the amendment's **CTRL-RELABEL-425** (the re-label of the 425 CTRL-LABEL-ID
  tokens, which now reads the pod copies, must equal `labelid_arrays.npz` `new_*` bit for bit; that array was computed from the local copies). Any content
  difference that reaches a label turns it RED.
