# ADD189 amendment AM1 — range, ridge grid and the permuted control

**FROZEN 2026-12-14, before any E1 eval token existed for this card and before any INT state was extracted or read.** Parent, unedited: `PREREG_V8F_PROOF_ADD189.md` (5f039e8c…). Seen before this amendment: the CTLr (frozen encoder) reads only, `a189/out/REAL_CTLR_A189.json` and `..._WIDEALPHA.json` (T0).

1. **Primary range = 30 to 60 m.** The states of the frozen-encoder models already read the lead gap over 0 to 60 m beyond ego motion (dR² TOK 0.35 / 0.29, L1 0.41 / 0.38, L2 0.38 / 0.27, L3 0.26 / 0.25 on the two bases); at 30 to 60 m they read nothing (about 0 on the wide grid). The E1 encoder's measured token gain is at 30 to 60 m (rows 253 to 255). A contrast over 0 to 60 m would mix a range that is already solved with the one in question. Section 4's rows read the 30 to 60 m contrast; 0 to 60 m is printed beside. The card's section 1 sentence "the lead is not readable from the state" holds for the 2 s CHANGE and for 30 to 60 m, not for the near gap.
2. **Ridge grid 0.1 to 1e6** (was 0.1 to 1e3) for every read. On the short grid the reader over-fits: clip-permuted labels read −0.16 to −0.44 and the 30 to 60 m reads are strongly negative.
3. **Permuted control, one-sided.** The control guards against a leak, which shows as a POSITIVE reading. It passes when every permuted dR² is ≤ +0.02 and the permuted INT − CTLr contrast at no stage has a lower bound above 0. The two-sided form fails on CTLr itself through over-fit and would name every outcome INVALID.

Everything else stands: objects, estimator, five names, next levers, raw-token positive control.
