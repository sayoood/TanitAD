# G0-MC (rebuilt metric cache vs banked navtest cache)
verdict: **PASS**
- (a) cache fields: 20/20 tokens pass (tol 1e-09); all fields bit-identical on 20/20
- (b) trk_dump_c1 UNCHANGED on rebuilt entries vs F:/vdactrk_trk_c1: bit-identical 20/20; marker `n=20 d0_table_mismatch=0 wall=0s`; pass=True
- (d) tracked sub-scores on rebuilt cache vs banked table: max |diff| 0.0, label errors 0; pass=True
- (c1) swapped scene: 19/19 pairs fail (a) as required: True
- (c3) tamper arm (ego tire steering angle +1e-6 rad on a rebuilt entry): 3/3 fail (a) as required: True; fields [['ego_state'], ['ego_state'], ['ego_state']]
- (c2, informational) num_history 3 vs 4 cache == banked on 3/3 tokens: an INSENSITIVE arm (history length does not enter the cache), not a gate arm
