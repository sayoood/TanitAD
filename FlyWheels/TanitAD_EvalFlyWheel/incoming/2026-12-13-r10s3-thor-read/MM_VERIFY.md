# MM check of the S3 Thor read kit (2026-12-13, MM 4a3d05)

Run on the dev box, CPU only, in the MM's own copy (repo export of `8de223e7` plus the kit). MEASURED.

* **Unbroken kit:** 431 passed in 1155.08s (0:19:15) 1174s.
* A first run (372 errors) was invalid: the MM's copy lacked one source folder. The script now runs no break unless the unbroken kit is green.

## Deliberate breaks
Each was made in one kit script and tested with the rebuild check left out, so that the break had to be caught for what it does.

| break | result |
|---|---|
| queue: navtest read without an equality PASS | caught |
| queue: second instance allowed | caught |
| queue: sample before navtest | caught |
| lib: run-finished accepts any final step | not caught: equivalent, see below |
| lib: run-finished accepts any final step, in BOTH checks | caught |
| lib: stop step not compared to the read step | caught |
| lib: zerograd PASS not needed | caught |
| mech: repeatability check compares OWN with itself | caught |
| mech: hierarchy feed flag dropped | caught |
| mech: amendment seal not checked | caught |
| mech: oracle goal not built | caught |
| mech: shuffle without its donor | caught |

* **The one that was not caught changes nothing.** `s3_run_finished` compares `final_step` in two consecutive checks with the same refusal name. Loosening both at once is caught.

## What the MM added
`tests/test_s3_mech_meaning.py`, 9 tests. Before it, the mechanism runner was protected only by "this derived file equals a rebuild", which says that nobody edited it, not that it tests the right thing. The tests pin the sealed arms and tokens, the donor, the oracle goal, the S3 mode of rolls and reader, and that C1-THOR compares OWN with its second roll and never with itself.

## Not shown
No real roll has gone through this kit. The first real use is the read of R10-H.
