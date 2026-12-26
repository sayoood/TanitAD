"""edit_mm1.py (MM) -- M72 survived: no test saw the BS4 - BS reads lose their block-check gate. One test over every such read in the beside block."""
p = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs4r/test_bs4_read.py"
s = open(p, encoding="utf-8", newline="").read(); nl = "\r\n" if "\r\n" in s else "\n"
a = "def test_bs_block_manifest_real_check_prints_EQUAL():"
assert s.count(a) == 1
t = '''def test_mm_every_read_of_the_bs_files_is_gated_by_the_block_check():                  # M72
    src = [ln.strip() for ln in open(R.__file__, encoding="utf-8").read().splitlines()]
    reads = [ln for ln in src if 'blk("BS", k)' in ln]
    assert len(reads) >= 2, reads
    for ln in reads:
        assert "if bs_ok else no_bs" in ln, "a read of the B-s files runs without the block check: " + ln
    i = src.index("bs_ok = bs_block_equal()")
    assert all(src.index(ln) > i for ln in reads), "a read of the B-s files comes before the block check"


'''
open(p, "w", encoding="utf-8", newline="").write(s.replace(a, t.replace("\n", nl) + a))
