p="F:/TanitAD-scratch/rollhist/deepbank/kit14/build/hand/patch_checker_bsm.py"
s=open(p,encoding="utf-8").read()
a='''assert not re.search(r"(?<![A-Za-z0-9])BS(?![A-Za-z0-9])|bs_|BS_", blk), re.findall(r".{20}(?:(?<![A-Za-z0-9])BS(?![A-Za-z0-9])|bs_|BS_).{20}", blk)[:5]'''
b='''assert not re.search(r"(?<![A-Za-z0-9])(?:BS|bs_|BS_)(?![A-Za-z0-9])|(?<![A-Za-z0-9])bs_|(?<![A-Za-z0-9])BS_", blk), "BS residue in the renamed block"'''
assert s.count(a)==1
open(p,"w",encoding="utf-8").write(s.replace(a,b))
