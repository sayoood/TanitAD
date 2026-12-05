import sys, os, glob, xml.etree.ElementTree as ET
def fails(d, pat="*.xml"):
    out = set()
    for f in glob.glob(os.path.join(d, pat)):
        try:
            root = ET.parse(f).getroot()
        except Exception as e:
            out.add("UNPARSEABLE " + os.path.basename(f)); continue
        for tc in root.iter("testcase"):
            if tc.find("failure") is not None or tc.find("error") is not None:
                out.add(tc.get("classname", "") + "::" + tc.get("name", ""))
    return out
new_d, base_d = sys.argv[1], sys.argv[2]
nf = fails(new_d)
files = [os.path.basename(f) for f in glob.glob(os.path.join(new_d, "*.xml"))]
bf = set()
for f in files:
    bf |= fails(base_d, f)
print("files", len(files), "fail_now", len(nf), "fail_in_suite_CAND", len(bf))
print("NEW (fail now, passed in the suite):", sorted(nf - bf))
print("FIXED (failed in the suite, pass now):", sorted(bf - nf))
