"""open_cut.py since 2026-12-28 (PI: six cameras): the same call, answered by open_cut2.py, which also keeps the pictures of the cameras beside and behind (around.json -> around/). The first version is open_cut1.py.
Since 2026-12-29: an archive whose side pictures are already there and whole (another reader fetched them) is read for the front pictures alone, so around/ is never written twice while the six-camera arm uses it."""
import json, os, sys
S = "/home/nvidia/hact/open/"; T = S + "around/" + sys.argv[5]
def whole():
    try: return os.path.getsize(T + ".tar") == json.load(open(T + ".json"))["bytes"]
    except (OSError, ValueError, KeyError): return False
more = [] if whole() else ["--around", S + "around.json", "--around-dir", S + "around"]
if __name__ == "__main__":
    if os.environ.get("CUT_SAY"): print(sys.argv[5], "front alone" if not more else "front and sides"); sys.exit(0)
    os.execv(sys.executable, [sys.executable, "-u", S + "open_cut2.py", *sys.argv[1:], *more])
