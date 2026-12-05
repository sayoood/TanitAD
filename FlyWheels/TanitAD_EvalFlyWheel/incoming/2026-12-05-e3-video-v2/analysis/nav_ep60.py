"""PI remark (12-05): at the ep60 'roundabout' the nav says FOLLOW_ROAD instead of an exit. Per window: fed nav, clip nav, r8_nav_known,
r8_nav, the model's TAKE_EXIT_R / TURN_R goal sigmoids, and the logged ego heading change over the next 4 / 8 s (poses, MEASURED)."""
import math, sys
import numpy as np, torch
sys.path.insert(0, "C:/Users/Admin/e3video_work/v2/code"); sys.path.insert(0, "C:/Users/Admin/e3video_work/work/tree/stack")
import r9v_data as D9, r8v_data as D
ci = int(sys.argv[1]) if len(sys.argv) > 1 else 60
B = D9.R9Bank(load_agents=False)
d = torch.load(B.v2ep_path(ci), map_location="cpu", weights_only=False); P = d["poses"].numpy().astype(np.float64); del d
H = np.load(f"C:/Users/Admin/e3video_work/work/heads_r9/ep{ci}/heads_ep{ci:03d}.npz")
src = open("C:/Users/Admin/e3video_work/work/vocab_v7_f086.py", encoding="utf-8").read()
import re
G = tuple(re.findall(r'"([A-Z_]+)"', src.split("TACTICAL_GOAL_TOKENS_V7: tuple[str, ...] = (", 1)[1].split("\n)", 1)[0]))
gl = 1 / (1 + np.exp(-H["out_tacv6_goal_logits"].astype(np.float64)))
lat = H["out_tacv6_lat_logits"].argmax(1)
yaw = np.unwrap(P[:, 2])
print("clip: frames", len(P), "total heading change (deg)", round(math.degrees(yaw[-1] - yaw[0]), 1), "max |dyaw| over any 8 s", round(max(abs(math.degrees(yaw[min(i + 80, len(P) - 1)] - yaw[i])) for i in range(len(P))), 1))
print("r8_nav shape", H["r8_nav"].shape, "keys with nav:", [k for k in H.files if "nav" in k])
print(" ws  t0_s  fed clip known  dyaw4s dyaw8s  TAKE_EXIT_R TURN_R TURN_L  lat  r8_nav")
for j, w in enumerate(H["ws"].astype(int)):
    r = w + D.K
    dy4 = math.degrees(yaw[min(r + 40, len(P) - 1)] - yaw[r]); dy8 = math.degrees(yaw[min(r + 80, len(P) - 1)] - yaw[r])
    g = lambda n: gl[j, G.index(n)] if n in G else float("nan")
    print(f"{w:4d} {r * 0.1:5.1f} {D.NAV_NAMES[int(H['nav_cmd_fed'][j])][:6]:>6} {D.NAV_NAMES[int(H['nav_cmd_clip'][j])][:6]:>6} {int(H['r8_nav_known'][j]):5d} {dy4:7.1f} {dy8:6.1f}  {g('TAKE_EXIT_R'):10.2f} {g('TURN_R'):6.2f} {g('TURN_L'):6.2f}  {D.LAT_NAMES[int(lat[j])][:9]:>9}  {np.round(H['r8_nav'][j].astype(float), 2).tolist()}")
