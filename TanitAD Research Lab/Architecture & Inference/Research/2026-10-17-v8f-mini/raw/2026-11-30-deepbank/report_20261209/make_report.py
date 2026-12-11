"""make_report.py (MM, 2026-12-08): fill template.html from report_data.json -> index.html.
Every headline number is computed here from the data file, never typed by hand."""
import json, os, subprocess

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
d = json.load(open(HERE + "/report_data.json"))
t = open(HERE + "/template.html", encoding="utf-8").read()


def sg(x, n=2):
    return ("−" if x < 0 else "+") + f"{abs(x):.{n}f}"


A = d["along"]
S6 = A["S"]["T6"]
T9 = A["D"]["T9 DAgger dose p 0.5 (D1)"]
c = d["curves"]["arms"]
def l10(k):
    a = c["L2B_s%d" % k]["fde"][-10:]
    b = c["T6_s%d" % k]["fde"][-10:]
    return sum(x - y for x, y in zip(a, b)) / len(a)
now = subprocess.run(["date", "-u", "+%Y-%m-%d %H:%MZ"], capture_output=True, text=True, encoding="utf-8").stdout.strip()
rep = {
    "__NOW__": now,
    "__S_T6__": f"{S6['S']:.2f}", "__S_T6_CI__": f"[{S6['ci95'][0]:.2f}, {S6['ci95'][1]:.2f}]",
    "__D_T9__": sg(T9["D"]).replace("+", ""), "__D_T9_CI__": f"[{sg(T9['lo'])}, {sg(T9['hi'])}] m",
    "__BETA__": f"{A['beta']['T6']:.2f}",
    "__F__": f"{A['F_m']:.3f}",
    "__BP__": f"{d['priorsplit']['beta_plan']['value']:.3f}", "__BQ__": f"{d['priorsplit']['beta_prior']['value']:.3f}",
    "__G__": f"{d['priorsplit']['G']['value']:.4f} [{d['priorsplit']['G']['ci95'][0]:.4f}, {d['priorsplit']['G']['ci95'][1]:.4f}]",
    "__SCENE__": "ΔR² {:.3f}, CI [{:.3f}, {:.3f}]".format(d["attr"]["added_alone"]["scene"]["dR2_mean"], *d["attr"]["added_alone"]["scene"]["ci95"]),
    "__FDE0__": sg(l10(0), 3) + " m", "__FDE1__": sg(l10(1), 3) + " m",
    "__D_L2B__": sg(A["D"]["L2B along head on h (B-h)"]["D"], 3).replace("+", ""),
    "__D_L2B_CI__": "[{}, {}] m".format(sg(A["D"]["L2B along head on h (B-h)"]["lo"], 3), sg(A["D"]["L2B along head on h (B-h)"]["hi"], 3)),
    "__RATIO__": "{:.1f}".format(100 * d["dvhat"]["ratio_s0"]["abs_p50_dvhat_over_abs_p50_gap"]),
    "__DVH__": "{:.3f}".format(d["dvhat"]["dvhat_L2B_s0"]["abs_p50"]), "__GAP__": "{:.2f}".format(d["dvhat"]["gap_L2B_s0"]["abs_p50"]),
}
for k, v in rep.items():
    assert k in t, k
    t = t.replace(k, v)
assert t.count("__DATA__") == 1
t = t.replace("__DATA__", json.dumps(d, separators=(",", ":")).replace("</", "<\\/"))
assert "__" not in t.split("<script>")[0].replace("__pycache__", ""), "unfilled placeholder"
open(HERE + "/index.html", "w", encoding="utf-8").write(t)
print("wrote", HERE + "/index.html", len(t), "bytes;", ascii({k: rep[k] for k in ["__S_T6__", "__D_T9__", "__BETA__", "__D_L2B__", "__FDE0__", "__FDE1__"]}))
