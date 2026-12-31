import json
d = json.load(open("F:/TanitAD-scratch/bevtrial/batt/refcv8_eval_remap_devbox.json"))
json.dump({k: ("F:/TanitAD-scratch/bevtrial/a1/" + v.split("/")[-1] if "/labels/a1/" in v else v.replace("/home/nvidia", "C:/Users/Admin/l6smoke/kit")) for k, v in d.items()}, open("F:/TanitAD-scratch/bevtrial/batt_loc/refcv8_eval_remap_devbox.json", "w"), indent=1)
