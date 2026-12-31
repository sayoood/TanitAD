p="C:/Users/Admin/e3video_work/v2/code/dump_heads_r9.py"
s=open(p,encoding="utf-8").read()
a="    # (2) every other tensor under out['perception']"
b='''    # (1b) v2 (PI remark 4): the BANDED 10 cm / 0.25 m / 0.5 m head. E3 emits perception["map_banded"] = {"logits": [near, mid, far] [B,10,h,w], "unobs": [..] [B,h,w] bool}
    #      (map_head_hires.py:1009); map_hires_logits is None BY DESIGN. Saved fp16 so tanitad.eval.map_planes.planes_from_banded can rebuild the planes.
    mb = perc.get("map_banded")
    if isinstance(mb, dict):
        for bi, (lg_b, un_b) in enumerate(zip(mb["logits"], mb["unobs"])):
            rec[f"mapbanded_logits_{bi}"] = lg_b[row].detach().half().cpu().numpy()
            rec[f"mapbanded_unobs_{bi}"] = un_b[row].detach().cpu().numpy().astype(bool)
        KEYS["captured"]["perception.map_banded"] = [list(x[row].shape) for x in mb["logits"]]
'''
assert a in s; s=s.replace(a,b+a,1); open(p,"w",encoding="utf-8").write(s); print("ok")
