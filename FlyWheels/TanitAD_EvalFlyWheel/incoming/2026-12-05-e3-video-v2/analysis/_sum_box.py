import json
for sc in ("range_all","visible_front"):
    d=json.load(open(f"C:/Users/Admin/e3video_work/v2/analysis/box_nms_eval_{sc}.json"))["per_episode"]
    print(sc)
    for e,v in d.items():
        for nm in ("raw","nms"):
            x=v[nm]; print(f" {e:11s}{nm:4s} gt={x['gt_objects']:4d} rec={x['recall_2m']:.2f} bpo={x['boxes_per_detected_object']} fp/fr={x['fp_per_frame_(no_GT_within_2m)']:.2f} cerr={x['centre_err_m_median']} yaw={x['yaw_err_deg_median']}")
