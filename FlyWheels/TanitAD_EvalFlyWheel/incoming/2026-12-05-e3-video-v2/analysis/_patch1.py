p="C:/Users/Admin/e3video_work/v2/analysis/box_nms_eval.py"
s=open(p,encoding="utf-8").read()
s=s.replace('EPS={','SCOPES={"range_all":lambda a:(-5<=a[0]<=70 and abs(a[1])<=25),"visible_front":lambda a:(0<=a[0]<=60 and abs(a[1])<=12 and a[5]<0.5)}\nSC=sys.argv[1] if len(sys.argv)>1 else "range_all"\nEPS={',1)
s=s.replace("gm=[i for i in range(len(arr)) if -5<=arr[i,0]<=70 and abs(arr[i,1])<=25]","gm=[i for i in range(len(arr)) if SCOPES[SC](arr[i])]")
s=s.replace("sel=[s for s in sel if -5<=b3[j][s,0]<=70 and abs(b3[j][s,1])<=25]","sel=[s for s in sel if SCOPES[SC](np.r_[b3[j][s,0],b3[j][s,1],0,0,0,0])]")
s=s.replace('analysis/box_nms_eval.json"','analysis/box_nms_eval_"+SC+".json"')
open(p,"w",encoding="utf-8").write(s)
