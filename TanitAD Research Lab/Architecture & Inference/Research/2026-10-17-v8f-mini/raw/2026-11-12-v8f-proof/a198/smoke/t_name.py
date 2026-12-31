import sys; sys.path.insert(0,"C:/Users/Admin/v8proof_a186_drive/a198/kit")
import read_a198 as R
b={"D":-0.3,"lo":-0.5,"hi":-0.1,"d_s":[-.3,-.2,-.4]}
w={"D":0.3,"lo":0.1,"hi":0.5,"d_s":[.3,.2,.4]}
print(R.name_of("G","B",b,0.2), R.name_of("G","B",b,0.3), R.name_of("G","B",b,0.5), R.name_of("G","B",w,0.2), R.name_of("G","B",w,0.35))
