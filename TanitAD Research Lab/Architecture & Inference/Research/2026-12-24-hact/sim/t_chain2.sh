#!/bin/bash
# t_chain2.sh SCRIPT: the scene chain with stand-ins for every step, in a folder of its own
D=$(mktemp -d /home/nvidia/hact/sim/t_chain2.XXXX); H=$D; mkdir -p $D/sim/keep $D/sim/front $D/sim/run; cd $D/sim; sed "s#^S=.*#S=$D/sim; H=$D; RND=\$1; export Q=\${2:-95}; cd \$S; mkdir -p keep run front; say() { echo \"\$(date -u +%T) \$*\"; }#; s#sleep 20#sleep 0.2#; s#sleep 5#sleep 0.2#; s#sleep 30#sleep 0.2#; s#k\*120#k*0#; s#/home/nvidia/hact/chain_h2i.sh#/no/chain#" $1 > c.sh
python3 -c "import json; json.dump([[f'pdm0_{i:03d}','p%d'%i,'h','1'] for i in range(9)] + [['pdm0_meta','p','h','1'],['pdm1_000','p','h','1']], open('sim_list.json','w'))"
printf '%s\n' 'import sys,time,os' 'n=sys.argv[5]; bad=open("BAD").read().split() if os.path.exists("BAD") else []; c=f"run/{n}.tries"; k=int(open(c).read()) if os.path.exists(c) else 0; open(c,"w").write(str(k+1))' 'time.sleep(0.3)' 'if n in bad or (n=="pdm0_004" and k==0): print("ZZSIM_FAIL",n); sys.exit(1)' 'open(f"front/{n}.tar","w").write("x"); open(f"front/{n}.json","w").write("{}")' > sim_cut.py
echo 'sleep 0.5; [ "$1" != pdm0_006 ] || [ -e FIX ]' > sim_prep.sh; echo 'sleep 0.4' > sim_fan.sh; echo 'rm -f front/$1.tar' > sim_keep.sh; touch keep/pdm0_000.done
echo "== one broken fetch, one broken archive"; timeout 60 bash c.sh 0 > o1; echo rc $?; cat o1 | cut -c1-130; ls keep front | tr '\n' ' '; echo; most=$(grep -c . o1)
echo "== again: only the missing one"; touch FIX; timeout 60 bash c.sh 0 > o2; echo rc $?; cut -c1-130 o2; ls keep | wc -l
echo "== three in a row cannot be fetched"; rm keep/*; echo "pdm0_000 pdm0_001 pdm0_002" > BAD; timeout 60 bash c.sh 0 > o3; echo rc $?; cut -c1-130 o3; sleep 1; pgrep -af "$D|c.sh 0" | grep -v pgrep | head
rm -r -- "${D:?}"; echo T_DONE
