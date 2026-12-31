#!/bin/bash
# t_drive.sh SCRIPT RCLONE: the chain's fetch step with the real rclone and a folder standing in for the Drive; every way it can go
D=$(mktemp -d /home/nvidia/hact/sim/t_drive.XXXX); S=$D; cd $D; mkdir -p front run drive/front; cp $2 rclone; say() { echo "$*"; }
echo 'import sys; n=sys.argv[5]; open(f"front/{n}.tar","w").write("from-hf"); open(f"front/{n}.json","w").write("{}"); print("HF", n)' > sim_cut.py
eval "$(sed -n '/^fetch() {/,/2>&1; }$/p' $1)"; type fetch > /dev/null || { echo "no fetch"; exit 1; }
mk() { head -c 300000 /dev/urandom > drive/front/$1.tar; echo "{\"sha256\": \"$(sha256sum drive/front/$1.tar | cut -c1-64)\"}" > drive/front/$1.json; }
src() { cmp -s front/$1.tar drive/front/$1.tar && echo drive || cat front/$1.tar; }
bad=0; want() { local t0=$(date +%s) o; o=$(fetch $1 p h 1); local g=$(src $1) n=$(ls front/*.d 2>/dev/null | wc -l); echo "$2: got $g, $(( $(date +%s)-t0 )) s, left over $n, said '$o'"; [ "$g" = "$3" ] && [ $n = 0 ] || bad=1; }
mk a; mk b; mk c; mk e; want a "no settings file" from-hf
printf '[sim]\ntype = drive\nscope = drive.readonly\nroot_folder_id = xyz\n' > rclone.conf; want b "settings file without a sign-in yet" from-hf
printf '[sim]\ntype = alias\nremote = %s/drive\n' $D > rclone.conf; want c "on the Drive" drive
want d "not on the Drive" from-hf
echo '{"sha256": "0000"}' > drive/front/e.json; want e "damaged copy on the Drive" from-hf
mk f; mv drive/front/f.tar drive/f.tar; want f "small file there before the big one" from-hf
cd /; rm -r -- "${D:?}"; [ $bad = 0 ] && echo T_DRIVE_PASS || echo T_DRIVE_FAIL
