#!/bin/bash
# test_chain_blocks.sh FOLDER : the chain's own lines for waiting, choosing the mix by the step time, and restarting the training, run with stand-ins on made-up files. Nothing real is started.
C=$(cd "$(dirname "$0")" && pwd)/chain_six.sh; D=$1; mkdir -p $D; OK=0; ALL=0
block() { sed -n "/$1/,/$2/p" $C; }
eval "$(grep '^say()\|^die()\|^real_fail()\|^step_s()\|^slow()' $C)"
PY=/home/nvidia/venvs/tanitad-train/bin/python; SLOW=14.0
check() { ALL=$((ALL+1)); if grep -q -- "$2" <<< "$3"; then OK=$((OK+1)); echo "ok   $1"; else echo "FAIL $1: $(tail -n 3 <<< "$3" | cut -c1-200)"; fi; }

# ---------------- a) the wait
WAIT=$(block '^# a) wait' 'ZZSIX_WAITED')
waits() { # waits <own line> <rest line> <names of processes that run> : the wait block on made-up logs
  ( H=$D/a; O=$D/a/open; mkdir -p $O; printf '%s\n' "$1" > $H/chain_own.out; printf '%s\n' "$2" > $O/around_rest.out; printf '%s\n' "ZZOPEN_FAIL cam_044 preparing" > $O/chain.out; RUN=" $3 "; NAP=0; N_=0
    alive() { [[ $RUN == *" $1 "* ]]; }; sleep() { N_=$((N_+1)); [ $N_ -ge 3 ] && { echo STILL_WAITING; exit 0; }; }
    eval "$WAIT" ) 2>&1; }
check "both ended (a failed step of the main download does not count)" ZZSIX_WAITED "$(waits ZZOWN_DONE ZZREST_DONE '')"
check "a failed arm before, its process gone" ZZSIX_WAITED "$(waits 'ZZOWN_FAIL training' ZZREST_DONE '')"
check "a failed step before, its process still there: waits" STILL_WAITING "$(waits 'ZZOWN_FAIL training' ZZREST_DONE 'chain_own3.sh')"
check "the arm before gone without a word" 'ZZSIX_FAIL chain_own3' "$(waits 'ZZOWN_START' ZZREST_DONE '')"
check "a failure of the side pictures" 'ZZSIX_FAIL side pictures' "$(waits ZZOWN_DONE 'ZZREST_FAIL 2 archives' '')"
check "a second start that was turned away is no failure" ZZSIX_WAITED "$(waits ZZOWN_DONE $'ZZREST_FAIL another one runs\nZZREST_DONE' '')"
check "side pictures still coming: waits" STILL_WAITING "$(waits ZZOWN_DONE ZZREST_START 'around_rest.sh')"
check "side pictures gone without their end" 'ZZSIX_FAIL around_rest' "$(waits ZZOWN_DONE ZZREST_START '')"

# ---------------- b) the archives: whole, complete, and what a missing picture says
ARCH=$(block '^archives() {' '^}')
arch() { # arch <missing> <broken> <recordings in the archive, comma separated>
  ( A=$D/b/a; W2=$D/b; rm -f $A/*; mkdir -p $A; $PY - "$A" "$W2" "$1" "$2" "$3" <<'PY2'
import json, sys
import numpy as np
A, W, m, b, r = sys.argv[1:]
open(A + "/cam_0.tar", "wb").write(b"x" * 9); json.dump({"recordings": r.split(","), "bytes": 9, "broken": int(b), "wanted_but_missing": {"r1": int(m)} if int(m) else {}}, open(A + "/cam_0.json", "w"))
for s in ("train", "x", "d", "r1s0"): np.savez(W + "/pack2_%s.npz" % s, log=np.array(["r1", "r2"]))
PY2
    eval "$ARCH"; archives; echo "rc $?" ) 2>&1; }
check "whole and complete" 'rc 0' "$(arch 0 0 r1,r2)"; check "a picture missing" 'lacks 1 wanted' "$(arch 1 0 r1,r2)"; check "... stops" 'rc 1' "$(arch 1 0 r1,r2)"
check "a picture broken in the source itself is no stop" 'rc 0' "$(arch 1 1 r1,r2)"; check "a recording in no archive" '1 of 2 recordings' "$(arch 0 0 r1)"

# ---------------- e) which mix, by the step time the check measured
PICK=$(block '^  prof=h2-\$N; f=' 'ZZSIX_PASS')
rec() { echo "{\"checks\":{\"G-LIVE\":{\"details\":{\"s_per_step\":$2}}}}" > $1; }
picks() { # picks <s/step full> <verdict full> <s/step short> [short pass already there]
  ( Q=$D/e/$RANDOM; mkdir -p $Q; C12=abc; N=Vf0; S1=$1 V1=$2 S2=$3; AF=$Q/argv; T=; [ -n "$4" ] && rec $Q/PASS_abc_h2-Vf0-short.json $S2
    gate() { echo "GATE $1 $2"; if [ $1 = h2-Vf0 ]; then rec $Q/${V1}_abc_$1.json $S1; else rec $Q/PASS_abc_$1.json $S2; fi; echo "log of $1" > $Q/gate_$1.log; }
    argv_of() { echo "ARGV around $1 -> ${2##*/}"; }; argv_check() { echo same; }
    eval "$PICK"; echo "CHOSEN $prof ${AF##*/}" ) 2>&1; }
r=$(picks 12.0 PASS 9); check "12 s: the card's first mix" 'CHOSEN h2-Vf0 ' "$r"; check "12 s: the short mix is not checked" '^0$' "$(grep -c short <<< "$r")"
r=$(picks 14.0 PASS 9); check "14.0 s is not over 14.0" 'CHOSEN h2-Vf0 ' "$r"
r=$(picks 14.1 PASS 11); check "14.1 s: the other mix although the first check passed" 'CHOSEN h2-Vf0-short argv_h2-Vf0-short.json' "$r"; check "14.1 s: with --around 0.55" 'ARGV around 0.55' "$r"; check "14.1 s: said in the log" 'ZZSIX_SHORT' "$r"
r=$(picks 30.0 FAIL 11); check "too slow to pass at all: the other mix" 'CHOSEN h2-Vf0-short' "$r"
r=$(picks 12.0 FAIL 9); check "refused for another reason: stops" 'ZZSIX_FAIL gate refused h2-Vf0:' "$r"
r=$(picks 15.0 PASS 11 yes); check "a pass file of the short mix is used, no first check" 'CHOSEN h2-Vf0-short' "$r"; check "... and no gate runs" '^0$' "$(grep -c '^GATE' <<< "$r")"

# ---------------- f) restarts
LOOP=$(block '^  mkdir -p \$R\/\$N; again=0' 'ZZSIX_TRAINED')
trains() { # trains <script of one exec: sets rc by the number of the call, $k>
  ( R=$D/f/$RANDOM; N=Vf0; TF=$R/$N/train.log; YF=$D/f/noyield; f=x; AF=y; S=z; PAUSE=0; STEP=$1; K_=$R.k
    PY=stub; stub() { local k; echo x >> $K_; k=$(wc -l < $K_); echo "call $k"; eval "$STEP"; }
    lock() { :; }; free_() { :; }; sleep() { :; }
    eval "$LOOP"; : ); r_=$?; echo "rc_of_block $r_"; }
count() { grep -c ZZSIX_AGAIN <<< "$1"; }
r=$(trains '[ $k -lt 3 ] && return 1; touch $R/$N/final.pt'); check "stops twice, then ends: trained" ZZSIX_TRAINED "$r"; check "... after 2 restarts" '^2$' "$(count "$r")"
r=$(trains 'return 1'); check "always stops: gives up at the sixth stop" 'ZZSIX_FAIL training stopped a sixth time' "$r"; check "... after 5 restarts" '^5$' "$(count "$r")"
r=$(trains 'echo ZZREFUSE_around: gone; return 1'); check "a refusal is not restarted" 'ZZSIX_FAIL training refused' "$r"; check "... no restart" '^0$' "$(count "$r")"
r=$(trains 'return 5'); check "the gate turns the argv away (rc 5): no restart" 'ZZSIX_FAIL training refused' "$r"
r=$(trains 'echo ZZHACT_NONFINITE step 7; return 1'); check "a number that is not one: no restart" 'ZZSIX_FAIL training refused' "$r"
r=$(trains '[ $k = 1 ] && return 7; touch $R/$N/final.pt'); check "a pause that was asked for goes on" ZZSIX_TRAINED "$r"; check "... and is not counted" '^0$' "$(count "$r")"

find $D -type f -delete; find $D -depth -type d -delete
echo "ZZBLOCKTEST $OK of $ALL checks ok"
