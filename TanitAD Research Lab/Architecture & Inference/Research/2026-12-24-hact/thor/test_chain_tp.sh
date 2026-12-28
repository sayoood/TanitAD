#!/bin/bash
# test_chain_tp.sh FOLDER : chain_tp.sh's own lines for waiting, giving way and restarting, run with stand-ins on made-up files. Nothing real is started.
C=$(cd "$(dirname "$0")" && pwd)/chain_tp.sh; D=$1; mkdir -p $D; OK=0; ALL=0
eval "$(grep '^say()\|^asks()\|^turn()\|^guard()' $C)"; die() { say "ZZTP_FAIL $*"; exit 1; }
check() { ALL=$((ALL+1)); if grep -q -- "$2" <<< "$3"; then OK=$((OK+1)); echo "ok   $1"; else echo "FAIL $1: $(tail -n 3 <<< "$3" | cut -c1-200)"; fi; }
WAIT=$(sed -n '/^until grep -qs/,/the test record/p' $C)
waits() { ( K=$D/a; Q=$D/a; C12=abc; mkdir -p $K; printf '%s\n' "$1" > $K/make.out; rm -f $Q/G-SUITE_abc.json; [ -n "$2" ] && printf '{\n "status": "%s"\n}' "$2" > $Q/G-SUITE_abc.json; RUN=$3; NAP=0; N_=0; pgrep() { [ -n "$RUN" ]; }; sleep() { N_=$((N_+1)); [ $N_ -ge 3 ] && { echo STILL_WAITING; exit 0; }; }; eval "$WAIT"; echo GOES ) 2>&1; }
check "all there: goes" GOES "$(waits ZZFREEMAKE_DONE PASS '')"; check "the arms before still run: waits" STILL_WAITING "$(waits ZZFREEMAKE_DONE PASS y)"; check "plans not made yet: waits" STILL_WAITING "$(waits ZZFREEMAKE_PLANS PASS '')"
check "no test record yet: waits" STILL_WAITING "$(waits ZZFREEMAKE_DONE '' '')"; check "the plans failed" 'ZZTP_FAIL the plans' "$(waits 'x ZZFREEMAKE_FAIL join' PASS '')"; check "the tests failed" 'ZZTP_FAIL the test record' "$(waits ZZFREEMAKE_DONE FAIL '')"
check "the real process list is asked for the right name" '^1$' "$(command pgrep -fc '^bash ([^ ]*/)?chain_own3.sh')"
LOOP=$(sed -n '/^  \[ -s \$f \] || die "gate refused/,/ZZTP_TRAINED/p' $C | sed '$ s/; fi$//')
trains() { ( R=$D/f/$RANDOM; N=Tp0; mkdir -p $R/$N; TF=$R/$N/train.log; YT=$D/f/noyield; f=$R/pass; echo x > $f; AF=y; S=z; Q=$R; STEP=$1; K_=$R.k; TURN=0; PY=stub; stub() { local k; echo x >> $K_; k=$(wc -l < $K_); echo "call $k"; eval "$STEP"; }; lock() { :; }; free_() { :; }; sleep() { :; }; guard() { :; }; turn() { echo TURN; }; eval "$LOOP" ); echo "rc_of_block $?"; }
count() { grep -c ZZTP_AGAIN <<< "$1"; }
r=$(trains '[ $k -lt 3 ] && return 1; touch $R/$N/final.pt' 2>&1); check "stops twice, then ends: trained" ZZTP_TRAINED "$r"; check "... after 2 restarts" '^2$' "$(count "$r")"
r=$(trains 'return 1' 2>&1); check "always stops: gives up at the sixth stop" 'ZZTP_FAIL training stopped a sixth time' "$r"; check "... after 5 restarts" '^5$' "$(count "$r")"
r=$(trains 'echo ZZREFUSE_free: gone; return 1' 2>&1); check "a refusal is not restarted" 'ZZTP_FAIL training refused' "$r"; check "... no restart" '^0$' "$(count "$r")"
r=$(trains 'return 5' 2>&1); check "the gate turns the argv away: no restart" 'ZZTP_FAIL training refused' "$r"; r=$(trains 'echo ZZHACT_NONFINITE step 7; return 1' 2>&1); check "a number that is not one: no restart" 'ZZTP_FAIL training refused' "$r"
r=$(trains '[ $k = 1 ] && return 7; touch $R/$N/final.pt' 2>&1); check "a pause that was asked for goes on" ZZTP_TRAINED "$r"; check "... lets the other go first" '^TURN$' "$r"; check "... and is not counted" '^0$' "$(count "$r")"
WO=$D/want; YT=$D/yield; rm -f $WO $YT
if asks; then r=yes; else r=no; fi; check "nobody asks" no "$r"; command sleep 30 & P=$!; echo "$P 0 x" > $WO; if asks; then r=yes; else r=no; fi; check "a living process asks" yes "$r"
early=$( ( SINCE=$SECONDS; n=0; sleep() { n=$((n+1)); [ $n -gt 3 ] && exit 0; }; guard $P ) ; [ -e $YT ] && echo paused || echo runs); check "not in the first half hour" runs "$early"
late=$( ( SINCE=$((SECONDS-1900)); n=0; sleep() { n=$((n+1)); [ $n -gt 3 ] && exit 0; }; guard $P ) ; [ -e $YT ] && echo paused || echo runs); check "after half an hour: pauses" paused "$late"
kill $P; wait $P 2>/dev/null; if asks; then r=yes; else r=no; fi; check "its writer is gone: counts for nothing" no "$r"
find $D -type f -delete; find $D -depth -type d -delete
echo "ZZBLOCKTEST $OK of $ALL checks ok"
