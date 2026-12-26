#!/bin/bash
# the two rules of sim_fan.sh: beside a training only between step 50 and 4,986, and only when that chain has the machine
H=/tmp/hact_late; rm -rf "/tmp/hact_late"; mkdir -p $H/runs2/Xq9
eval "$(grep -E '^late\(\)' /home/nvidia/hact/sim/sim_fan.sh | sed 's/^\(late.*\)$/\1/')"
t() { local want=$1; shift; late && g=late || g=ok; [ $g = $want ] && echo "PASS $* -> $g" || echo "FAIL $* -> $g, want $want"; }
t late "no training"
(exec -a "python hact2_train.py x --out $H/runs2/Xq9 " sleep 40) & sleep 0.5; m=$H/runs2/Xq9/metrics.jsonl
t late "training without a metrics file"
echo '{"step": 10, "lr": 1}' > $m; t late "step 10"; echo '{"step": 2000, "lr": 1}' > $m; t ok "step 2000"; echo '{"step": 5000, "lr": 1}' > $m; t late "step 5000"
echo '{"step": 2000, "lr": 1}' > $m; touch -d '20 minutes ago' $m; t late "no sign of life for 20 minutes"
kill %1 2>/dev/null; rm -rf "/tmp/hact_late"
H=/home/nvidia/hact; eval "$(grep -E '^held\(\)' $H/sim/sim_fan.sh)"; held && echo "FAIL held" || echo "PASS the waiting chain does not hold the machine"; late && echo "FAIL now" || echo "PASS now, beside Tf0"
C=$(for q in $(pgrep -f "^bash /home/nvidia/hact/chain_(h2i|sim).sh"); do pgrep -P $q -f run_h2.sh; done | head -n 1); echo "borrows from process $C: $(tr '\0' ' ' < /proc/$C/cmdline)"
