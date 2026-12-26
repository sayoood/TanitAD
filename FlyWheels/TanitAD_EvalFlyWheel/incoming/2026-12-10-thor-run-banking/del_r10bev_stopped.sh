#!/bin/bash
# MM 2026-12-10: delete the 7 checkpoint files of the stopped R10-BEV run on Thor, each only if its sha256 still equals the value HF holds
# (Sayood/tanitad-nt-thor-runs, LFS sha256 verified 2026-12-10). PI 2026-12-07 Thor rule: delete only banked runs. Small files stay.
set -u
L=/home/nvidia/r8ns/nt/DELETIONS_MM_2026-12-08.log
n=$(ps -eo args | grep -cE "runs_stopped/nt-r10bev-[s]0")
echo "users $n"; [ "$n" = 0 ] || exit 3
chk() { nice -n 19 ionice -c3 sha256sum "$1" | cut -c1-64; }
log() { echo "$(date -u +%FT%TZ) Thor deletion: $1 $2 bytes (stopped R10-BEV run; banked on HF Sayood/tanitad-nt-thor-runs:runs_stopped/nt-r10bev-s0/, LFS sha256 = Thor sha256 at delete; PI 12-07 delete only banked runs)" >> $L; echo "DELETED $1"; }

[ "$(chk /home/nvidia/r8ns/nt/runs_stopped/nt-r10bev-s0/ckpt_ema_15000.pt)" = acba3c0af464236cd1a4519210c7b5f6d9064629dbca8dcf738ad0241a831b36 ] && rm -f -- /home/nvidia/r8ns/nt/runs_stopped/nt-r10bev-s0/ckpt_ema_15000.pt && log /home/nvidia/r8ns/nt/runs_stopped/nt-r10bev-s0/ckpt_ema_15000.pt 403428745
[ "$(chk /home/nvidia/r8ns/nt/runs_stopped/nt-r10bev-s0/ckpt_ema_15598.pt)" = 9f005b6bf3cccc712847b033840c20393a229b208c95f61595dcbaa762d24ef5 ] && rm -f -- /home/nvidia/r8ns/nt/runs_stopped/nt-r10bev-s0/ckpt_ema_15598.pt && log /home/nvidia/r8ns/nt/runs_stopped/nt-r10bev-s0/ckpt_ema_15598.pt 403428745
[ "$(chk /home/nvidia/r8ns/nt/runs_stopped/nt-r10bev-s0/ckpt_ema_18717.pt)" = 5668e8dec5530d7dea16f191d72bce277e14b5cbc3d7fe11527f1cc9dadc2076 ] && rm -f -- /home/nvidia/r8ns/nt/runs_stopped/nt-r10bev-s0/ckpt_ema_18717.pt && log /home/nvidia/r8ns/nt/runs_stopped/nt-r10bev-s0/ckpt_ema_18717.pt 403428745
[ "$(chk /home/nvidia/r8ns/nt/runs_stopped/nt-r10bev-s0/ckpt_15000.pt)" = 582a037a03d576c1d5463ef7425fc32eeb869e3b9773dd6907a8943f8f4d5e91 ] && rm -f -- /home/nvidia/r8ns/nt/runs_stopped/nt-r10bev-s0/ckpt_15000.pt && log /home/nvidia/r8ns/nt/runs_stopped/nt-r10bev-s0/ckpt_15000.pt 403473292
[ "$(chk /home/nvidia/r8ns/nt/runs_stopped/nt-r10bev-s0/ckpt_15598.pt)" = fb2033fc8a8214d2e27509bd9ac5fa6edfe4602a07d9da0f276fe6004cccca25 ] && rm -f -- /home/nvidia/r8ns/nt/runs_stopped/nt-r10bev-s0/ckpt_15598.pt && log /home/nvidia/r8ns/nt/runs_stopped/nt-r10bev-s0/ckpt_15598.pt 403473292
[ "$(chk /home/nvidia/r8ns/nt/runs_stopped/nt-r10bev-s0/ckpt_18717.pt)" = 6e02721889037426c3833f015669ebe063f35ebc614eef81244e58b72cf2bfd7 ] && rm -f -- /home/nvidia/r8ns/nt/runs_stopped/nt-r10bev-s0/ckpt_18717.pt && log /home/nvidia/r8ns/nt/runs_stopped/nt-r10bev-s0/ckpt_18717.pt 403473292
[ "$(chk /home/nvidia/r8ns/nt/runs_stopped/nt-r10bev-s0/ckpt.pt)" = f681e854db3cc170c94d0ac09b603e963a01aeb32de9e86addc0c736b465d391 ] && rm -f -- /home/nvidia/r8ns/nt/runs_stopped/nt-r10bev-s0/ckpt.pt && log /home/nvidia/r8ns/nt/runs_stopped/nt-r10bev-s0/ckpt.pt 1561604116
ls /home/nvidia/r8ns/nt/runs_stopped/nt-r10bev-s0/
df -BG / | tail -n 1
