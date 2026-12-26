#!/bin/bash
# MM 2026-12-10: delete R10-SCR's 11 mid-run snapshots on Thor, each only if its sha256 still equals the value HF holds
# (Sayood/tanitad-nt-thor-runs:runs/nt-r10scr-s0/, LFS sha256 verified 2026-12-10). PI 2026-12-07 Thor rule: delete only banked runs.
# KEPT on Thor: ckpt_ema_21837.pt (the read step), ckpt.pt, model_ema.pt and every small file.
set -u
L=/home/nvidia/r8ns/nt/DELETIONS_MM_2026-12-08.log
n=$(ps -eo args | grep -cE "runs/nt-r10scr-[s]0")
echo "users $n"; [ "$n" = 0 ] || exit 3
chk() { nice -n 19 ionice -c3 sha256sum "$1" | cut -c1-64; }
log() { echo "$(date -u +%FT%TZ) Thor deletion: $1 $2 bytes (R10-SCR mid-run snapshot; banked on HF Sayood/tanitad-nt-thor-runs:runs/nt-r10scr-s0/, LFS sha256 = Thor sha256 at delete; PI 12-07 delete only banked runs)" >> $L; echo "DELETED $1"; }

[ "$(chk /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_ema_15000.pt)" = 55701b64d9938ea13c4ef44ab3c0fe1e635adcf3c926ca31f560002fd2d026cd ] && rm -f -- /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_ema_15000.pt && log /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_ema_15000.pt 403894279
[ "$(chk /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_ema_15598.pt)" = b7c5df01b70cc301f531b255b645ae6f2382b6e977b18e86d943cc16c792eeaa ] && rm -f -- /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_ema_15598.pt && log /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_ema_15598.pt 403894279
[ "$(chk /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_ema_18717.pt)" = d847f7d7616ba0fcab219a84474a251d415ca3d5dc72f4814c1e8125db2eea89 ] && rm -f -- /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_ema_18717.pt && log /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_ema_18717.pt 403894279
[ "$(chk /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_ema_20000.pt)" = f39e7ee12fc20ac48ab45313ffea9ea595853ba9e362d2ede97033e97dd69d12 ] && rm -f -- /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_ema_20000.pt && log /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_ema_20000.pt 403894279
[ "$(chk /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_ema_24956.pt)" = f9437fbb9a1061cce47ab514a126c76ddcd74db5ddf08191309d2cfe7be29c81 ] && rm -f -- /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_ema_24956.pt && log /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_ema_24956.pt 403894279
[ "$(chk /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_15000.pt)" = a91b6c13e3705d37a4e65a7d3acd35073459a1b863b6b8d6227495442485079f ] && rm -f -- /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_15000.pt && log /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_15000.pt 403939018
[ "$(chk /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_15598.pt)" = 9bda4585c9943c4d1ea664c0b4ae9493de12528d504424158a0e0b69e8814fdb ] && rm -f -- /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_15598.pt && log /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_15598.pt 403939018
[ "$(chk /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_18717.pt)" = 81b63473ba0d051102e71b2bf9c669668e85a47b28e10f9421605fda552bfc6c ] && rm -f -- /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_18717.pt && log /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_18717.pt 403939018
[ "$(chk /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_20000.pt)" = 3478c12233c8d414cca1c8bb34bbd4c3fd07e00361cfd6ae5fd173e202c2bc5f ] && rm -f -- /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_20000.pt && log /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_20000.pt 403939018
[ "$(chk /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_21837.pt)" = 892307dc4975567e1fbbe25c4574b8e670ee6c94f395b61016c3b5c992f357a3 ] && rm -f -- /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_21837.pt && log /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_21837.pt 403939018
[ "$(chk /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_24956.pt)" = 235927a10bf3a03701c218ce28c25debec45050126f546c069be1149dc064dae ] && rm -f -- /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_24956.pt && log /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/ckpt_24956.pt 403939018
ls /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/
df -BG / | tail -n 1
