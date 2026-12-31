cd /home/nvidia/r8ns/nt
{ bash r10read_kit/thor_run_queue.sh --dry; bash thor_kit2/thor_xtac.sh --dry; bash thor_kit2/thor_scrrw_dump.sh --dry; } > /dev/shm/mm_dry.txt 2>&1
grep -cE "DRY_CMD" /dev/shm/mm_dry.txt
grep -oE "/(home|dev)/[A-Za-z0-9_./-]+" /dev/shm/mm_dry.txt | sed 's/[.]$//' | sort -u | while read -r p; do [ -e "$p" ] || echo "MISS $p"; done | grep -vE "/(thor_read|x2x3|r10read|runs/nt-r10bev)/" | head -70
grep -E "WOULD_REFUSE" /dev/shm/mm_dry.txt | cut -c1-150 | sort | uniq -c
rm -f /dev/shm/mm_dry.txt
