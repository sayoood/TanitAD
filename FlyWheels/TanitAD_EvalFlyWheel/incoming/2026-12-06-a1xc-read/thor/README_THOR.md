# Thor side (MM runs; none of it uses the GPU)
Append `a1xc_items.tsv` to `/home/nvidia/r8ns/podxfer/items.tsv` (groups XCE = 4 EMA + metrics/config/summary/zerograd, XCR = 4 RAW), then start A1's own, unchanged stream script:
    cd /home/nvidia/r8ns/podxfer && nohup setsid bash xfer_stream.sh XCE > run2/XCE.stream.out 2>&1 < /dev/null &
    (when XCE.DONE exists)  nohup setsid bash xfer_stream.sh XCR > run2/XCR.stream.out 2>&1 < /dev/null &
It is `nice 19 ionice -c3 rsync --partial`, pod-side md5 of each .pt is appended to `run2/md5_pod.txt`, Thor-side to `run2/md5_thor.txt`.
Rate MEASURED from A1's S2B log (`run2/S2B.log` timestamps): one 403 MB checkpoint per ~6.2 min => XCE ~26 min, XCR ~26 min.
Uses ~1.6 GB (EMA) + 1.6 GB (RAW) of pod disk (213 GB free) and no Thor disk. Home uplink is not touched (Thor -> pod direct).
