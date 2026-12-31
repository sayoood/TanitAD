"""probe_chunk861.py -- read-only probe of NVIDIA PhysicalAI-AV chunk 861 (AM3 block_0021 BadZipFile stop).
For the camera and egomotion zips and the intrinsics parquet: size from HfFileSystem.info, first 4 bytes, and the
position of the zip end-of-central-directory signatures in the last 128 KiB. Token read in place, never printed."""
import os, sys
os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import HfFileSystem
R = "nvidia/PhysicalAI-Autonomous-Vehicles"
fs = HfFileSystem(token=open("/root/.hf_token").read().strip())
c = int(sys.argv[1]) if len(sys.argv) > 1 else 861
paths = [f"camera/camera_front_wide_120fov/camera_front_wide_120fov.chunk_{c:04d}.zip",
         f"labels/egomotion/egomotion.chunk_{c:04d}.zip",
         f"calibration/camera_intrinsics/camera_intrinsics.chunk_{c:04d}.parquet"]
for p in paths:
    full = f"datasets/{R}/{p}"
    try:
        info = fs.info(full)
        size = info.get("size")
        with fs.open(full, "rb") as f:
            head = f.read(4)
            n = min(size, 131072)
            f.seek(size - n)
            tail = f.read(n)
        eocd = tail.rfind(b"PK\x05\x06"); z64 = tail.rfind(b"PK\x06\x06")
        print(f"{p}: size {size} head {head!r} tail_len {len(tail)} eocd_at {eocd} zip64_eocd_at {z64} lfs {bool(info.get('lfs'))}")
    except Exception as e:  # noqa: BLE001
        print(f"{p}: ERROR {type(e).__name__}: {str(e)[:300]}")
print("ZZPROBE861-DONE")
