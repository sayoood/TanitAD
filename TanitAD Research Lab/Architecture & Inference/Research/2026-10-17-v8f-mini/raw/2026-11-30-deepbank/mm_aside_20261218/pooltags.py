"""pooltags.py -- read-only: list the kernel pool tags that hold the most memory (NtQuerySystemInformation class 22, what poolmon reads).
Writes nothing. Usage: python -I pooltags.py [top_n]"""
import ctypes, struct, sys

nt = ctypes.WinDLL("ntdll")
size = 1 << 20
while True:
    buf = ctypes.create_string_buffer(size)
    ret = ctypes.c_ulong(0)
    st = nt.NtQuerySystemInformation(22, buf, size, ctypes.byref(ret)) & 0xFFFFFFFF
    if st == 0xC0000004:
        size = max(size * 2, ret.value + 4096)
        continue
    if st != 0:
        sys.exit(f"NtQuerySystemInformation status 0x{st:08X}")
    break
raw = buf.raw
count = struct.unpack_from("<I", raw, 0)[0]
rows = []
for i in range(count):
    off = 8 + 40 * i
    tag, pa, pf, pu, na, nf, nu = struct.unpack_from("<4sII4xQIIQ", raw, off)
    rows.append((tag.decode("latin-1"), pa, pf, pu, na, nf, nu))
top = int(sys.argv[1]) if len(sys.argv) > 1 else 12
tot_n = sum(r[6] for r in rows); tot_p = sum(r[3] for r in rows)
print(f"tags {count}; nonpaged total {tot_n/2**30:.2f} GiB; paged total {tot_p/2**30:.2f} GiB")
print("NONPAGED top: tag, GiB, live allocs (allocs - frees)")
for r in sorted(rows, key=lambda r: -r[6])[:top]:
    print(f"  {r[0]!r:8} {r[6]/2**30:7.3f}  {r[4]-r[5]:>10}")
print("PAGED top: tag, GiB, live allocs")
for r in sorted(rows, key=lambda r: -r[3])[:6]:
    print(f"  {r[0]!r:8} {r[3]/2**30:7.3f}  {r[1]-r[2]:>10}")
