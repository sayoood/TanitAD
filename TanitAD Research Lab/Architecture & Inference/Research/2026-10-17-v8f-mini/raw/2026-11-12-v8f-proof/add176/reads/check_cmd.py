r"""check_cmd.py FILE LITERAL [LITERAL ...] -- content check of a Windows .cmd file (AXC1 ship step; the AXRK4 job file was shipped with its backslash escapes read as control bytes and a sha-equality check could not see it).
Exit 0 only when every byte is printable ASCII or CR / LF (so no TAB, VT, BS, FF, NUL or any other control byte), every LF is preceded by CR (CRLF), and each LITERAL (for example D:\tanitad\rhacc10k\kit\box2_axc1_queue.py)
occurs in the bytes with its backslashes as written. Prints OK or the first offence."""
import sys
def check(data, literals):
    bad = [(i, b) for i, b in enumerate(data) if not (0x20 <= b < 0x7F or b in (0x0D, 0x0A))]
    if bad: return "CONTROL-BYTE at offset %d value 0x%02x" % bad[0]
    for i, b in enumerate(data):
        if b == 0x0A and (i == 0 or data[i - 1] != 0x0D): return "BARE-LF at offset %d" % i
        if b == 0x0D and (i + 1 >= len(data) or data[i + 1] != 0x0A): return "BARE-CR at offset %d" % i
    for l in literals:
        if l.encode("ascii") not in data: return "LITERAL-ABSENT %s" % l
    return None
if __name__ == "__main__":
    r = check(open(sys.argv[1], "rb").read(), sys.argv[2:])
    print("OK" if r is None else r); sys.exit(0 if r is None else 2)
