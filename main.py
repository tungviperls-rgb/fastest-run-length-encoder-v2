"""Fastest run-length encoder.

Reads the single file in the input directory (one line of lowercase
letters) and writes its run-length encoding to the output directory:
every maximal run becomes the letter followed by its decimal length,
e.g. aaabbc -> a3b2c1.

Method: whole-array SWAR with Python big integers.  The input bytes are
loaded as one little-endian integer, so each byte is a lane and a shift
by 8 moves every lane by one position.  From that we build, with a
handful of C-speed bigint operations per run-length threshold:

  G  -- high bit of lane i set iff data[i] == data[i+1]  (run continues)
  S  -- high bit of lane i set iff i starts a run
  SG -- S & G iterated: high bit set iff a run starting at i has
        length at least j, for j = 2, 3, ...

Summing the SG masks for j = 1..cap and shifting right by 7 gives a
byte array whose byte at each run start is min(run length, cap) and 0
elsewhere.  A short sample chunk estimates how many runs exceed each
cap, so the loop stops early and the few longer runs are patched in
directly with their exact decimal length.  Finally the run-start
letters and the length codes are interleaved into a 2n bytearray and a
single translate() deletes the zero padding and maps codes to digits.
"""

import os

# Translate table for the interleaved array: length codes 1..9 become
# the digit characters '1'..'9', code 10 (a run of exactly 10, whose
# ones digit is stored as code 32 in the next slot) becomes '1', code
# 32 becomes '0', letters and patched digit characters pass through,
# and zero padding bytes are deleted.
TABLE = bytes(
    48 + i if 1 <= i <= 9 else 49 if i == 10 else 48 if i == 32 else i
    for i in range(256)
)


def _masks(data):
    """Return (X, G, S) big-int masks for data, as described above."""
    n = len(data)
    x = int.from_bytes(data, "little")
    ones = int.from_bytes(b"\x01" * n, "little")
    highs = ones << 7
    low7 = highs - ones
    d = x ^ (x >> 8)  # lane i: data[i] ^ data[i+1]; last lane nonzero
    # Exact SWAR nonzero-byte test for lowercase input: both letters
    # are 011xxxxx, so a d lane is 0 or at most 0x1f (the last lane is
    # the final letter itself, at most 0x7a).  Adding low7 therefore
    # sets the lane's high bit iff the lane is nonzero, and no lane
    # sum reaches 0x100, so nothing carries between lanes.
    nonzero = (d + low7) & highs
    g = highs ^ nonzero  # lane i high bit iff data[i] == data[i+1]
    s = highs - (g << 8)  # lane i high bit iff i starts a run
    return x, g, s


def _choose_cap(data):
    """Pick the run-length cap from a 4 KiB sample chunk.

    Iterating the bigint masks up to cap costs roughly 1 ns per input
    byte per step; patching one over-cap run costs roughly 1 us.  The
    sample estimates how many runs exceed each candidate cap.
    """
    n = len(data)
    if n <= 32768:
        return 10
    chunk = data[n // 2:n // 2 + 4096]
    m = len(chunk)
    _, g, s = _masks(chunk)
    counts = {}
    for j in range(2, 12):
        if j > 2:
            g = g & (g >> 8)
        sg = s & g
        counts[j] = sg.bit_count()
        if not sg:
            for k in range(j + 1, 12):
                counts[k] = 0
            break
    max_run = 10
    for j in range(2, 12):
        if counts[j] == 0:
            max_run = j - 1
            break
    return min(
        range(1, 11),
        key=lambda c: min(c, max_run) * n // 1000 + counts[c + 1] * n // m,
    )


def encode(data):
    n = len(data)
    if data == data[:1] * n:  # one single run
        return data[:1] + str(n).encode()
    x, g, s = _masks(data)
    if not g:  # no equal neighbours: every run has length 1
        out = bytearray(2 * n)
        out[::2] = data
        out[1::2] = b"1" * n
        return bytes(out)
    cap = _choose_cap(data)
    letters = x & ((s >> 7) * 255)  # run-start letters, 0 elsewhere
    total = s  # sum of SG masks for j = 1..cap
    ones_digit = 0
    patch = 0
    for j in range(2, 12):
        if j > 2:
            g = g & (g >> 8)  # now: run of length >= j starts at lane i
        sg = s & g
        if not sg:
            break
        if j > cap:
            patch = sg  # runs longer than cap: patch exact lengths below
            break
        total += sg
        if j == 10:
            # Runs of length >= 10 get code 10 ('1') at the start slot
            # and code 32 ('0') in the next slot; runs of length >= 11
            # are patched over both slots in the next iteration.
            ones_digit = sg << 6
    codes = total >> 7  # byte at run start: min(run length, cap)
    if ones_digit:
        codes |= ones_digit
    code_bytes = codes.to_bytes(n, "little")
    if patch:
        patched = bytearray(code_bytes)
        mask_bytes = patch.to_bytes(n, "little")
        start_bytes = s.to_bytes(n, "little")
        pos = mask_bytes.find(b"\x80")
        while pos != -1:
            nxt = start_bytes.find(b"\x80", pos + 1)
            length = (nxt if nxt != -1 else n) - pos
            digits = str(length).encode()
            patched[pos:pos + len(digits)] = digits
            pos = mask_bytes.find(b"\x80", pos + 1)
        code_bytes = bytes(patched)
    out = bytearray(2 * n)
    out[::2] = letters.to_bytes(n, "little")
    out[1::2] = code_bytes
    return out.translate(TABLE, delete=b"\x00")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read().rstrip(b"\r\n")
    result = encode(data)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(out_dir, out_name), "wb") as fh:
        fh.write(result)


if __name__ == "__main__":
    main()
