"""Local pre-build check: mirror the C++ AES helpers in Python and diff vs the eval oracle.

Parses the tables straight out of x86Semantics.cpp so a transcription typo in the
S-box or in the (Inv)ShiftRows permutations is caught before paying for a remote build.
Pure local, no Triton needed.
"""

from __future__ import annotations

import importlib.util
import random
import re
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent
CPP = EXP / "triton_src" / "src" / "libtriton" / "arch" / "x86" / "x86Semantics.cpp"

spec = importlib.util.spec_from_file_location("eval_triton_mod", EXP / "eval_triton.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

src = CPP.read_text(encoding="utf-8")


def grab_array(name: str, count: int, base: int) -> list[int]:
    m = re.search(rf"{name}\[{count}\]\s*=\s*\{{(.*?)\}};", src, re.S)
    if not m:
        raise SystemExit(f"FAIL: could not find array {name}[{count}] in {CPP.name}")
    vals = [int(t, base) for t in re.findall(r"0x[0-9a-fA-F]+" if base == 16 else r"\d+", m.group(1))]
    if len(vals) != count:
        raise SystemExit(f"FAIL: {name} parsed {len(vals)} values, expected {count}")
    return vals


sbox = grab_array("aes_sbox", 256, 16)
shift_rows = grab_array("aes_shift_rows", 16, 10)
inv_shift_rows = grab_array("aes_inv_shift_rows", 16, 10)
inv_sbox = [0] * 256
for i, v in enumerate(sbox):
    inv_sbox[v] = i

print("=" * 62)
print("TABLE CHECKS (parsed from x86Semantics.cpp)")
print("=" * 62)
fails = 0


def check(label: str, cond: bool, extra: str = "") -> None:
    global fails
    print(f"  [{'OK ' if cond else 'FAIL'}] {label}{(' -- ' + extra) if extra and not cond else ''}")
    if not cond:
        fails += 1


check("aes_sbox matches FIPS-197 S-box in eval_triton.py", bytes(sbox) == ev.SBOX)
check("derived inverse S-box matches eval INV_SBOX", bytes(inv_sbox) == ev.INV_SBOX)
check("aes_sbox is a bijection", sorted(sbox) == list(range(256)))

# ShiftRows permutation must equal eval's _shift_rows acting on byte indices.
probe = bytes(range(16))
check("aes_shift_rows == eval _shift_rows", bytes(shift_rows) == ev._shift_rows(probe),
      f"{shift_rows} vs {list(ev._shift_rows(probe))}")
check("aes_inv_shift_rows == eval _inv_shift_rows", bytes(inv_shift_rows) == ev._inv_shift_rows(probe),
      f"{inv_shift_rows} vs {list(ev._inv_shift_rows(probe))}")

print()
print("=" * 62)
print("ALGORITHM MIRROR (same structure as the C++ helpers)")
print("=" * 62)


def xtime(b: int) -> int:
    """Mirrors aesXtime_helper: (b << 1) ^ (0x1b & sign_extend(b7))."""
    return ((b << 1) & 0xFF) ^ (0x1B if (b & 0x80) else 0x00)


def gmul(b: int, coeff: int) -> int:
    """Mirrors the `mul` lambda in aesMixColumns_helper."""
    x2 = xtime(b)
    x4 = xtime(x2)
    x8 = xtime(x4)
    return {9: x8 ^ b, 11: x8 ^ x2 ^ b, 13: x8 ^ x4 ^ b, 14: x8 ^ x4 ^ x2}[coeff]


def mix_columns(st: list[int], inverse: bool) -> list[int]:
    out = [0] * 16
    for c in range(4):
        a0, a1, a2, a3 = st[4 * c : 4 * c + 4]
        if not inverse:
            m2 = [xtime(a) for a in (a0, a1, a2, a3)]
            m3 = [m2[i] ^ a for i, a in enumerate((a0, a1, a2, a3))]
            out[4 * c + 0] = m2[0] ^ m3[1] ^ a2 ^ a3
            out[4 * c + 1] = a0 ^ m2[1] ^ m3[2] ^ a3
            out[4 * c + 2] = a0 ^ a1 ^ m2[2] ^ m3[3]
            out[4 * c + 3] = m3[0] ^ a1 ^ a2 ^ m2[3]
        else:
            out[4 * c + 0] = gmul(a0, 14) ^ gmul(a1, 11) ^ gmul(a2, 13) ^ gmul(a3, 9)
            out[4 * c + 1] = gmul(a0, 9) ^ gmul(a1, 14) ^ gmul(a2, 11) ^ gmul(a3, 13)
            out[4 * c + 2] = gmul(a0, 13) ^ gmul(a1, 9) ^ gmul(a2, 14) ^ gmul(a3, 11)
            out[4 * c + 3] = gmul(a0, 11) ^ gmul(a1, 13) ^ gmul(a2, 9) ^ gmul(a3, 14)
    return out


def aes_round(state: bytes, inverse: bool, last: bool) -> bytes:
    """Mirrors aesRound_helper."""
    perm = inv_shift_rows if inverse else shift_rows
    table = inv_sbox if inverse else sbox
    st = [table[state[perm[i]]] for i in range(16)]
    if not last:
        st = mix_columns(st, inverse)
    return bytes(st)


def keygenassist(src: bytes, rcon: int) -> bytes:
    """Mirrors aesKeygenAssist_helper."""
    s1 = [sbox[src[4 + i]] for i in range(4)]
    s3 = [sbox[src[12 + i]] for i in range(4)]
    out = [0] * 16
    out[0:4] = s1
    out[4:8] = [s1[1] ^ rcon, s1[2], s1[3], s1[0]]
    out[8:12] = s3
    out[12:16] = [s3[1] ^ rcon, s3[2], s3[3], s3[0]]
    return bytes(out)


def xor16(a: bytes, b: bytes) -> bytes:
    return bytes(x ^ y for x, y in zip(a, b))


rng = random.Random(1503)
vectors = [
    (bytes.fromhex("193de3bea0f4e22b9ac68d2ae9f84808"), bytes.fromhex("a0fafe1788542cb123a339392a6c7605")),
] + [(rng.randbytes(16), rng.randbytes(16)) for _ in range(256)]

cases = [
    ("AESENC",     lambda s, k: xor16(aes_round(s, False, False), k), lambda s, k: ev.ref_aesenc(s, k)),
    ("AESENCLAST", lambda s, k: xor16(aes_round(s, False, True), k),  lambda s, k: ev.ref_aesenclast(s, k)),
    ("AESDEC",     lambda s, k: xor16(aes_round(s, True, False), k),  lambda s, k: ev.ref_aesdec(s, k)),
    ("AESDECLAST", lambda s, k: xor16(aes_round(s, True, True), k),   lambda s, k: ev.ref_aesdeclast(s, k)),
    ("AESIMC",     lambda s, k: bytes(mix_columns(list(s), True)),    lambda s, k: ev.ref_aesimc(s)),
]
for name, mine, ref in cases:
    bad = [(s, k) for s, k in vectors if mine(s, k) != ref(s, k)]
    check(f"{name} over {len(vectors)} vectors", not bad,
          f"first mismatch s={bad[0][0].hex() if bad else ''}")

bad_kg = []
for s, _ in vectors:
    for rcon in (0x00, 0x01, 0x02, 0x1B, 0x36, 0x8D, 0xFF):
        if keygenassist(s, rcon) != ev.ref_aeskeygenassist(s, rcon):
            bad_kg.append((s, rcon))
check(f"AESKEYGENASSIST over {len(vectors)} vectors x 7 rcons", not bad_kg,
      f"first mismatch rcon={hex(bad_kg[0][1]) if bad_kg else ''}")

# FIPS-197 round-1 known answer, independent of the eval oracle.
kat_state = bytes.fromhex("193de3bea0f4e22b9ac68d2ae9f84808")
kat_key = bytes.fromhex("a0fafe1788542cb123a339392a6c7605")
kat_expect = bytes.fromhex("a49c7ff2689f352b6b5bea43026a5049")
check("FIPS-197 AESENC known-answer vector", xor16(aes_round(kat_state, False, False), kat_key) == kat_expect,
      xor16(aes_round(kat_state, False, False), kat_key).hex())

# Round-trip: AESDECLAST(AESENCLAST) under matching keys is the identity on the state.
rt_bad = 0
for s, k in vectors[:64]:
    enc = xor16(aes_round(s, False, True), k)          # ShiftRows+SubBytes, then ^k
    dec = aes_round(xor16(enc, k), True, True)          # undo ^k, then InvSubBytes+InvShiftRows
    if dec != s:
        rt_bad += 1
check("enc/dec last-round round-trip is the identity", rt_bad == 0, f"{rt_bad} failures")

print()
print(f"{'ALL LOGIC CHECKS PASSED' if fails == 0 else str(fails) + ' CHECK(S) FAILED'}")
sys.exit(1 if fails else 0)
