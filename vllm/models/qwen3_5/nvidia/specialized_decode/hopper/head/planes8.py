# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""The 8-bit row-scaled prefilter code of the lm_head (phase 1 of the planes head).

Per vocab row v, a power-of-2 scale s_v = 2^(e_max_v - 7) moves the row's largest magnitude into the e4m3
binade [128, 256). Each weight keeps one byte: the e4m3 of w / s_v, rounded to nearest even (normals keep 3
mantissa bits, subnormals the multiples of 2^-9; |w| / s_v < 256 never overflows e4m3's 448).
e_max_v = floor(log2(max_k |w_vk|)) (a row of zeros uses -126).

Two decodes of the same bytes, which differ only in the scale the kernel multiplies by:

- code 1: `cvt.rn.f16x2.e4m3x2` per two values gives the e4m3 value as f16; sv = s_v.
- code 2: `prmt` with sign replication (0x9180 / 0xB3A2), `<< 7` and `& 0xBF80BF80` per two values give the f16
  whose bits are s | 0 eeee mmm | 0000000, i.e. the e4m3 value times 2^-8 (subnormals included); sv = 256 s_v.

The decoded f16 values times sv are the e4m3 values times s_v, exact in bf16 (at most 4 significant bits), so
`decode_codes()` and the bound tables describe exactly what the kernel multiplies.

Chunk (kt, g): vocab rows [64 g, 64 g + 64), K [64 kt, 64 kt + 64), 4,096 bytes, stored kt-major
(`[KT, V / 64, 4096]`): row r, thread group tq (lane % 4): 16 bytes at 64 r + 16 tq, byte 4 j + b of them the
code of K 16 j + 2 tq + (0, 1, 8, 9)[b], the order of a thread's wgmma A fragment.

The bound tables (`bound_tables`, from the checkpoint's weight and the decoded values):
e [V, 16] bf16 (as int32 [V, 8]) = ||w_vb - d_vb|| per 128-wide K block, rounded up, and
acct [V] fp32 = 2 ||w_v|| + sum_b e_vb, rounded up.
"""

from dataclasses import dataclass

import torch

ROWS = 64  # vocab rows per chunk (one warpgroup's wgmma M)
STAGE_K = 64  # K per chunk (one pipeline stage)
CHUNK = ROWS * STAGE_K  # 4,096 bytes
CODES = {1: "e4m3_rne_cvt", 2: "e4m3_rne_prmt"}
SV_FACTOR = {
    1: 1.0,
    2: 256.0,
}  # sv = s_v * factor (the prmt decode is the value times 2^-8)


@dataclass
class Planes8:
    """Phase-1 code, scales and bound tables, plus the checkpoint's bf16 weight (phase 2)."""

    chunks: torch.Tensor  # uint8 [KT, V / 64, CHUNK]
    sv: (
        torch.Tensor
    )  # fp32 [V]: the scale the kernel multiplies by (s_v * SV_FACTOR[code])
    e: torch.Tensor  # int32 [V, 8]: bf16 block error norms, rounded up
    acct: torch.Tensor  # fp32 [V]
    weight: (
        torch.Tensor
    )  # bf16 [V, K]: the checkpoint's lm_head (phase 2 gathers its rows)
    code: int

    @property
    def vocab(self) -> int:
        return self.weight.shape[0]

    @property
    def hidden(self) -> int:
        return self.weight.shape[1]

    @property
    def extra_bytes(self) -> int:
        """HBM beside the bf16 weight."""
        return sum(
            t.numel() * t.element_size()
            for t in (self.chunks, self.sv, self.e, self.acct)
        )

    def with_code(self, code: int) -> "Planes8":
        """The same bytes and tables with the other decode (only sv differs)."""
        assert code in CODES, code
        sv = self.sv * (SV_FACTOR[code] / SV_FACTOR[self.code])
        return Planes8(self.chunks, sv, self.e, self.acct, self.weight, code)


def _row_exp(w: torch.Tensor) -> torch.Tensor:
    amax = w.float().abs().amax(dim=1).clamp_min(2.0**-126)
    return torch.floor(torch.log2(amax.double())).long()


def _codes_rows(w: torch.Tensor, code: int):
    """(uint8 codes [n, K], fp32 decoded values [n, K], fp32 sv [n]) of bf16 rows."""
    assert code in CODES, code
    s = torch.pow(2.0, (_row_exp(w) - 7).double()).float()
    v = w.float() / s[:, None]  # exact: bf16 values, power-of-2 scale
    assert bool((v.abs() < 256.0).all()), "row scale left the e4m3 range"
    c = v.to(torch.float8_e4m3fn)  # round to nearest even
    return c.view(torch.uint8), c.float() * s[:, None], s * SV_FACTOR[code]


def _to_chunks(codes: torch.Tensor) -> torch.Tensor:
    """uint8 [V, K] -> [KT, V / 64, 4096] in the A-fragment byte order."""
    v, k = codes.shape
    g, kt = v // ROWS, k // STAGE_K
    # K = 64 kt + 16 j + 8 k8 + 2 tq + pair -> (kt, g, r, tq, j, k8, pair); byte b = 2 k8 + pair.
    c = codes.view(g, ROWS, kt, 4, 2, 4, 2).permute(2, 0, 1, 5, 3, 4, 6)
    return c.contiguous().view(kt, g, CHUNK)


def _from_chunks(chunks: torch.Tensor) -> torch.Tensor:
    kt, g, _ = chunks.shape
    c = chunks.view(kt, g, ROWS, 4, 4, 2, 2).permute(1, 2, 0, 4, 5, 3, 6)
    return c.contiguous().view(g * ROWS, kt * STAGE_K)


def decode_codes(codes: torch.Tensor, sv: torch.Tensor, code: int) -> torch.Tensor:
    """fp32 [V, K]: what the kernel multiplies (decoded code times sv)."""
    f = codes.view(torch.float8_e4m3fn).float()
    if code == 2:
        # The prmt decode's f16: s | 0 eeee mmm | 0000000, the e4m3 value times 2^-8.
        b = codes.to(torch.int32)
        h = ((b & 0x80) << 8) | ((b & 0x7F) << 7)
        h = h - ((h >> 15) << 16)  # the int16 of the bit pattern (no wrap in the cast)
        f16 = h.to(torch.int16).view(torch.float16).float()
        assert bool((f16 * 256.0 == f).all()), (
            "prmt decode is not the e4m3 value times 2^-8"
        )
        f = f16
    return f * sv[:, None]


def _up_f32(x: torch.Tensor) -> torch.Tensor:
    """fp64 -> the smallest fp32 >= x."""
    f = x.float()
    return torch.where(
        f.double() < x, torch.nextafter(f, torch.full_like(f, float("inf"))), f
    )


def _up_bf16(x: torch.Tensor) -> torch.Tensor:
    """Non-negative fp64 -> the smallest bf16 >= x."""
    b = x.float().to(torch.bfloat16)
    bumped = (b.view(torch.int16) + 1).view(torch.bfloat16)
    return torch.where(b.double() < x, bumped, b)


BOUND_BLOCK = 128


def bound_tables(w: torch.Tensor, w8: torch.Tensor, chunk: int = 16384):
    """The planes bound's weight tables, from the bf16 weight `w` and the values phase 1 decodes (`w8`):
    e [V, 16] bf16 = ||w_vb - w8_vb|| over 128-wide K blocks (returned as int32 [V, 8]) and the accumulation
    term [V] fp32 = 2 ||w_v|| + sum_b e_vb, computed in fp64 and rounded up."""
    v, k = w.shape
    assert k % BOUND_BLOCK == 0
    nb = k // BOUND_BLOCK
    e = torch.empty((v, nb), dtype=torch.bfloat16, device=w.device)
    acct = torch.empty((v,), dtype=torch.float32, device=w.device)
    for r0 in range(0, v, chunk):
        ws = w[r0 : r0 + chunk].double()
        hs = w8[r0 : r0 + chunk].double()
        err = (ws - hs).view(ws.shape[0], nb, BOUND_BLOCK).norm(dim=-1)
        e[r0 : r0 + chunk] = _up_bf16(err)
        acct[r0 : r0 + chunk] = _up_f32(2 * ws.norm(dim=1) + err.sum(dim=1))
    return e.view(torch.int32), acct


def encode8(weight: torch.Tensor, code: int = 1, chunk: int = 16384) -> Planes8:
    v, k = weight.shape
    assert v % ROWS == 0 and k % STAGE_K == 0, weight.shape
    codes = torch.empty((v, k), dtype=torch.uint8, device=weight.device)
    sv = torch.empty((v,), dtype=torch.float32, device=weight.device)
    dec = torch.empty((v, k), dtype=torch.bfloat16, device=weight.device)
    for r0 in range(0, v, chunk):
        c, d, s = _codes_rows(weight[r0 : r0 + chunk], code)
        codes[r0 : r0 + chunk] = c
        sv[r0 : r0 + chunk] = s
        db = d.to(torch.bfloat16)
        assert bool((db.float() == d).all()), "decoded value not exact in bf16"
        dec[r0 : r0 + chunk] = db
    e, acct = bound_tables(weight, dec)
    return Planes8(_to_chunks(codes), sv, e, acct, weight, code)


def check8(weight: torch.Tensor, p: Planes8, chunk: int = 16384) -> dict:
    """Load-time check: the stored chunks against a fresh encode, the kernel's decode (as `decode_codes`)
    against the encoder's values, and the error tables against the decode."""
    codes = _from_chunks(p.chunks)
    ok_codes = ok_dec = True
    max_rel = 0.0
    for r0 in range(0, weight.shape[0], chunk):
        c, d, s = _codes_rows(weight[r0 : r0 + chunk], p.code)
        ok_codes &= bool((codes[r0 : r0 + chunk] == c).all()) and bool(
            (p.sv[r0 : r0 + chunk] == s).all()
        )
        dk = decode_codes(codes[r0 : r0 + chunk], p.sv[r0 : r0 + chunk], p.code)
        ok_dec &= bool((dk == d).all())
        w = weight[r0 : r0 + chunk].double()
        err = (w - dk.double()).view(w.shape[0], -1, 128).norm(dim=-1)
        e = p.e[r0 : r0 + chunk].view(torch.bfloat16).double()
        max_rel = max(max_rel, float((err / e.clamp_min(1e-300)).max()))
    return {
        "codes_equal": ok_codes,
        "decode_equal": ok_dec,
        "max_err_over_table": max_rel,
        "ok": ok_codes and ok_dec and max_rel <= 1.0,
    }
