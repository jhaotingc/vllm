# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lossless 12-bit storage of the bf16 lm_head for the fused head.

Each bf16 weight keeps its sign and 7 mantissa bits verbatim (one byte) and
stores its exponent as a 4-bit offset below a base exponent shared by the 64
weights of one (vocab row, 64-wide K slice), the slice's largest exponent but
at least 15. An offset above 15 is stored as 15 and the weight's exponent is
listed beside the slice (an escape); a slice of zeros has base 15 and needs
none. Decoding restores the exact bf16 bit pattern, so the logits and every
top-k are bit-identical to the bf16 weight's (the MMA sees the same operands
in the same order).

The layout is the A-operand register fragment of an SM90 `wgmma` with
A in registers (`m64nNk16`, bf16), so a thread of the fused head reads its
weights with three 8-byte shared loads per row and stage and decodes them with
a few integer instructions per weight pair.

Chunk `(s, g)`: vocab rows `[64 g, 64 g + 64)`, K `[64 s, 64 s + 64)`;
chunks are stored stage-major (`[S, G, CHUNK_BYTES]`), so the chunks of
adjacent vocab groups at one stage are contiguous. A chunk holds:

- `[0, 6144)`: 64 rows of 96 bytes. Row `r`, thread group `t` (lane % 4):
  24 bytes at `96 r + 24 t`. Bytes `[0, 16)` are the sign-and-mantissa bytes
  of K `16 j + (2t, 2t + 1, 2t + 8, 2t + 9)` for `j = 0..3`; bytes
  `[16, 24)` the two little-endian 32-bit words of offsets for `j = 0, 1`
  and `j = 2, 3`. In such a word, nibble `p` holds the element
  `(j % 2, q)` of `_NIBBLE_SLOTS[p]`, so one mask and one multiply bring two
  offsets under the exponent field of a bf16 pair.
- `[6144, 6208)`: the base exponent of each row (at least 15).
- `[6208, CHUNK_BYTES)`: up to `MAX_ESC` escapes as 32-bit words
  `(row << 14) | (k << 8) | exponent`, ascending, padded with `0xFFFFFFFF`.
"""

from dataclasses import dataclass

import torch

ROWS = 64  # vocab rows per chunk (the wgmma M of one warpgroup)
STAGE_K = 64  # K per chunk (one pipeline stage)
ROW_BYTES = 96  # 64 weights x 12 bits
CODE_BYTES = ROWS * ROW_BYTES
BASE_OFFSET = CODE_BYTES
ESC_OFFSET = BASE_OFFSET + ROWS
MAX_ESC = 8
CHUNK_BYTES = ESC_OFFSET + 4 * MAX_ESC
ESCAPE = 15  # the largest stored offset; larger offsets are listed
MIN_BASE = 15  # keeps every decoded exponent field non-negative

# Element q of thread group t at step j sits at K 16 j + _Q_K[q] + 2 t.
_Q_K = (0, 1, 8, 9)
# Offset-word nibble p -> (j % 2, q).
_NIBBLE_SLOTS = ((0, 0), (0, 2), (1, 0), (1, 2), (0, 1), (0, 3), (1, 1), (1, 3))


@dataclass
class EncodedHead:
    """The encoded lm_head: `chunks` is uint8 `[S, G, CHUNK_BYTES]`."""

    chunks: torch.Tensor
    vocab: int
    hidden: int
    num_escapes: int
    max_chunk_escapes: int

    @property
    def nbytes(self) -> int:
        return self.chunks.numel()


def _byte_k(device) -> torch.Tensor:
    """K within a stage of byte b of a thread group's record, `[4 t, 16 b]`."""
    t = torch.arange(4).view(4, 1, 1)
    j = torch.arange(4).view(1, 4, 1)
    q = torch.tensor(_Q_K).view(1, 1, 4)
    return (16 * j + q + 2 * t).reshape(4, 16).to(device)


def _nibble_k(device) -> torch.Tensor:
    """K within a stage of nibble p of offset word w, `[4 t, 2 w, 8 p]`."""
    out = torch.empty(4, 2, 8, dtype=torch.long)
    for t in range(4):
        for w in range(2):
            for p, (jl, q) in enumerate(_NIBBLE_SLOTS):
                out[t, w, p] = 16 * (2 * w + jl) + _Q_K[q] + 2 * t
    return out.to(device)


def unsupported_reason(weight: torch.Tensor) -> str | None:
    if weight.dtype != torch.bfloat16 or weight.dim() != 2:
        return "the lm_head is not a 2-D bf16 tensor"
    vocab, hidden = weight.shape
    if vocab % (2 * ROWS) or hidden % STAGE_K:
        return f"lm_head shape {tuple(weight.shape)} is not a multiple of (128, 64)"
    return None


def _encode_rows(w: torch.Tensor, bk: torch.Tensor, nk: torch.Tensor):
    """Encode whole 64-row groups; returns (codes, bases, escape list)."""
    rows, hidden = w.shape
    groups, stages = rows // ROWS, hidden // STAGE_K
    bits = w.view(torch.int16).to(torch.int32) & 0xFFFF
    exp = (bits >> 7) & 0xFF
    sm = ((bits >> 8) & 0x80) | (bits & 0x7F)
    exp = exp.view(groups, ROWS, stages, STAGE_K)
    sm = sm.view(groups, ROWS, stages, STAGE_K)
    base = exp.amax(dim=-1).clamp_min(MIN_BASE)  # [g, r, s]
    off = base.unsqueeze(-1) - exp
    esc = off > ESCAPE
    code = off.clamp_max(ESCAPE)
    # [g, r, s, 4 t, 16] sign-and-mantissa bytes, [g, r, s, 4 t, 2 w, 8 p] codes.
    byte_part = sm[..., bk]
    nib = code[..., nk]
    nib_bytes = nib[..., 0::2] | (nib[..., 1::2] << 4)  # [g, r, s, t, w, 4]
    rec = torch.cat([byte_part, nib_bytes.flatten(-2)], dim=-1)  # [g, r, s, t, 24]
    codes = rec.permute(2, 0, 1, 3, 4).reshape(stages, groups, CODE_BYTES)
    bases = base.permute(2, 0, 1).contiguous()  # [s, g, r]
    g_i, r_i, s_i, k_i = torch.nonzero(esc, as_tuple=True)
    words = (r_i << 14) | (k_i << 8) | exp[g_i, r_i, s_i, k_i]
    return codes.to(torch.uint8), bases.to(torch.uint8), (s_i, g_i, words)


def encode(weight: torch.Tensor, group_block: int = 128) -> EncodedHead:
    """Encode a bf16 `[V, K]` lm_head. Raises ValueError if it cannot."""
    reason = unsupported_reason(weight)
    if reason:
        raise ValueError(reason)
    vocab, hidden = weight.shape
    dev = weight.device
    groups, stages = vocab // ROWS, hidden // STAGE_K
    chunks = torch.empty(stages, groups, CHUNK_BYTES, dtype=torch.uint8, device=dev)
    esc_words = torch.full((stages, groups, MAX_ESC), -1, dtype=torch.int32, device=dev)
    counts = torch.zeros(stages, groups, dtype=torch.int32, device=dev)
    bk, nk = _byte_k(dev), _nibble_k(dev)
    total = 0
    max_count = 0
    for g0 in range(0, groups, group_block):
        g1 = min(groups, g0 + group_block)
        codes, bases, (s_i, g_i, words) = _encode_rows(
            weight[g0 * ROWS : g1 * ROWS], bk, nk
        )
        chunks[:, g0:g1, :CODE_BYTES] = codes
        chunks[:, g0:g1, BASE_OFFSET:ESC_OFFSET] = bases
        n = words.numel()
        if n == 0:
            continue
        g_abs = g_i + g0
        flat = s_i * groups + g_abs
        # nonzero() is row-major over (g, r, s, k): sort by chunk, then word.
        order = torch.argsort(flat * (1 << 20) + (words >> 8), stable=True)
        flat, words = flat[order], words[order]
        cnt = torch.bincount(flat, minlength=stages * groups)
        counts.view(-1).add_(cnt.to(torch.int32))
        first = torch.cumsum(cnt, 0) - cnt
        rank = torch.arange(n, device=dev) - first[flat]
        total += n
        max_count = max(max_count, int(cnt.max()))
        keep = rank < MAX_ESC
        esc_words.view(-1, MAX_ESC)[flat[keep], rank[keep]] = words[keep].to(
            torch.int32
        )
    if max_count > MAX_ESC:
        raise ValueError(
            f"a chunk has {max_count} escaped exponents (at most {MAX_ESC} fit)"
        )
    chunks[:, :, ESC_OFFSET:] = esc_words.view(torch.uint8).view(
        stages, groups, 4 * MAX_ESC
    )
    return EncodedHead(chunks, vocab, hidden, total, max_count)


def decode(enc: EncodedHead) -> torch.Tensor:
    """The exact bf16 `[V, K]` weight back from its encoding."""
    stages, groups, _ = enc.chunks.shape
    dev = enc.chunks.device
    bk, nk = _byte_k(dev), _nibble_k(dev)
    rec = enc.chunks[:, :, :CODE_BYTES].view(stages, groups, ROWS, 4, 24)
    rec = rec.to(torch.int32)
    sm_b = rec[..., :16]  # [s, g, r, t, 16]
    nb = rec[..., 16:].view(stages, groups, ROWS, 4, 2, 4)
    nib = torch.stack([nb & 0xF, nb >> 4], dim=-1).flatten(-2)  # [.., t, w, 8]
    base = enc.chunks[:, :, BASE_OFFSET:ESC_OFFSET].to(torch.int32)  # [s, g, r]
    sm = torch.empty(stages, groups, ROWS, STAGE_K, dtype=torch.int32, device=dev)
    code = torch.empty_like(sm)
    sm[..., bk.flatten()] = sm_b.flatten(-2)
    code[..., nk.flatten()] = nib.flatten(-3)
    exp = base.unsqueeze(-1) - code
    esc = (
        enc.chunks[:, :, ESC_OFFSET:]
        .contiguous()
        .view(torch.int32)
        .view(stages, groups, MAX_ESC)
    )
    s_i, g_i, e_i = torch.nonzero(esc != -1, as_tuple=True)
    words = esc[s_i, g_i, e_i]
    r_i, k_i = (words >> 14) & 0x3F, (words >> 8) & 0x3F
    exp[s_i, g_i, r_i, k_i] = words & 0xFF
    bits = ((sm & 0x80) << 8) | (exp << 7) | (sm & 0x7F)
    # [s, g, r, k] -> [g, r, s, k] -> [V, K]
    bits = bits.permute(1, 2, 0, 3).reshape(groups * ROWS, stages * STAGE_K)
    return bits.to(torch.int16).view(torch.bfloat16)


def check(weight: torch.Tensor, enc: EncodedHead, group_block: int = 256) -> bool:
    """decode(encode(W)) == W bit for bit, over the whole matrix."""
    out = decode(enc)
    a = out.view(torch.int16)
    b = weight.view(torch.int16)
    for r0 in range(0, a.shape[0], group_block * ROWS):
        r1 = r0 + group_block * ROWS
        if not torch.equal(a[r0:r1], b[r0:r1]):
            return False
    return True
