"""CPU stand-in for flash_attn.layers.rotary (non-interleaved, varlen via cu_seqlens)."""

import torch
import torch.nn as nn


def _rotate(x, cos, sin):
    d = cos.shape[-1]
    x1, x2 = x[..., :d], x[..., d : 2 * d]
    cos, sin = cos[:, None, :], sin[:, None, :]  # (T, 1, d) over heads
    rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return torch.cat([rot, x[..., 2 * d :]], dim=-1)


def apply_rotary_emb(
    x,
    cos,
    sin,
    interleaved=False,
    inplace=False,
    seqlen_offsets=0,
    cu_seqlens=None,
    max_seqlen=None,
):
    assert not interleaved
    if cu_seqlens is None:  # (B, T, H, D)
        T = x.shape[1]
        return torch.stack([_rotate(xb, cos[:T], sin[:T]) for xb in x])
    out = torch.empty_like(x)
    cu = cu_seqlens.tolist()
    for s, e in zip(cu[:-1], cu[1:]):  # positions restart at 0 for every sequence
        out[s:e] = _rotate(x[s:e], cos[: e - s], sin[: e - s])
    return out


class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        dim,
        base=10000.0,
        interleaved=False,
        scale_base=None,
        pos_idx_in_fp32=True,
        device=None,
    ):
        super().__init__()
        self.dim, self.base, self.interleaved = dim, base, interleaved
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._seq_len_cached = 0
        self._cos_cached = self._sin_cached = None

    def _update_cos_sin_cache(self, seqlen, device=None, dtype=None):
        if (
            seqlen > self._seq_len_cached
            or self._cos_cached.device != device
            or self._cos_cached.dtype != dtype
        ):
            self._seq_len_cached = seqlen
            t = torch.arange(seqlen, device=device, dtype=torch.float32)
            freqs = torch.outer(t, self.inv_freq.to(device))
            self._cos_cached = torch.cos(freqs).to(dtype)
            self._sin_cached = torch.sin(freqs).to(dtype)
