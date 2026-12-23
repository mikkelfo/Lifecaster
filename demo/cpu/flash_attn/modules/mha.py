"""CPU stand-in for flash_attn.modules.mha.FlashSelfAttention (varlen packed qkv)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FlashSelfAttention(nn.Module):
    def __init__(
        self, causal=False, softmax_scale=None, attention_dropout=0.0, **kwargs
    ):
        super().__init__()
        self.causal, self.softmax_scale, self.drop = (
            causal,
            softmax_scale,
            attention_dropout,
        )

    def forward(self, qkv, causal=None, cu_seqlens=None, max_seqlen=None):
        causal = self.causal if causal is None else causal
        assert cu_seqlens is not None and qkv.dim() == 4
        out = torch.empty_like(qkv[:, 0])
        cu = cu_seqlens.tolist()
        p = self.drop if self.training else 0.0
        for s, e in zip(cu[:-1], cu[1:]):
            q, k, v = (qkv[s:e, i].transpose(0, 1) for i in range(3))  # (H, T, D)
            o = F.scaled_dot_product_attention(
                q, k, v, dropout_p=p, is_causal=causal, scale=self.softmax_scale
            )
            out[s:e] = o.transpose(0, 1)
        return out
