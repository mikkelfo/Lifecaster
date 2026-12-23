"""CPU stand-in for flash_attn.losses.cross_entropy.CrossEntropyLoss."""

import torch.nn as nn


class CrossEntropyLoss(nn.CrossEntropyLoss):
    def __init__(
        self, ignore_index=-100, reduction="mean", label_smoothing=0.0, **kwargs
    ):
        super().__init__(
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )
