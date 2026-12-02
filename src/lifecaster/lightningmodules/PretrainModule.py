from typing import Any, Dict, Tuple

import torch
from flash_attn.losses.cross_entropy import CrossEntropyLoss as FACrossEntropyLoss
from torchmetrics import MetricCollection

from lifecaster.lightningmodules.BaseModule import BaseModule
from lifecaster.metrics.precision_at_k import SharedPrecisionAtK
from lifecaster.model.model import PretrainLifecaster


class PretrainModule(BaseModule):
    """Pretraining functionality for the BaseModule"""

    def __init__(
        self,
        # Embedding related
        vocab_size,
        max_seqlen,
        # Model dimensions
        hidden_size,
        num_heads,
        num_layers,
        # Attention / behaviour
        dropout,
        attention_dropout,
        bias,
        causal,
        # Optimizer
        learning_rate,
        beta1,
        beta2,
        weight_decay,
        warmup_steps,
    ):
        super().__init__(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
            max_seqlen=max_seqlen,
            attention_dropout=attention_dropout,
            bias=bias,
            causal=causal,
            learning_rate=learning_rate,
            beta1=beta1,
            beta2=beta2,
            weight_decay=weight_decay,
            warmup_steps=warmup_steps,
        )
        self.save_hyperparameters()
        self.model = PretrainLifecaster(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
            max_seqlen=max_seqlen,
            attention_dropout=attention_dropout,
            bias=bias,
            causal=causal,
        )

        # FlashAttention version of CELoss (more efficient)
        self.criterion = FACrossEntropyLoss()

        # Metrics setup
        self.val_metrics = self.configure_metrics("val")

    def configure_metrics(self, prefix: str):
        """Sets up Precision@[1,10,100]"""
        return MetricCollection(
            {
                f"{prefix}/Precision@1": SharedPrecisionAtK(
                    k=1, max_k=100, reduce="mean"
                ),
                f"{prefix}/Precision@10": SharedPrecisionAtK(
                    k=10, max_k=100, reduce="mean"
                ),
                f"{prefix}/Precision@100": SharedPrecisionAtK(
                    k=100, max_k=100, reduce="mean"
                ),
            },
        )

    def standard_step(
        self, batch: Dict[str, Any]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Standard step -- self.model followed by self.criterion"""
        logits, labels = self.model(batch)
        loss = self.criterion(logits, labels)

        return loss, logits, labels

    def training_step(self, batch: Dict[str, Any], batch_idx) -> torch.Tensor:
        loss, logits, labels = self.standard_step(batch)
        n_valid = (labels != -100).sum()

        self.log("train/loss", loss, sync_dist=True, batch_size=n_valid)
        return loss

    def validation_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:
        loss, logits, labels = self.standard_step(batch)
        n_valid = (labels != -100).sum()

        self.log("val/loss", loss, sync_dist=True, batch_size=n_valid)
        self.val_metrics.update(logits, labels)
        self.log_dict(
            self.val_metrics,
            sync_dist=True,
            on_step=False,
            on_epoch=True,
            batch_size=n_valid,
        )
        return loss
