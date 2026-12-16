from typing import Any

import torch
from torchmetrics import MetricCollection
from torchmetrics.functional.classification import (
    binary_auroc,
    binary_average_precision,
)

from lifecaster.lightningmodules.BaseModule import BaseModule
from lifecaster.metrics.timepoint import TimepointMetric
from lifecaster.model.model import FinetuneLifecaster


class FinetuneModule(BaseModule):
    """Finetuning functionality for the LightningModule"""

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
        # Finetuning specific
        pred_times,
        prediction_windows,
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
        self.pred_times = pred_times
        self.prediction_windows = prediction_windows
        self.save_hyperparameters()
        self.model = FinetuneLifecaster(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
            max_seqlen=max_seqlen,
            attention_dropout=attention_dropout,
            bias=bias,
            causal=causal,
            prediction_windows=prediction_windows,
        )

        self.val_metrics = self.configure_metrics("val")
        self.criterion = torch.nn.BCEWithLogitsLoss()

    def cells(self):
        """((time_idx, name), (window_idx, name)) per (pred_time, prediction_window) cell.
        pred_times name the PREDICT tokens counted from the most recent one
        (pred_times[-1] = last token); a null axis is pooled instead of split"""
        if self.pred_times is not None:
            n = len(self.pred_times)
            times = [(i - n, f"_time{t}") for i, t in enumerate(self.pred_times)]
        else:
            times = [(None, "")]  # don't split: pool all PREDICT tokens
        if self.prediction_windows is not None:
            windows = [
                (i, f"_window{w}") for i, w in enumerate(self.prediction_windows)
            ]
        else:
            windows = [(None, "")]  # don't split: the single case-status target
        return [(t, w) for t in times for w in windows]

    def configure_metrics(self, prefix: str):
        """Sets up one metric per (pred_time, prediction_window) cell"""
        metrics = {}
        for name, func in [
            ("AUROC", binary_auroc),
            ("AUPRC", binary_average_precision),
        ]:
            for (time_idx, time_name), (window_idx, window_name) in self.cells():
                metrics[f"{prefix}/{name}{time_name}{window_name}"] = TimepointMetric(
                    metric_func=func,
                    pred_time=time_idx,
                    prediction_window=window_idx,
                )
        return MetricCollection(metrics)

    def standard_step(
        self, batch: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, labels = self.model(batch)

        target_mask = batch["target"] != -100
        loss = self.criterion(logits[target_mask], labels[target_mask])

        return loss, logits, labels

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        loss, logits, labels = self.standard_step(batch)
        n_valid = (labels != -100).sum()

        self.log("train/loss", loss, sync_dist=True, batch_size=n_valid)
        return loss

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        loss, logits, labels = self.standard_step(batch)
        n_valid = (labels != -100).sum()

        self.log("val/loss", loss, sync_dist=True, batch_size=n_valid)
        self.val_metrics.update(logits, labels)

        return loss

    def on_validation_epoch_end(self):
        """We have to call this ourselves to compute the MEAN metrics"""
        # Call .compute to get metric vals
        out = self.val_metrics.compute()

        # Calculate the mean metrics
        metric_keys = set([k.split("_")[0] for k in out])
        for key in metric_keys:
            vals = torch.stack([out[k] for k in out.keys() if f"{key}" in k])
            out[f"{key}_mean"] = vals[~vals.isnan()].mean()

        # Have to log and reset ourselves
        self.log_dict(out)
        self.val_metrics.reset()

    def test_step(self, batch, batch_idx):
        return self.validation_step(batch, batch_idx)

    def predict_step(self, batch, batch_idx):
        """Logits and targets per cell, keyed like the metrics (e.g. logits_time-1y,
        target_window5). A pooled time axis uses each person's last PREDICT token"""
        logits, labels = self.model(batch)
        out = {"person_id": batch["person_id"]}
        for (t, time_name), (w, window_name) in self.cells():
            t, w = (-1 if t is None else t), (0 if w is None else w)
            has_slot = logits.size(1) >= -t  # this batch may have fewer PREDICT slots
            for key, x in [("logits", logits), ("target", labels)]:
                out[f"{key}{time_name}{window_name}"] = (
                    x[:, t, w].tolist() if has_slot else [None] * x.size(0)
                )
        return out

    def on_test_epoch_end(self):
        self.on_validation_epoch_end()
