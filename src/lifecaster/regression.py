"""Finetuning on a continuous target (log-earnings).
The outcome file has a `target` list column: one value per PREDICT date, in date order.
Trains with MSE loss and reports MSE/MAE/RMSE per pred_time.

To run: in scripts/finetune.py, use RegressionFinetuneDataModule and
RegressionFinetuneModule, and monitor "val/loss" with mode "min"."""

from functools import partial

import torch
from torchmetrics import MetricCollection
from torchmetrics.functional import mean_absolute_error, mean_squared_error
from torchmetrics.utilities.data import dim_zero_cat

from lifecaster.collate_fn import PredictCensorCollate
from lifecaster.datamodules.FinetuneDataModule import FinetuneDataModule
from lifecaster.lightningmodules.FinetuneModule import FinetuneModule
from lifecaster.metrics.timepoint import TimepointMetric


class TargetPredictCensorCollate(PredictCensorCollate):
    """Targets come from the outcome file instead of the outcome date"""

    def _create_targets(self, outcome_info):
        for outcome in outcome_info:  # unused here, but must convert to a tensor
            if outcome["outcome"] is None:
                outcome["outcome"] = torch.nan
        return self.pad(
            [torch.tensor(o["target"]).unsqueeze(-1) for o in outcome_info],
            dtype=torch.float32,
            padding_value=-100,
            padding_side="left",
        )


class RegressionFinetuneDataModule(FinetuneDataModule):
    def collate_fn(self):
        return TargetPredictCensorCollate(
            max_seqlen=self.max_seqlen,
            background_length=self.background_length,
            prediction_windows=[float("inf")],  # unused: targets are given
        )


class MeanErrors(TimepointMetric):
    """TimepointMetric for float targets (no single-class guard)"""

    def compute(self):
        x, y = dim_zero_cat(self.logits), dim_zero_cat(self.labels)
        if y.numel() == 0:
            return torch.tensor(torch.nan, device=x.device)
        return self.metric_func(x, y)


class RegressionFinetuneModule(FinetuneModule):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.criterion = torch.nn.MSELoss()

    def configure_metrics(self, prefix: str):
        funcs = [
            ("MSE", mean_squared_error),
            ("MAE", mean_absolute_error),
            ("RMSE", partial(mean_squared_error, squared=False)),
        ]
        return MetricCollection(
            {
                f"{prefix}/{name}{time_name}{window_name}": MeanErrors(func, t, w)
                for name, func in funcs
                for (t, time_name), (w, window_name) in self.cells()
            }
        )
