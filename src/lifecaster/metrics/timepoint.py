from typing import Callable, Optional

import torch
from torchmetrics import Metric
from torchmetrics.utilities.data import dim_zero_cat


class TimepointMetric(Metric):
    """Computes `metric_func` on one (pred_time, prediction_window) cell of
    (batch, slots, windows) logits/labels. pred_time counts slots from the end
    (-1 = each person's last PREDICT token); None pools that axis."""

    def __init__(
        self,
        metric_func: Callable,
        pred_time: Optional[int] = None,
        prediction_window: Optional[int] = None,
        ignore_index=-100,
    ):
        super().__init__()
        assert pred_time is None or pred_time < 0, "pred_time counts from the end"
        self.pred_time = slice(None) if pred_time is None else pred_time
        self.prediction_window = (
            slice(None) if prediction_window is None else prediction_window
        )
        self.ignore_index = ignore_index
        self.metric_func = metric_func

        self.add_state("logits", default=[], dist_reduce_fx="cat")
        self.add_state("labels", default=[], dist_reduce_fx="cat")

    def update(self, logits: torch.Tensor, labels: torch.Tensor):
        """Selects and flattens per batch, so batches may differ in number of slots"""
        if isinstance(self.pred_time, int) and logits.size(1) < -self.pred_time:
            # No one in this batch has a PREDICT token that far back: store nothing
            logits = labels = logits.new_empty(0)
        else:
            logits = logits[:, self.pred_time, self.prediction_window]
            labels = labels[:, self.pred_time, self.prediction_window]
        mask = (labels != self.ignore_index) & (~labels.isnan())
        self.logits.append(logits[mask])
        self.labels.append(labels[mask].to(torch.int32))

    def compute(self):
        x, y = dim_zero_cat(self.logits), dim_zero_cat(self.labels)
        if y.numel() == 0 or y.min() == y.max():
            return torch.tensor(torch.nan, device=x.device)
        return self.metric_func(x, y)
