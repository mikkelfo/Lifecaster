"""Self-check for PREDICT targets, logit slots and per-(time, window) metrics.
Run: PYTHONPATH=src python tests/test_predict_slots.py"""

import sys
import types

import torch
from torchmetrics.functional.classification import binary_auroc

# model.py imports flash_attn at module level; stub it so this runs on CPU-only machines
try:
    import flash_attn  # noqa: F401
except ImportError:
    for name, attrs in {
        "flash_attn": {},
        "flash_attn.bert_padding": {"pad_input": None},
        "flash_attn.modules": {},
        "flash_attn.modules.mha": {"FlashSelfAttention": None},
        "flash_attn.layers": {},
        "flash_attn.layers.rotary": {
            "RotaryEmbedding": torch.nn.Module,
            "apply_rotary_emb": None,
        },
    }.items():
        sys.modules[name] = types.SimpleNamespace(**attrs)

from lifecaster.collate_fn import PredictCensorCollate  # noqa: E402
from lifecaster.metrics.timepoint import TimepointMetric  # noqa: E402
from lifecaster.model.model import FinetuneLifecaster  # noqa: E402

Y = 365.25 * 24  # abspos is in hours


def person(event_years, censor, predict_years, outcome_year=None):
    data = {
        "event": [[10 + i] for i in range(len(event_years))],
        "age": [[y] for y in event_years],
        "abspos": [[y * Y] for y in event_years],
    }
    info = {
        "person_id": 0,
        "outcome": None if outcome_year is None else outcome_year * Y,
        "censor": censor * Y,
        "predict": [y * Y for y in predict_years],
    }
    return data, [1] * len(event_years), info


def collate(people, windows=None):
    batch = {
        "data": [p[0] for p in people],
        "event_lengths": [p[1] for p in people],
        "outcome_info": [p[2] for p in people],
    }
    fn = PredictCensorCollate(
        max_seqlen=64,
        background_length=1,
        prediction_windows=[w * Y for w in (windows or [float("inf")])],
    )
    return fn(batch)


def rebuild(out):
    # Use each PREDICT token's abspos (in years) as its "logit" to see where it lands
    mask = out["predict_mask"]
    return FinetuneLifecaster._rebuild_logits_to_target_shape(
        out["abspos"][mask].unsqueeze(-1).expand(-1, out["target"].size(-1)) / Y,
        mask,
        out["target"].shape,
    )


def test_backward_with_prebirth_drops():
    # pred_times [-10y,-5y,-3y,-1y], windows null: aged 20 has all four, aged 4 only two
    out = collate(
        [
            person([0, 5, 12, 18], 20, [10, 15, 17, 19], outcome_year=20),
            person([0, 1, 2], 4, [1, 3]),
        ]
    )
    target, logits = out["target"], rebuild(out)
    assert target.shape == (2, 4, 1), target.shape
    assert target[0, :, 0].tolist() == [1, 1, 1, 1]
    assert target[1, :, 0].tolist() == [-100, -100, 0, 0]  # -10y/-5y are pre-birth
    assert logits[0, :, 0].tolist() == [10, 15, 17, 19]
    assert logits[1, 2:, 0].tolist() == [1, 3]
    assert ((target == -100) == logits.isnan()).all()


def test_forward_windows_count_from_each_token():
    # pred_times [-3mo, 0mo], windows [1, 3]: outcome 2 years after the index date (20)
    out = collate(
        [person([0, 5, 10], 20, [19.75, 20], outcome_year=22)], windows=(1, 3)
    )
    assert out["target"][0].tolist() == [[0, 1], [0, 1]]
    out = collate(
        [person([0, 5, 10], 20, [19.75, 20], outcome_year=20.9)], windows=(1, 3)
    )
    assert out["target"][0].tolist() == [
        [0, 1],
        [1, 1],
    ]  # 1.15y from -3mo, 0.9y from 0mo


def test_metric_across_batches_of_different_widths():
    # One PREDICT token per birthday: batch A has up to 3 tokens, batch B only 1
    pooled = TimepointMetric(binary_auroc, prediction_window=0)
    last = TimepointMetric(binary_auroc, pred_time=-1, prediction_window=0)
    third_last = TimepointMetric(binary_auroc, pred_time=-3, prediction_window=0)
    a = collate(
        [
            person([0, 1, 2], 4, [1, 2, 3], outcome_year=3.5),
            person([0, 1, 2], 4, [1, 2, 3]),
        ],
        windows=(1,),
    )
    b = collate(
        [person([0, 1], 2, [1], outcome_year=1.5), person([0, 1], 2, [1])],
        windows=(1,),
    )
    for out in (a, b):
        logits = out["target"].clone()  # perfect scores, -100 slots stay masked
        for metric in (pooled, last, third_last):
            metric.update(logits, out["target"])
    assert pooled.compute().item() == 1.0
    assert last.compute().item() == 1.0
    # -3 only exists in batch A, and only negatives there: no positives -> nan
    assert third_last.compute().isnan()
    assert sum(len(x) for x in third_last.logits) == 2


def test_predict_segment_does_not_leak_future_events():
    # A PREDICT token's segment id must not depend on how many events follow it
    segments = []
    for n_after in (1, 4):
        events = [0, 5, 8] + [12 + i for i in range(n_after)]
        out = collate([person(events, 20, [10])])
        seg, mask = out["segment"][0], out["predict_mask"][0]
        # Background = 1 (0 is padding), then one id per event in time order
        assert seg[out["attn_mask"][0]].tolist() == list(range(1, len(events) + 2))
        segments.append(seg[mask].item())
    assert segments == [4, 4], segments


def test_truncation_keeps_predict_tokens():
    # max_seqlen 4 = background + 2 events + 1 PREDICT: oldest events are cut, not PREDICT
    batch = {
        "data": [person([0, 5, 8, 12, 15], 20, [10])[0]],
        "event_lengths": [[1] * 5],
        "outcome_info": [person([0], 20, [10])[2]],
    }
    out = PredictCensorCollate(
        max_seqlen=4, background_length=1, prediction_windows=[float("inf")]
    )(batch)
    assert out["event"][0].tolist() == [10, 1, 13, 14]  # background, PREDICT, 12y, 15y
    assert out["abspos"][0].tolist() == [y * Y for y in (0, 10, 12, 15)]


if __name__ == "__main__":
    test_backward_with_prebirth_drops()
    test_forward_windows_count_from_each_token()
    test_metric_across_batches_of_different_widths()
    test_predict_segment_does_not_leak_future_events()
    test_truncation_keeps_predict_tokens()
    print("ok")
