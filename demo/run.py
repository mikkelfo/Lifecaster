"""Runs the pipeline on synthetic data, on a CPU: python demo/run.py
Everything is written to demo/output/, which is emptied first."""

import os
import runpy
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

from lifecaster.paths import FPATH

DEMO = Path(__file__).resolve().parent
REPO = DEMO.parent
OUT = DEMO / "output"

# Also runs in every step and data loader worker, as they import this file
FPATH.__init__(OUT)
torch.backends.mps.is_available = lambda: False  # CPU on Macs too

ENV = os.environ | {
    # demo/cpu has a plain PyTorch stand-in for flash_attn, which needs a GPU
    "PYTHONPATH": os.pathsep.join(
        str(p) for p in [DEMO / "cpu", REPO / "src", REPO / "scripts" / "data"]
    ),
    "CUDA_VISIBLE_DEVICES": "",
    "TORCH_COMPILE_DISABLE": "1",
    "LIFECASTER_RUN_ID": "demo",
}
SMALL = [
    "hardware.num_workers=2",
    "hardware.precision=32",
    "model.hidden_size=64",
    "model.num_layers=2",
    "model.learning_rate=0.003",
    "training.n_tokens=1000",
    "data.sources=[lpr,lmdb,sygesik,akm,marital_status]",
    "training.warmup_steps=10",
]


def step(script, *args):
    print(f"{script} ...", end=" ", flush=True)
    start = time.time()
    with open(OUT / "demo.log", "a") as log:
        code = subprocess.run(
            [sys.executable, __file__, str(REPO / script), *args],
            env=ENV,
            cwd=OUT,
            stdout=log,
            stderr=log,
        ).returncode
    if code:
        sys.exit(f"failed, see {OUT / 'demo.log'}")
    print(f"{time.time() - start:.0f}s")


def main():
    import polars as pl
    from torchmetrics.functional import auroc

    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir()
    step("demo/make_data.py")
    step("scripts/data/adaptive_truncation.py")
    step("scripts/data/prep_structured.py")
    step("demo/make_outcome.py")
    step("scripts/pretrain.py", *SMALL, "training.max_epochs=1")
    step(
        "scripts/finetune.py",
        *SMALL,
        "training.max_epochs=8",
        "data.outcome_name=demo",
        "paths.pretrained_model=pretrain/demo/last.ckpt",
    )

    path = FPATH.DATA / "lifecaster_data" / "predictions" / "demo.parquet"
    preds = pl.read_parquet(path)
    print(f"\nTest AUROC ({len(preds)} rows in {path.relative_to(REPO)})")
    for t in ["-10y", "-5y", "-3y", "-1y"]:
        seen = preds.filter(pl.col(f"target_time{t}") != -100)
        logits, target = (seen[f"{c}_time{t}"].to_torch() for c in ["logits", "target"])
        print(f"  {t:>4}: {auroc(logits, target.long(), task='binary'):.2f}")


if __name__ == "__main__":
    if len(sys.argv) > 1:  # one step, started by step()
        sys.argv = sys.argv[1:]
        runpy.run_path(sys.argv[0], run_name="__main__")
    else:
        main()
