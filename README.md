# Lifecaster

Code for *The predictability of human lives*: the Lifecaster model, its training and
finetuning, the outcome cohorts, and the benchmark models.

The register data are held by Statistics Denmark and cannot be shared, so the paper's
results can't be reproduced without access to them. A [demo](#demo) on synthetic data
runs without it. Researchers can apply for access under
[Statistics Denmark's rules for data access](https://www.dst.dk/en/TilSalg/Forskningsservice/Dataadgang). We release the training code and the code
that builds the outcomes and benchmarks. Steps that only extract or reshape
register data (the raw dumps, the population and its 70/10/20 train/val/test
split by person) are not included; [Data](#data) lists the files they produce.
Nor is the plotting and summary code behind Figures 1 and 3–5, Extended Data
Figures 1–4 and Extended Data Tables 1, 3 and 4, which only summarises the data and
the saved test predictions.

## System requirements

- **Operating system:** Linux (tested on Ubuntu 24.04).
- **Hardware:** an NVIDIA GPU supported by
  [flash-attn](https://github.com/Dao-AILab/flash-attention). We used a single A100
  with 40 GB of memory. On a smaller GPU, lower `training.n_tokens` (tokens per batch).
- **Software:** Python 3.12 or newer (tested on 3.13), CUDA 12.6, and the package
  versions pinned in `pyproject.toml` (flash-attn 2.8.3.post2 is installed separately,
  see below).

## Installation

```bash
conda env create -f env.yml
```

This creates a conda environment called `lifecaster` with Python 3.13 and runs
`pip install -e .`, which installs the dependencies from `pyproject.toml` and puts
the `lifecaster` package on the path. For the benchmark scripts in `paper/`, add
the `paper` extra:

```bash
pip install -e ".[paper]"
```

flash-attn has to be built for your GPU, so it isn't installed automatically. Follow the [flash-attn installation guide](https://github.com/Dao-AILab/flash-attention#installation-and-features); we used version 2.8.3.post2.

The standard install takes a few minutes. Building flash-attn can take longer, depending on the machine.

## Demo

The demo runs the pipeline on synthetic data: data preparation, pretraining,
finetuning and test predictions. It needs only the standard install, with no GPU or
flash-attn:

```bash
python demo/run.py
```

It takes about 3 minutes on a laptop (Apple M1 Pro) and prints, with small differences
between machines:

```
Test AUROC (451 rows in demo/output/data/lifecaster_data/predictions/demo.parquet)
  -10y: 0.48
   -5y: 0.70
   -3y: 0.83
   -1y: 0.88
```

`demo/make_data.py` creates 4,000 made-up people with random events, except that a
diabetes diagnosis often comes 2–8 years before a heart attack. The model predicts the
heart attack, so it does no better than chance 10 years before and improves closer to
the event. The numbers say nothing about real data.

The demo uses a tiny model and a plain PyTorch stand-in for flash-attn (`demo/cpu/`),
without `torch.compile`. The real pipeline below needs a GPU.

## Pipeline

Run from the repository root, in this order:

| Step | Script | Output (in `data/lifecaster_data/`) |
|---|---|---|
| 1 | `scripts/data/adaptive_truncation.py` | Adds `_adaptrunc` code columns to the LPR, health insurance and crime dumps |
| 2 | `scripts/data/prep_structured.py` | One file per source (`lpr.parquet`, `akm.parquet`, ...) and `background.parquet` |
| 3 | `scripts/data/outcomes.py` | The 142 outcome cohorts, `outcomes/` |
| 4 | `scripts/data/outcomes_benchmark.py` | The benchmark cohorts, `outcomes_benchmark/` |
| 5 | `scripts/pretrain.py` | Pretrained model, `checkpoints/pretrain/` |
| 6 | `scripts/finetune.py` | One finetuned model per outcome, and its test predictions in `predictions/` |
| 7 | `paper/background_model.py` | Background model test predictions, `predictions_background/` |
| 8 | `paper/established_models.py` | Benchmark comparison (Figure 2), `tables/fig2/` |

### Pretraining and finetuning

Both scripts use [Hydra](https://hydra.cc) configs in `configs/`, and any value can
be overridden on the command line:

```bash
python scripts/pretrain.py
python scripts/finetune.py data.outcome_name=HEA_lpr_Stroke paths.pretrained_model=pretrain/<run_id>/last.ckpt
```

On a single A100, pretraining takes about 6 hours per epoch, or about 2.5 days for the
10 epochs in the paper. Finetuning varies with the size of the outcome cohort, but
typically takes a few hours at most.

The 142 outcomes predict at four `[PREDICT]` tokens, 10, 5, 3 and 1 years before
the censor date (`training.pred_times` in `finetune.yaml`). The forward-looking
benchmarks (`oxrec`, `NVAF_stroke`, `cvd2014`) have a single `[PREDICT]` token and
predict within 1, 3, 5 and 10 years of it:

```bash
python scripts/finetune.py paths.outcome_dir=outcomes_benchmark data.outcome_name=oxrec \
    training.pred_times=null "training.prediction_windows=[1,3,5,10]"
```

`log_earnings` is a regression task. It uses `RegressionFinetuneDataModule` and
`RegressionFinetuneModule` from `src/lifecaster/regression.py` in place of the
finetuning classes in `scripts/finetune.py`, with checkpointing and early stopping
on `val/loss` (mode `min`).

The in-domain and out-of-domain models are pretrained the same way, with
`data.sources` limited to the sources of the domains they may see (grouped by
domain in `configs/data/standard.yaml`) and `training.max_epochs` and
`training.n_tokens` scaled as described in the paper's Methods. Lifecaster-8L sets
`model.num_layers=8`.

## Data

All paths are relative to `lifecaster.paths.FPATH`, which points at the repository
root.

`data/dumps/` holds the raw register extracts, one file per source, named as in
`prep_structured.py` (`lpr`, `akm`, `ind`, `decisions`, ...). The outcome and
benchmark scripts also read `bef`, `income`, `sentences`, `causes_of_death`,
`education` and `psychiatric_admissions`.
In the dumps, ICD-8 diagnoses are mapped to ICD-10 with the published table in
[PMC10570238](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10570238/).

`data/lifecaster_data/` (the `source_dir` in the configs) must also contain:

| File | Contents |
|---|---|
| `full_pop_w_birthday.parquet` | Everyone in the population, with their birthday |
| `cohort/train.parquet`, `val.parquet`, `test.parquet` | `person_id`s of the 70/10/20 split |
| `cohort/fullpop.parquet` | Population with birthdays |
| `cohort/periods.parquet` | Periods when each person is observed (`event_start_date`, `event_final_date`) |
| `cohort/lifelines.parquet` | Each person's end of observation and its cause (death, emigration, ...) |

An outcome cohort has one row per sample: `person_id`, `censor` (the end of the
sequence the model sees), `outcome` (event date, null for controls) and `predict`
(the dates of the `[PREDICT]` tokens). `log_earnings` adds `target`, one value per
`[PREDICT]` token.

## Benchmarks

`paper/established_models.py` reimplements the established predictors (Figure 2)
on the same cohorts and compares them with Lifecaster on paired, person-level
bootstrap resamples. The benchmark cohorts in `outcomes_benchmark.py` follow the
papers each predictor comes from, as far as our data allow.

Known differences from the original studies:

- OxRec: no censoring at reincarceration, death or emigration, and reoffending is
  dated by the conviction rather than the offence.
- Forward-looking benchmarks (`oxrec`, `NVAF_stroke`) are not censored at the end
  of the data, so people without an outcome count as negatives at every horizon.

Both apply equally to Lifecaster and the benchmark, so the comparison is
like-for-like.

## Layout

- `configs/`: Hydra configs for pretraining and finetuning, with defaults under
  `data`, `hardware`, `model` and `training`.
- `scripts/`: Pretraining and finetuning, and in `scripts/data/` the data and
  outcome preparation.
- `paper/`: The benchmark and background models.
- `demo/`: A small demo on synthetic data.
- `src/lifecaster/`: The model and its training:
  - `datamodules/`: data loading
  - `dataset/`: reads people from the LMDB dataset
  - `lightningmodules/`: training logic
  - `metrics/`: metrics not in torchmetrics
  - `model/`: the Lifecaster model
  - `regression.py`: regression finetuning (log-earnings)
- `checkpoints/`, `logs/`: written during training, under
  `{experiment_name}/{run_id}/`. Finetuning keeps `best.ckpt` (best validation
  AUROC) and `last.ckpt`.

## How to cite

```bibtex
@article{lifecaster,
  title={The predictability of human lives},
  author={Odgaard, Mikkel and Nielsen, Magnus Lindgaard and Mortensen, Laust Hvas and Bjerre-Nielsen, Andreas and Lehmann, Sune},
  year={2026},
  note={TODO: journal, volume, pages and DOI once published}
}
```

## License

[MIT](LICENSE)
