import warnings

import hydra
import polars as pl
import torch
import torch.distributed as dist
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
    ModelSummary,
)
from lightning.pytorch.loggers import CSVLogger
from omegaconf import DictConfig, OmegaConf

from lifecaster.utils import rprint

warnings.filterwarnings("ignore", message=r".*torch\.cuda\.amp\.GradScaler.*")

from lifecaster.datamodules.FinetuneDataModule import FinetuneDataModule
from lifecaster.lightningmodules.FinetuneModule import FinetuneModule
from lifecaster.loggers import RetryOrSkipTensorBoardLogger
from lifecaster.paths import FPATH, get_wandb_runid

OmegaConf.register_new_resolver("run_id", get_wandb_runid, use_cache=True)


@hydra.main(config_path="../configs", config_name="finetune", version_base=None)
def main(cfg: DictConfig) -> None:
    rprint(f"Experiment: {cfg.experiment_name} / {cfg.run_id}")
    seed_everything(73)
    torch.set_float32_matmul_precision(cfg.hardware.float32_matmul_precision)

    data_module = FinetuneDataModule(
        output_dir=FPATH.DATA / cfg.paths.output_dir,
        source_dir=FPATH.DATA / cfg.paths.source_dir,
        sources=cfg.data.sources,
        background=cfg.data.background,
        cohorts=cfg.data.cohorts,
        num_workers=cfg.hardware.num_workers,
        n_tokens=cfg.training.n_tokens,
        max_seqlen=cfg.training.max_seqlen,
        pipeline_cfg=cfg.data.pipeline,
        outcomes=cfg.data.outcomes,
        prediction_windows=cfg.training.prediction_windows,
    )
    data_module.prepare_data()  # We need this for the vocab and train_dataset
    training = OmegaConf.to_container(cfg.training)  # plain lists in the checkpoint

    lightning_module = FinetuneModule(
        # Model
        vocab_size=len(data_module.data_pipeline.vocab),
        max_seqlen=cfg.model.max_seqlen,
        hidden_size=cfg.model.hidden_size,
        num_heads=cfg.model.num_heads,
        num_layers=cfg.model.num_layers,
        dropout=cfg.model.dropout,
        attention_dropout=cfg.model.attention_dropout,
        bias=cfg.model.bias,
        causal=cfg.model.causal,
        # Optimizer
        learning_rate=cfg.training.learning_rate,
        beta1=cfg.training.beta1,
        beta2=cfg.training.beta2,
        weight_decay=cfg.training.weight_decay,
        warmup_steps=cfg.training.warmup_steps,
        # FT specific
        pred_times=training["pred_times"],
        prediction_windows=training["prediction_windows"],
    )
    if cfg.paths.pretrained_model is not None:
        rprint("INFO: Loading checkpoint", cfg.paths.pretrained_model)
        pretrain_path = FPATH.CHECKPOINTS / cfg.paths.pretrained_model
        ckpt = torch.load(pretrain_path, map_location="cpu", weights_only=True)
        missing, unexpected = lightning_module.load_state_dict(
            ckpt["state_dict"], strict=False
        )
        rprint("INFO: Missing keys", missing)
        rprint("INFO: Unexpected keys", unexpected)

    # Trainer setup
    logger = RetryOrSkipTensorBoardLogger(
        save_dir=FPATH.LOGS,
        name=cfg.experiment_name,
        version=cfg.run_id,
    )

    # Callbacks
    lr_monitor = LearningRateMonitor(logging_interval="step")
    checkpoint_callback = ModelCheckpoint(
        dirpath=FPATH.CHECKPOINTS / cfg.experiment_name / cfg.run_id,
        filename="best",
        monitor="val/AUROC_mean",
        mode="max",
        save_top_k=1,
        save_last=True,
    )
    early_stop = EarlyStopping(
        monitor="val/AUROC_mean", mode="max", min_delta=1e-4, patience=5
    )
    summary = ModelSummary(max_depth=2)

    trainer = Trainer(
        max_epochs=cfg.training.max_epochs,
        callbacks=[lr_monitor, checkpoint_callback, early_stop, summary],
        logger=logger,
        deterministic=False,
        precision=cfg.hardware.precision,
        fast_dev_run=cfg.training.fast_dev_run,
        use_distributed_sampler=False,
    )

    trainer.logger.log_hyperparams(OmegaConf.to_container(cfg, resolve=True))
    # Train
    trainer.fit(
        lightning_module,
        datamodule=data_module,
        ckpt_path=(
            FPATH.CHECKPOINTS / cfg.paths.ckpt_path
            if cfg.paths.ckpt_path is not None
            else None
        ),
    )

    if "test" in cfg.data.cohorts:
        trainer.logger = CSVLogger(
            save_dir=FPATH.LOGS,
            name=cfg.experiment_name,
            version=cfg.run_id,
        )
        trainer.test(lightning_module, datamodule=data_module, ckpt_path="best")
        outputs = trainer.predict(
            lightning_module, datamodule=data_module, ckpt_path="best"
        )
        if trainer.is_global_zero:  # the test set isn't sharded, so rank 0 has everyone
            preds_dir = FPATH.DATA / cfg.paths.source_dir / "predictions"
            preds_dir.mkdir(exist_ok=True)
            preds = pl.concat(
                [pl.DataFrame(o) for o in outputs], how="vertical_relaxed"
            )
            preds.write_parquet(preds_dir / f"{cfg.data.outcome_name}.parquet")

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
