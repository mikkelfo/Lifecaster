"""Background model: a gradient-boosted tree (xgboost) per outcome, fitted to the background
variables and the age at the censor date. One model per outcome, so every horizon gets the same
prediction. Writes test predictions in the same format as Lifecaster's (person_id, target{h},
pred{h}) and a table of test AUROCs."""

import os

os.environ["POLARS_MAX_THREADS"] = "8"
os.environ["RAYON_NUM_THREADS"] = "8"

import polars as pl
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from lifecaster.paths import FPATH
from lifecaster.utils import calc_ages

DATA = FPATH.DATA / "lifecaster_data"  # same source_dir as configs/finetune.yaml
PREDS = DATA / "predictions_background"
PREDS.mkdir(exist_ok=True)

HORIZONS = [1, 3, 5, 10]
TARGETS = [f"target{h}" for h in HORIZONS]
NON_FEATURES = ["person_id", "censor", "birthday", "outcome", "predict", *TARGETS]

background = pl.read_parquet(DATA / "background.parquet").rename(
    {"date_col": "birthday"}
)
splits = {
    split: pl.read_parquet(DATA / "cohort" / f"{split}.parquet")
    for split in ["train", "val", "test"]
}


def add_horizon_targets(df):
    """target{h} = case status where horizon h is observed (predict has an entry), else NaN"""
    return df.with_columns(
        pl.when(pl.col("predict").list.len() > i)
        .then(pl.col("outcome").cast(pl.Float64))
        .otherwise(float("nan"))
        .alias(f"target{h}")
        for i, h in enumerate(HORIZONS)
    )


def make_frame(labels):
    """Features, label and targets in one frame; row order never changes"""
    return labels.join(
        background, on="person_id", how="left", maintain_order="left"
    ).with_columns(calc_ages("censor"))


def to_dmatrix(df, label, categories):
    """Categorical columns over the train vocabulary; unseen and missing values are [UNK]"""
    pdf = df.to_pandas()
    for c, cats in categories.items():
        pdf[c] = pdf[c].where(pdf[c].isin(cats), "[UNK]")
        pdf[c] = pdf[c].astype("category").cat.set_categories(cats)
    return xgb.DMatrix(pdf, label=label, enable_categorical=True)


results = {}
for outcome_path in tqdm(sorted((DATA / "outcomes").glob("*.parquet"))):
    outcome = pl.read_parquet(outcome_path).select(
        "person_id",
        "predict",
        "censor",
        outcome=pl.col("outcome").is_not_null().cast(pl.Int8),
    )
    outcome = add_horizon_targets(outcome)

    F = {
        k: make_frame(
            outcome.join(v, on="person_id", how="semi", maintain_order="left")
        )
        for k, v in splits.items()
    }
    X = {k: F[k].drop(NON_FEATURES, strict=False) for k in F}
    y = {k: F[k]["outcome"].to_pandas() for k in F}

    # Every background variable is categorical; the vocabulary comes from train
    cat_cols = [c for c in X["train"].columns if c != "age"]
    train_pd = X["train"].to_pandas()
    categories = {
        c: sorted(train_pd[c].dropna().unique().tolist()) + ["[UNK]"] for c in cat_cols
    }

    dtrain, dval, dtest = (
        to_dmatrix(X[s], y[s], categories) for s in ["train", "val", "test"]
    )
    booster = xgb.train(
        {
            "max_depth": 10,
            "eta": 0.1,
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "nthread": 8,
        },
        dtrain,
        num_boost_round=1000,
        evals=[(dtrain, "train"), (dval, "val")],  # early stopping on the last: val
        early_stopping_rounds=50,
        verbose_eval=False,
    )
    pred = booster.predict(dtest, iteration_range=(0, booster.best_iteration + 1))

    score = roc_auc_score(y["test"], pred)
    print(outcome_path.stem, score)
    results[outcome_path.stem] = score

    F["test"].select("person_id", *TARGETS).with_columns(
        pl.Series(f"pred{h}", pred) for h in HORIZONS
    ).write_parquet(PREDS / outcome_path.name)

FPATH.TABLES.mkdir(exist_ok=True)
pl.DataFrame([results]).write_csv(FPATH.TABLES / "background_model_auroc.csv")
