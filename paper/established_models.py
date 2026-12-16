"""Established-model benchmarks (Figure 2): fit the baselines on the train cohort, score the test
cohort, and compare against Lifecaster's test predictions with a person-level bootstrap."""

import os

os.environ["POLARS_MAX_THREADS"] = "8"
os.environ["RAYON_NUM_THREADS"] = "8"
from functools import reduce

import numpy as np
import polars as pl
from numba import njit
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from tqdm import tqdm

from lifecaster.paths import FPATH

DATA = FPATH.DATA / "lifecaster_data"  # same source_dir as configs/finetune.yaml
PREDS = DATA / "predictions"  # Lifecaster test predictions, one file per outcome
OUTPUT_FOLDER = FPATH.TABLES / "fig2"

HORIZONS = [1, 3, 5, 10]
N_BOOT = 2000
DAYS = 365.25  # units of `time` per year

info = pl.read_parquet(
    DATA / "background.parquet", columns=["person_id", "date_col", "female"]
)
train = pl.read_parquet(DATA / "cohort" / "train.parquet")
test = pl.read_parquet(DATA / "cohort" / "test.parquet")


# Features


def calc_ages(date_col):
    return (
        pl.when(
            (pl.col("birthday").dt.month() > pl.col(date_col).dt.month())
            | (
                (pl.col("birthday").dt.month() == pl.col(date_col).dt.month())
                & (pl.col("birthday").dt.day() > pl.col(date_col).dt.day())
            )
        )
        .then((pl.col(date_col).dt.year() - pl.col("birthday").dt.year()) - 1)
        .otherwise((pl.col(date_col).dt.year() - pl.col("birthday").dt.year()))
        .alias("age")
    )


def starts_with_any(col, prefix, codes):
    return pl.any_horizontal(
        [pl.col(col).str.starts_with(f"{prefix}{c}") for c in codes]
    )


def make_rows(outcome, h, forward=False, target=None):
    """One row per prediction instance for horizon h: row_id, person_id, predict_date, target (+ outcome columns).
    backward: date = entry for h in `predict` (from the end), rows without it dropped; target = case status.
    forward:  date = the single `predict` date; pass `target` (expression giving 0/1/NaN for horizon h)."""
    if forward:
        assert outcome["predict"].list.len().max() == 1
        date = pl.col("predict").list.get(0)
        if target is None:
            target = (
                (pl.col("predict_date") + pl.duration(hours=8766 * h))
                >= pl.col("outcome").fill_null(pl.date(2100, 1, 1))
            ).cast(pl.Int8)
    else:
        assert outcome["predict"].list.len().max() == 4
        date = pl.col("predict").list.get(-(HORIZONS.index(h) + 1), null_on_oob=True)
        if target is None:
            target = pl.col("outcome").is_not_null()
    return (
        outcome.with_row_index("row_id")  # same row_id for every horizon
        .with_columns(predict_date=date)
        .with_columns(target=target.cast(pl.Float64))
        .drop("predict")
        .drop_nulls("predict_date")
    )


# Features see events on the predict date, like Lifecaster ([PREDICT] sorts after same-day events)
def ever_before(rows, events):
    """events: {name: DataFrame(person_id, date_col)}. Adds 0/1 per name: any event on or before predict_date."""
    for name, ev in events.items():
        first = ev.group_by("person_id").agg(
            _first=pl.col("date_col").min().cast(pl.Datetime("ns"))
        )
        rows = (
            rows.join(first, on="person_id", how="left", maintain_order="left")
            .with_columns(
                (pl.col("_first") <= pl.col("predict_date").cast(pl.Datetime("ns")))
                .fill_null(False)
                .cast(pl.Int8)
                .alias(name)
            )
            .drop("_first")
        )
    return rows


def latest_before(rows, state, include_same_day=True):
    """state: DataFrame(person_id, date_col, values...). Adds the values of each person's latest state row
    on or before predict_date (strictly before if not include_same_day)."""
    state = (
        state.with_columns(pl.col("date_col").cast(rows.schema["predict_date"]))
        .unique(["person_id", "date_col"], keep="last", maintain_order=True)
        .sort("date_col")
    )
    return (
        rows.sort("predict_date")
        .join_asof(
            state,
            left_on="predict_date",
            right_on="date_col",
            by="person_id",
            strategy="backward",
            allow_exact_matches=include_same_day,
        )
        .drop("date_col")
        .sort("row_id")
    )


def count_before(rows, events, name):
    """events: DataFrame(person_id, date_col). Adds the number of events on or before predict_date (0 if none)."""
    n = (
        rows.select("row_id", "person_id", "predict_date")
        .join(events.select("person_id", "date_col"), on="person_id")
        .filter(
            pl.col("date_col").cast(pl.Datetime("ns"))
            <= pl.col("predict_date").cast(pl.Datetime("ns"))
        )
        .group_by("row_id")
        .agg(pl.len().alias(name))
    )
    return rows.join(n, on="row_id", how="left", maintain_order="left").with_columns(
        pl.col(name).fill_null(0)
    )


def edu_years(rows, edu):
    """Years of completed education: spells finished on or before predict_date (per row, not per person)."""
    years = (
        rows.select("row_id", "person_id", "predict_date")
        .join(edu.select("person_id", "elev3_vfra", "elev3_vtil"), on="person_id")
        .filter(
            pl.col("elev3_vtil").cast(pl.Datetime("ns"))
            <= pl.col("predict_date").cast(pl.Datetime("ns"))
        )
        .group_by("row_id")
        .agg(
            edu_exp=(
                (pl.col("elev3_vtil") - pl.col("elev3_vfra")).dt.total_days().sum()
                / 365.25
            ).round()
        )
    )
    return rows.join(
        years, on="row_id", how="left", maintain_order="left"
    ).with_columns(pl.col("edu_exp").fill_null(0))


def person_table(df):
    assert df["person_id"].is_unique().all(), f"not one row per person: {df.columns}"
    return df


# Prediction and evaluation


def predict_rows(F, cols, h, model=None, score=None):
    """Fit `model` on the train rows (or apply `score` to the feature table) and return the test rows as
    row_id, person_id, target{h}, pred{h}."""
    tr = F.join(train, on="person_id", how="semi", maintain_order="left").filter(
        pl.col("target").is_not_nan()
    )
    te = F.join(test, on="person_id", how="semi", maintain_order="left")
    if model is not None:
        model.fit(tr.select(cols).to_numpy(), tr["target"].to_numpy())
        Xte = te.select(cols).to_numpy()
        pred = (
            model.predict_proba(Xte)[:, 1]
            if hasattr(model, "predict_proba")
            else model.predict(Xte)
        )
    else:
        pred = np.asarray(score(te.select(cols)), dtype=float)
    return te.select(
        "row_id",
        "person_id",
        pl.col("target").alias(f"target{h}"),
        pl.Series(f"pred{h}", pred),
    )


def load_preds(outcome):
    """Lifecaster test predictions from scripts/finetune.py, renamed to target{h}/pred{h}.
    Backward tasks are keyed by PREDICT time (_time-{h}y), forward tasks by window (_window{h})."""
    rename = {}
    for h in HORIZONS:
        for cell in (f"_time-{h}y", f"_window{h}"):
            rename |= {f"logits{cell}": f"pred{h}", f"target{cell}": f"target{h}"}
    df = pl.read_parquet(PREDS / f"{outcome}.parquet").rename(rename, strict=False)
    return df.with_columns(pl.col(r"^target\d+$").replace(-100, None))


def combine(reference, outputs):
    """reference: Lifecaster frame (person_id, target{h}, pred{h}).
    outputs: {(model, type): {h: frame from predict_rows}}. Returns one long frame, Lifecaster first."""
    frames = [
        reference.with_columns(model=pl.lit("Lifecaster"), type=pl.lit("Transformer"))
    ]
    for (model, typ), by_h in outputs.items():
        # one row per row_id, all horizons
        wide = reduce(
            lambda a, b: a.join(
                b, on=["row_id", "person_id"], how="full", coalesce=True
            ),
            by_h.values(),
        )
        frames.append(
            wide.drop("row_id").with_columns(model=pl.lit(model), type=pl.lit(typ))
        )
    return pl.concat(frames, how="diagonal_relaxed").with_columns(
        pl.col(r"^(target|pred)\d+$")
        .cast(pl.Float64)
        .fill_null(float("nan"))  # unobserved = NaN
    )


def assert_same_rows(models, cols_by_h, atol=1e-4):
    """Every frame must contain the same observed rows (order irrelevant), with values equal up to atol.
    cols_by_h: {h: [columns]}; rows where any of those columns is NaN are ignored."""
    for h, cols in cols_by_h.items():

        def obs(df):
            sel = df.select("person_id", *[pl.col(c).cast(pl.Float64) for c in cols])
            for c in cols:
                sel = sel.filter(pl.col(c).is_not_nan())
            return sel.sort(pl.all())

        ref = obs(models[0])
        for i, df in enumerate(models[1:], 1):
            o = obs(df)
            assert o.height == ref.height, (
                f"model {i}: {o.height} rows vs {ref.height} at horizon {h}"
            )
            assert o["person_id"].equals(ref["person_id"]), (
                f"model {i}: different people at horizon {h}"
            )
            for c in cols:
                diff = (o[c] - ref[c]).abs().max()
                assert diff <= atol, (
                    f"model {i}: {c} differs by up to {diff:.2g} at horizon {h}"
                )


def evaluate(df, task, boot, metric="AUROC"):
    """df from combine(). Returns (results table, res, est); Lifecaster is the reference for all deltas."""
    keys = df.select("model", "type").unique(maintain_order=True).rows()
    models = [
        df.filter((pl.col("model") == m) & (pl.col("type") == t)) for m, t in keys
    ]
    res, est = boot(models)
    lo, hi = np.percentile(res, [2.5, 97.5], axis=0)
    d_lo, d_hi = np.percentile(res[:, :1] - res, [2.5, 97.5], axis=0)
    rows = []
    for m, (model, typ) in enumerate(keys):
        for j, h in enumerate(HORIZONS):
            ref = m == 0
            rows.append(
                {
                    "task": task,
                    "horizon": h,
                    "model": model,
                    "type": typ,
                    "n_people": models[m]
                    .filter(pl.col(f"target{h}").is_not_nan())
                    .height,
                    "metric": metric,
                    "metric_value": est[m, j],
                    "metric_CI_low": lo[m, j],
                    "metric_CI_high": hi[m, j],
                    "delta": None if ref else est[0, j] - est[m, j],
                    "delta_CI_low": None if ref else d_lo[m, j],
                    "delta_CI_high": None if ref else d_hi[m, j],
                }
            )
    return pl.DataFrame(rows), res, est


def save(name, df, task, boot, metric="AUROC", est_name="aucs"):
    """Write predictions, bootstrap draws, point estimates and the results table for one task."""
    df.write_csv(OUTPUT_FOLDER / f"{name}_preds.csv")
    results, res, est = evaluate(df, task, boot, metric)
    np.save(OUTPUT_FOLDER / f"{name}_bootstrap", res)
    np.save(OUTPUT_FOLDER / f"{name}_{est_name}", est)
    results.write_csv(OUTPUT_FOLDER / f"{name}_res.csv")
    return results, est


# Bootstrap


def person_bootstrap(models, stat, args, seed=42):
    """Person-level bootstrap. args[m, h]: precomputed inputs so that stat(w, *args[m, h]) is the metric
    with row weights w. Returns res (n_boot, models, horizons) and point estimates est (models, horizons)."""
    assert_same_rows(models, {h: [f"target{h}"] for h in HORIZONS})
    pids = [df["person_id"].to_numpy() for df in models]
    all_pid = np.unique(np.concatenate(pids))
    codes = [np.searchsorted(all_pid, x) for x in pids]  # row --> person, per frame
    n_p = all_pid.size

    est = np.array(
        [
            [stat(np.ones(len(df)), *args[m, h]) for h in HORIZONS]
            for m, df in enumerate(models)
        ]
    )
    rng = np.random.default_rng(seed)
    res = np.full((N_BOOT, len(models), len(HORIZONS)), np.nan)
    for b in tqdm(range(N_BOOT)):
        cnt = np.bincount(rng.integers(0, n_p, n_p), minlength=n_p)  # draw people
        for m in range(len(models)):
            w = cnt[codes[m]].astype(float)  # row weight = person's count
            for j, h in enumerate(HORIZONS):
                res[b, m, j] = stat(w, *args[m, h])
    return res, est


def col(df, name):
    return np.asarray(df[name], dtype=float)


def prep_auc(y, s):
    valid = ~(np.isnan(y) | np.isnan(s))
    o = np.argsort(s, kind="stable")
    o = o[valid[o]]  # drop NaN rows, keep order
    ss = s[o]
    starts = np.flatnonzero(np.r_[True, ss[1:] != ss[:-1]])  # tie-group starts
    return o, starts, y[o].astype(np.float64)


def auc_w(w, o, starts, ys):
    ws = w[o].astype(np.float64)
    Wp = np.add.reduceat(ws * ys, starts)  # positive weight per tie group
    Wn = np.add.reduceat(ws - ws * ys, starts)  # negative weight per tie group
    C = np.cumsum(Wn) - Wn  # negatives strictly below
    return (Wp * (C + 0.5 * Wn)).sum() / (Wp.sum() * Wn.sum())


def bootstrap_auc(models):
    args = {
        (m, h): prep_auc(col(df, f"target{h}"), col(df, f"pred{h}"))
        for m, df in enumerate(models)
        for h in HORIZONS
    }
    return person_bootstrap(models, auc_w, args)


def truncate(time, event, tau):
    beyond = time > tau
    return np.where(beyond, tau, time), np.where(beyond, 0, event)


def prep_c(t, e, s):
    o = np.argsort(-t, kind="stable")  # descending time
    r = np.unique(s, return_inverse=True)[1] + 1  # dense score ranks, 1-based
    return o, t[o], e[o].astype(np.bool_), r[o].astype(np.int64), int(r.max())


@njit(cache=True)
def cindex_w(w, o, t, e, r, R):
    """Weighted Harrell's C (sksurv convention). w: bootstrap counts per person."""
    tree = np.zeros(R + 1)  # Fenwick tree: weight by score rank
    tot = num = den = 0.0
    i, n = 0, t.size
    while i < n:
        j = i
        while j < n and t[j] == t[i]:  # tie group in time
            j += 1
        for k in range(i, j):  # censored at same time are comparable
            if not e[k]:
                wk = w[o[k]]
                x = r[k]
                while x <= R:
                    tree[x] += wk
                    x += x & -x
                tot += wk
        for k in range(i, j):  # events: count comparable pairs
            wk = w[o[k]]
            if e[k] and wk > 0:
                less = 0.0
                x = r[k] - 1
                while x > 0:
                    less += tree[x]
                    x -= x & -x
                leq = 0.0
                x = r[k]
                while x > 0:
                    leq += tree[x]
                    x -= x & -x
                num += wk * (less + 0.5 * (leq - less))  # concordant + ½ risk ties
                den += wk * tot
        for k in range(i, j):  # then insert the events
            if e[k]:
                wk = w[o[k]]
                x = r[k]
                while x <= R:
                    tree[x] += wk
                    x += x & -x
                tot += wk
        i = j
    return num / den


def bootstrap_c(models):
    args = {}
    for m, df in enumerate(models):
        t, e = col(df, "time"), np.asarray(df["event"]).astype(bool)
        for h in HORIZONS:
            args[m, h] = prep_c(*truncate(t, e, h * DAYS), col(df, f"pred{h}"))
    return person_bootstrap(models, cindex_w, args)


def r2_w(w, y, yhat):
    """Weighted out-of-sample R² (1 − SSE/SST); rows with NaN target or prediction are dropped."""
    v = ~(np.isnan(y) | np.isnan(yhat))
    w, y, yhat = w[v], y[v], yhat[v]
    ybar = (w * y).sum() / w.sum()
    return 1 - (w * (y - yhat) ** 2).sum() / (w * (y - ybar) ** 2).sum()


def bootstrap_r2(models):
    args = {
        (m, h): (col(df, f"target{h}"), col(df, f"pred{h}"))
        for m, df in enumerate(models)
        for h in HORIZONS
    }
    return person_bootstrap(models, r2_w, args)


# Shared registers

lpr_adaptrunc = pl.read_parquet(
    DATA / "lpr.parquet", columns=["person_id", "date_col", "aktionsdiagnose_adaptrunc"]
)
employment = (
    pl.read_parquet(DATA / "akm.parquet", columns=["person_id", "date_col", "socio13"])
    .filter(pl.col("socio13").str.starts_with("LAB_socio13_1"))
    .unique(subset=["person_id", "date_col"])
)
education = (
    pl.read_parquet(FPATH.DUMP_DIR / "education.parquet")
    .filter(pl.col("komp").is_in([1, 3, 7]))
    .filter(~pl.col("audd").is_in([0, 9999]))
)


# Mortality: Charlson and Elixhauser

# fmt: off
charlson = {
    "AIDS/HIV": ["B20", "B21", "B22", "B24"],
    "Cerebrovascular disease": [
        "G45", "G46", "H340", "I60", "I61", "I62", "I63", "I64", "I65", "I66", "I67", "I68", "I69"
    ],
    "Chronic pulmonary disease": [
        "I278", "I279", "J40", "J41", "J42", "J43", "J44", "J45", "J46", "J47", "J60", "J61", "J62", "J63", "J64",
        "J65", "J66", "J67", "J684", "J701", "J703"
    ],
    "Congestive heart failure": [
        "I099", "I110", "I130", "I132", "I255", "I420", "I425", "I426", "I427", "I428", "I429", "I43", "I50", "P290"
    ],
    "Dementia": ["F00", "F01", "F02", "F03", "F051", "G30", "G311"],
    "Diabetes (uncomplicated)": [
        "E100", "E101", "E106", "E108", "E109", "E110", "E111", "E116", "E118", "E119", "E120", "E121", "E126", "E128",
        "E129", "E130", "E131", "E136", "E138", "E139", "E140", "E141", "E146", "E148", "E149"
    ],
    "Diabetes (complicated)": [
        "E102", "E103", "E104", "E105", "E107", "E112", "E113", "E114", "E115", "E117", "E122", "E123", "E124", "E125",
        "E127", "E132", "E133", "E134", "E135", "E137", "E142", "E143", "E144", "E145", "E147"
    ],
    "Hemiplegia or paraplegia": [
        "G041", "G114", "G801", "G802", "G81", "G82", "G830", "G831", "G832", "G833", "G834", "G839"
    ],
    "Liver disease": [
        "B18", "K700", "K701", "K702", "K703", "K709", "K713", "K714", "K715", "K717", "K73", "K74", "K760", "K762",
        "K763", "K764", "K768", "K769", "Z944"
    ],
    "Liver failure": ["I850", "I859", "I864", "I982", "K704", "K711", "K721", "K729", "K765", "K766", "K767"],
    "Malignancies": [
        "C00", "C01", "C02", "C03", "C04", "C05", "C06", "C07", "C08", "C09", "C10", "C11", "C12", "C13", "C14", "C15",
        "C16", "C17", "C18", "C19", "C20", "C21", "C22", "C23", "C24", "C25", "C26", "C30", "C31", "C32", "C33", "C34",
        "C37", "C38", "C39", "C40", "C41", "C43", "C45", "C46", "C47", "C48", "C49", "C50", "C51", "C52", "C53", "C54",
        "C55", "C56", "C57", "C58", "C60", "C61", "C62", "C63", "C64", "C65", "C66", "C67", "C68", "C69", "C70", "C71",
        "C72", "C73", "C74", "C75", "C76", "C81", "C82", "C83", "C84", "C85", "C88", "C90", "C91", "C92", "C93", "C94",
        "C95", "C96", "C97"
    ],
    "Metastatic cancer": ["C77", "C78", "C79", "C80"],
    "Myocardial infarction": ["I21", "I22", "I252"],
    "Peptic ulcer disease": ["K25", "K26", "K27", "K28"],
    "Peripheral vascular disease": [
        "I70", "I71", "I731", "I738", "I739", "I771", "I790", "I792", "K551", "K558", "K559", "Z958", "Z959"
    ],
    "Renal disease": [
        "I120", "I131", "N032", "N033", "N034", "N035", "N036", "N037", "N052", "N053", "N054", "N055", "N056", "N057",
        "N18", "N19", "N250", "Z490", "Z491", "Z492", "Z940", "Z992"
    ],
    "Rheumatic disease": ["M05", "M06", "M315", "M32", "M33", "M34", "M351", "M353", "M360"],
}
# fmt: on

# fmt: off
elixhauser = {
    "AIDS/HIV": ["B20", "B21", "B22", "B24"],
    "Alcohol abuse": ["F10", "E52", "G621", "I426", "K292", "K700", "K703", "K709", "T51", "Z502", "Z714", "Z721"],
    "Cardiac arrhythmia": [
        "I441", "I442", "I443", "I456", "I459", "I47", "I48", "I49", "R000", "R001", "R008", "T821", "Z450", "Z950"
    ],
    "Blood loss anaemia": ["D500"],
    "Chronic pulmonary disease": [
        "I278", "I279", "J40", "J41", "J42", "J43", "J44", "J45", "J46", "J47", "J60", "J61", "J62", "J63", "J64",
        "J65", "J66", "J67", "J684", "J701", "J703"
    ],
    "Coagulopathy": ["D65", "D66", "D67", "D68", "D691", "D693", "D694", "D695", "D696"],
    "Congestive heart failure": [
        "I099", "I110", "I130", "I132", "I255", "I420", "I425", "I426", "I427", "I428", "I429", "I43", "I50", "P290"
    ],
    "Deficiency anaemia": ["D508", "D509", "D51", "D52", "D53"],
    "Depression": ["F204", "F313", "F314", "F315", "F32", "F33", "F341", "F412", "F432"],
    "Diabetes (uncomplicated)": [
        "E100", "E101", "E109", "E110", "E111", "E119", "E120", "E121", "E129", "E130", "E131", "E139", "E140", "E141",
        "E149"
    ],
    "Diabetes (complicated)": [
        "E102", "E103", "E104", "E105", "E106", "E107", "E108", "E112", "E113", "E114", "E115", "E116", "E117", "E118",
        "E122", "E123", "E124", "E125", "E126", "E127", "E128", "E132", "E133", "E134", "E135", "E136", "E137", "E138",
        "E142", "E143", "E144", "E145", "E146", "E147", "E148"
    ],
    "Drug abuse": ["F11", "F12", "F13", "F14", "F15", "F16", "F18", "F19", "Z715", "Z722"],
    "Fluid and electrolyte disorders": ["E222", "E86", "E87"],
    "Hypertension": ["I10", "I11", "I12", "I13", "I15"],
    "Hypothyroidism": ["E00", "E01", "E02", "E03", "E890"],
    "Liver disease": [
        "B18", "I85", "I864", "I982", "K70", "K711", "K713", "K714", "K715", "K717", "K72", "K73", "K74", "K760",
        "K762", "K763", "K764", "K765", "K766", "K767", "K768", "K769", "Z944"
    ],
    "Lymphoma": ["C81", "C82", "C83", "C84", "C85", "C88", "C96", "C900", "C902"],
    "Metastatic cancer": ["C77", "C78", "C79", "C80"],
    "Obesity": ["E66"],
    "Other neurologic disorders": [
        "G10", "G11", "G12", "G13", "G20", "G21", "G22", "G254", "G255", "G312", "G318", "G319", "G32", "G35", "G36",
        "G37", "G40", "G41", "G931", "G934", "R470", "R56"
    ],
    "Paralysis": ["G041", "G114", "G801", "G802", "G81", "G82", "G830", "G831", "G832", "G833", "G834", "G839"],
    "Peptic ulcer disease": ["K257", "K259", "K267", "K269", "K277", "K279", "K287", "K289"],
    "Peripheral vascular disease": [
        "I70", "I71", "I731", "I738", "I739", "I771", "I790", "I792", "K551", "K558", "K559", "Z958", "Z959"
    ],
    "Pulmonary circulation disorders": ["I26", "I27", "I280", "I288", "I289"],
    "Psychoses": ["F20", "F22", "F23", "F24", "F25", "F28", "F29", "F302", "F312", "F315"],
    "Renal disease": ["I120", "I131", "N18", "N19", "N250", "Z490", "Z491", "Z492", "Z940", "Z992"],
    "Rheumatoid arthritis/collage vascular diseases": [
        "L940", "L941", "L943", "M05", "M06", "M08", "M120", "M123", "M30", "M310", "M311", "M312", "M313", "M32",
        "M33", "M34", "M35", "M45", "M461", "M468", "M469"
    ],
    "Solid tumour without metastasis": [
        "C00", "C01", "C02", "C03", "C04", "C05", "C06", "C07", "C08", "C09", "C10", "C11", "C12", "C13", "C14", "C15",
        "C16", "C17", "C18", "C19", "C20", "C21", "C22", "C23", "C24", "C25", "C26", "C30", "C31", "C32", "C33", "C34",
        "C37", "C38", "C39", "C40", "C41", "C43", "C45", "C46", "C47", "C48", "C49", "C50", "C51", "C52", "C53", "C54",
        "C55", "C56", "C57", "C58", "C60", "C61", "C62", "C63", "C64", "C65", "C66", "C67", "C68", "C69", "C70", "C71",
        "C72", "C73", "C74", "C75", "C76", "C97"
    ],
    "Valvular disease": [
        "A520", "I05", "I06", "I07", "I08", "I091", "I098", "I34", "I35", "I36", "I37", "I38", "I39", "Q230", "Q231",
        "Q232", "Q233", "Z952", "Z953", "Z954"
    ],
    "Weight loss": ["E40", "E41", "E42", "E43", "E44", "E45", "E46", "R634", "R64"],
}
# fmt: on


def cci_score(df):
    return df.select(
        score=pl.col("Myocardial infarction")
        + pl.col("Congestive heart failure")
        + pl.col("Peripheral vascular disease")
        + pl.col("Cerebrovascular disease")
        + pl.col("Dementia")
        + pl.col("Chronic pulmonary disease")
        + pl.col("Rheumatic disease")
        + pl.col("Peptic ulcer disease")
        + pl.col("Liver disease")
        + pl.col("Diabetes (uncomplicated)")
        + 2 * pl.col("Hemiplegia or paraplegia")
        + 2 * pl.col("Renal disease")
        + 2 * pl.col("Malignancies")
        + 3 * pl.col("Liver failure")
        + 2 * pl.col("Diabetes (complicated)")
        + 6 * pl.col("Metastatic cancer")
        + 6 * pl.col("AIDS/HIV")
    )["score"]


death = pl.read_parquet(DATA / "outcomes_benchmark" / "Death.parquet")
lpr = lpr_adaptrunc.join(death, on="person_id")


def icd_events(source, groups):
    return {
        k: source.filter(starts_with_any("aktionsdiagnose_adaptrunc", "HEA_ICD10_D", v))
        for k, v in groups.items()
    }


cci = icd_events(lpr, charlson)
elix = icd_events(lpr, elixhauser)

outputs = {
    ("Charlson", "Random forest"): {},
    ("Charlson", "Point score"): {},
    ("Elixhauser", "Random forest"): {},
    ("Elixhauser", "Comorbidity count"): {},
}
for h in HORIZONS:
    rows_h = make_rows(death, h)

    F = ever_before(rows_h, cci)
    outputs["Charlson", "Random forest"][h] = predict_rows(
        F, list(charlson), h, model=RandomForestClassifier(random_state=42)
    )
    outputs["Charlson", "Point score"][h] = predict_rows(
        F, list(charlson), h, score=cci_score
    )

    F = ever_before(rows_h, elix)
    outputs["Elixhauser", "Random forest"][h] = predict_rows(
        F, list(elixhauser), h, model=RandomForestClassifier(random_state=42)
    )
    outputs["Elixhauser", "Comorbidity count"][h] = predict_rows(
        F, list(elixhauser), h, score=lambda X: X.sum_horizontal()
    )

dm = load_preds("Death")
save("mortality", combine(dm, outputs), "Mortality", bootstrap_auc)


# Stroke in non-valvular AF: CHA2DS2-VASc

NVAF_stroke = pl.read_parquet(DATA / "outcomes_benchmark" / "NVAF_stroke.parquet")
lpr = lpr_adaptrunc.join(NVAF_stroke, on="person_id")
lmdb = pl.read_parquet(
    DATA / "lmdb.parquet", columns=["person_id", "date_col", "atc"]
).join(NVAF_stroke, on="person_id")


def cha2ds2vasc_components(lpr, lmdb, info):
    ICD, ATC = "HEA_ICD10_D", "HEA_atc_"
    diag = "aktionsdiagnose_adaptrunc"

    # C: heart failure diagnosis followed by a loop diuretic (C03C)
    C = (
        lpr.filter(starts_with_any(diag, ICD, ["I110", "I42", "I50", "J819"]))
        .join(lmdb.filter(pl.col("atc").str.starts_with(f"{ATC}C03C")), on="person_id")
        .filter(pl.col("date_col_right") >= pl.col("date_col"))
        .select("person_id", date_col=pl.col("date_col_right"))
    )

    # H1: >= 2 antihypertensive classes dispensed within 365 days
    # fmt: off
    classes = {
        "adreneric_blockers": ["C02A", "C02B", "C02C"],
        "nonloop_diuretics": [
            "C02DA", "C02L", "C03A", "C03B", "C03D", "C03E", "C03X", "C07C", "C07D", "C08G", "C09BA", "C09DA", "C09XA52"
        ],
        "vasodilators": ["C02DB", "C02DD", "C02DG", "C04", "C05"],
        "calcium_channel_blockers": ["C07F", "C08", "C09BB", "C09DB"],
        "renin_angiotensis": ["C09"],
    }
    # fmt: on
    H1 = (
        lmdb.with_columns(
            **{c: starts_with_any("atc", ATC, codes) for c, codes in classes.items()}
        )
        .filter(pl.any_horizontal(list(classes)))
        .sort("person_id", "date_col")
        .with_columns(
            [
                pl.when(pl.col(c))
                .then(pl.col("date_col"))
                .forward_fill()
                .over("person_id")
                .alias(f"_{c}")
                for c in classes
            ]
        )
        .filter(
            pl.sum_horizontal(
                [
                    (pl.col("date_col") - pl.col(f"_{c}"))
                    .dt.total_days()
                    .le(365)
                    .fill_null(False)
                    for c in classes
                ]
            )
            >= 2
        )
        .select("person_id", "date_col")
    )
    # H2: hypertension diagnosis
    H2 = lpr.filter(
        starts_with_any(diag, ICD, ["I10", "I11", "I12", "I13", "I14", "I15"])
    )
    H = pl.concat(
        [
            H1.with_columns(pl.col("date_col").cast(pl.Datetime("ns"))),
            H2.select("person_id", pl.col("date_col").cast(pl.Datetime("ns"))),
        ]
    )

    # A2 / A: dates of turning 75 / 65
    A2 = info.select("person_id", pl.col("date_col").dt.offset_by("75y"))
    A = info.select("person_id", pl.col("date_col").dt.offset_by("65y"))

    # D: diabetes diagnosis or antidiabetic drug (A10)
    D = pl.concat(
        [
            lpr.filter(
                starts_with_any(diag, ICD, ["E10", "E11", "E12", "E13", "E14"])
            ).select("person_id", pl.col("date_col").cast(pl.Datetime("ns"))),
            lmdb.filter(pl.col("atc").str.starts_with(f"{ATC}A10")).select(
                "person_id", pl.col("date_col").cast(pl.Datetime("ns"))
            ),
        ]
    )

    # S2: stroke / TIA / thromboembolism
    S2 = lpr.filter(
        starts_with_any(diag, ICD, ["G458", "G459", "I26", "I63", "I64", "I74"])
    )

    # V: vascular disease
    V = lpr.filter(
        starts_with_any(diag, ICD, ["I21", "I22", "I700", "I702", "I708", "I709"])
    )

    return {"C": C, "H": H, "A2": A2, "D": D, "S2": S2, "V": V, "A": A}


CHADS_COLS = ["C", "H", "A2", "D", "S2", "V", "A", "Sc"]


def cha2ds2vasc_score(X):
    """Published weights: 2 for age >= 75 and stroke, 1 otherwise; age 65-74 only counts when not >= 75."""
    return X.select(
        pl.col("C")
        + pl.col("H")
        + 2 * pl.col("A2")
        + pl.col("D")
        + 2 * pl.col("S2")
        + pl.col("V")
        + pl.col("A") * (1 - pl.col("A2"))
        + pl.col("Sc")
    ).to_series()


chads_events = cha2ds2vasc_components(lpr, lmdb, info)
sex = info.select("person_id", Sc=pl.col("female").str.contains("1").cast(pl.Int8))

CHADS = r"CHA$_2$DS$_2$-VASc"
outputs = {(CHADS, "Random forest"): {}, (CHADS, "Point score"): {}}
for h in HORIZONS:
    rows_h = make_rows(NVAF_stroke, h)
    F = ever_before(rows_h, chads_events).join(
        sex, on="person_id", how="left", maintain_order="left"
    )
    outputs[CHADS, "Random forest"][h] = predict_rows(
        F, CHADS_COLS, h, model=RandomForestClassifier(random_state=42)
    )
    outputs[CHADS, "Point score"][h] = predict_rows(
        F, CHADS_COLS, h, score=cha2ds2vasc_score
    )

dm = load_preds("NVAF_stroke")
save("stroke", combine(dm, outputs), "Stroke", bootstrap_auc)


# Fertility: parity progression

fer = pl.read_parquet(DATA / "outcomes_benchmark" / "fertility.parquet")

births = (
    pl.read_parquet(DATA / "family_births_deaths.parquet")
    .filter(
        pl.col("event").str.contains("Birth")
        & (pl.col("relation") == "DEM_relation_Child")
    )
    .join(fer, on="person_id", how="semi")
)
parity = (
    births.group_by("person_id", "date_col")
    .agg(n=pl.len())  # twins = one date, n = 2
    .sort("person_id", "date_col")
    .select(
        "person_id",
        "date_col",
        parity=pl.col("n").cum_sum().over("person_id"),
        parity_diff=(pl.col("date_col") - pl.col("date_col").shift(1))
        .over("person_id")
        .dt.total_days()
        / 365.25,
    )
)
family = (
    pl.read_parquet(
        FPATH.DUMP_DIR / "bef.parquet",
        columns=["person_id", "referencetid", "familie_id", "familie_type"],
    )
    .rename({"referencetid": "date_col"})
    .join(fer, on="person_id", how="semi")
    .sort("person_id", "date_col")
    .unique(
        subset=["person_id", "familie_id", "familie_type"],
        keep="first",
        maintain_order=True,
    )
    .with_columns(family_start=pl.col("date_col").min().over("familie_id"))
    .drop("familie_id")
)

FER_COLS = [
    "birthyear",
    "age",
    "parity",
    "parity_diff",
    "familie_type",
    "family_duration",
    "index_year",
]


def fertility_features(rows_h):
    return latest_before(latest_before(rows_h, parity), family).with_columns(
        pl.col("parity").fill_null(0),  # no births yet = 0
        family_duration=(
            pl.col("predict_date") - pl.col("family_start")
        ).dt.total_days()
        / 365.25,
        index_year=pl.col("predict_date").dt.year(),
    )


outputs = {("Parity progression", "Random forest"): {}}
for h in HORIZONS:
    F = fertility_features(make_rows(fer, h))
    outputs["Parity progression", "Random forest"][h] = predict_rows(
        F, FER_COLS, h, model=RandomForestClassifier(random_state=42)
    )

dm = load_preds("fertility")
save("fertility", combine(dm, outputs), "Fertility", bootstrap_auc)


# Violent reoffending: OxRec

oxrec = pl.read_parquet(DATA / "outcomes_benchmark" / "oxrec.parquet")

sex = info.select("person_id", "female")
birthday = info.select("person_id", birthday=pl.col("date_col"))
immigrant = pl.read_parquet(
    DATA / "background.parquet", columns=["person_id", "ie_type"]
)

VIOLENT_CODES = ["11", "12", "1312", "1380"]
jail_state = (
    pl.read_parquet(FPATH.DUMP_DIR / "sentences.parquet")
    .cast({"ind_ger7": pl.Int64})
    .cast({"ind_ger7": pl.String})
    .filter(
        (pl.col("ind_fgslkod") == 5)
        & ((pl.col("ind_overfkod") != "X") | pl.col("ind_overfkod").is_null())
    )
    .filter(pl.col("ind_loesldto") >= pl.date(2010, 1, 1))
    .select(
        "person_id",
        date_col=pl.col("ind_loesldto"),
        violent_index=pl.any_horizontal(
            pl.col("ind_ger7").str.starts_with(code) for code in VIOLENT_CODES
        ),
        duration=(pl.col("ind_loesldto") - pl.col("ind_fgsldto")).dt.total_days()
        / 30.44,
    )
)
# fmt: off
CONVICTION_TYPES = [1, 2, 3, 4, 5, 6, 8, 12, 13, 15, 19, 20, 21, 81, 82, 83, 84, 86, 88, 14, 18, 70, 80, 60, 89, 90]
# fmt: on
violent = pl.read_parquet(DATA / "decisions.parquet").filter(
    starts_with_any("ger7_adaptrunc", "SOC_ger7_", VIOLENT_CODES)
    & pl.col("afgtypko").is_in([f"SOC_afgtypko_{i}" for i in CONVICTION_TYPES])
)
marital = pl.read_parquet(DATA / "marital_status.parquet")
ind = (
    pl.read_parquet(
        DATA / "ind.parquet",
        columns=["person_id", "date_col", "binned_grouped_dispon_13"],
    )
    .join(oxrec, on="person_id", how="semi")
    .with_columns(pl.col("binned_grouped_dispon_13").str.slice(15).cast(pl.Int32))
)

psyk = (
    pl.read_parquet(FPATH.DUMP_DIR / "psychiatric_admissions.parquet")
    .drop("dato_slut")
    .cast({"dato_start": pl.Datetime("us")})
    .filter(pl.col("aktionsdiagnose").str.starts_with("DF"))
)
lpr_psych = pl.read_parquet(
    FPATH.DUMP_DIR / "lpr_psych.parquet",
    columns=["person_id", "aktionsdiagnose", "dato_start"],
).filter(pl.col("aktionsdiagnose").str.starts_with("DF"))
psych = (
    pl.concat((psyk, lpr_psych))
    .join(oxrec, on="person_id", how="semi")
    .select(
        "person_id",
        "aktionsdiagnose",
        date_col=pl.col("dato_start").cast(pl.Datetime("ns")),
    )
)
diag = pl.col("aktionsdiagnose")

ox_events = {
    "violent": violent.select("person_id", "date_col"),
    "employment": employment.join(oxrec, on="person_id", how="semi").select(
        "person_id", "date_col"
    ),
    "alcohol": psych.filter(diag.str.starts_with("DF10")),
    "drug": psych.filter(starts_with_any("aktionsdiagnose", "DF", range(11, 20))),
    "mental": psych.filter(~diag.str.starts_with("DF1")),
    "severe": psych.filter(starts_with_any("aktionsdiagnose", "DF", range(20, 32))),
    "child": psych.filter(starts_with_any("aktionsdiagnose", "DF", range(80, 99))),
}
edu_ox = education.join(oxrec, on="person_id", how="semi")


def oxrec_features(rows_h):
    X = (
        rows_h.join(
            person_table(sex), on="person_id", how="left", maintain_order="left"
        )
        .join(person_table(birthday), on="person_id", how="left", maintain_order="left")
        .join(
            person_table(immigrant), on="person_id", how="left", maintain_order="left"
        )
        .with_columns(age=calc_ages("predict_date"))
        .drop("birthday")
    )
    X = latest_before(
        X, jail_state
    )  # the release on predict_date is the index sentence
    X = latest_before(X, marital)
    X = latest_before(X, ind)
    X = edu_years(X, edu_ox)
    X = ever_before(X, ox_events)
    return X.with_columns(
        pl.col("female").str.contains("1").cast(pl.Int8),
        pl.col("ie_type").str.contains("1").fill_null(False).cast(pl.Int8),
        pl.col("civst").str.contains("G").fill_null(False).cast(pl.Int8),
        pl.col("violent_index").cast(
            pl.Int8
        ),  # null = no prior sentence -> NaN for the RF
        pl.col("binned_grouped_dispon_13").fill_null(0),
    )


def oxrec_score(X):
    """OxRec linear predictor with the published coefficients."""
    return X.select(
        sex=-0.6820 * pl.col("female").cast(pl.Int8),
        age=-0.0348 * pl.col("age"),
        immigrant=-0.0348 * (1 - pl.col("ie_type").cast(pl.Int8)),
        duration=pl.when(pl.col("duration") < 6)
        .then(0)
        .when(pl.col("duration") < 12)
        .then(-0.1580)
        .when(pl.col("duration") < 24)
        .then(-0.3738)
        .otherwise(-0.5832),
        violent_index=0.4231 * pl.col("violent_index").cast(pl.Int8),
        violent=0.8812 * pl.col("violent").cast(pl.Int8),
        civst=0.0801 * (1 - pl.col("civst").cast(pl.Int8)),
        edu_exp=pl.when(pl.col("edu_exp") < 9)
        .then(0)
        .when(pl.col("edu_exp") < 12)
        .then(-0.1838)
        .otherwise(-0.4282),
        employment=-0.3915 * pl.col("employment").cast(pl.Int8),
        income=pl.when(pl.col("binned_grouped_dispon_13") == 0)
        .then(0.5251)
        .when(pl.col("binned_grouped_dispon_13") < 20)
        .then(0.5176)
        .when(pl.col("binned_grouped_dispon_13") < 80)
        .then(0.3712)
        .otherwise(0.4509),
        alcohol=0.3447 * pl.col("alcohol"),
        drug=0.4117 * pl.col("drug"),
        mental=pl.max_horizontal(0.0864 * pl.col("mental"), 0.0864 * pl.col("child")),
        severe=0.0953 * pl.col("severe"),
    ).sum_horizontal()


OX_COLS = [
    "female",
    "age",
    "ie_type",
    "violent_index",
    "duration",
    "civst",
    "binned_grouped_dispon_13",
    "edu_exp",
    *ox_events,
]

outputs = {("OxRec", "Random forest"): {}, ("OxRec", "Cox model"): {}}
for h in HORIZONS:
    F = oxrec_features(make_rows(oxrec, h))
    outputs["OxRec", "Random forest"][h] = predict_rows(
        F, OX_COLS, h, model=RandomForestClassifier(random_state=42)
    )
    outputs["OxRec", "Cox model"][h] = predict_rows(F, OX_COLS, h, score=oxrec_score)

dm = load_preds("oxrec")
save("crime", combine(dm, outputs), "Violent reoffending", bootstrap_auc)


# Cardiovascular disease: Lifecaster C-index vs the published SCORE2 C-index

cvd2014 = pl.read_parquet(DATA / "outcomes_benchmark" / "cvd2014.parquet")
preds = load_preds("cvd2014")
periods = pl.read_parquet(DATA / "cohort" / "periods.parquet")

cvd = (
    preds.join(cvd2014, on="person_id")
    .sort("outcome")
    .join_asof(
        periods.sort("event_start_date").cast({"event_start_date": pl.Datetime("us")}),
        left_on="censor",
        right_on="event_start_date",
        by="person_id",
    )
    .with_columns(
        event=(
            pl.col("outcome").is_not_null()
            & (pl.col("outcome") <= pl.col("event_final_date"))
        ).cast(pl.Int8)
    )
    .with_columns(
        stop=pl.when(pl.col("event") == 1)
        .then(pl.col("outcome"))
        .otherwise(pl.col("event_final_date"))
    )
    .with_columns(time=(pl.col("stop") - pl.date(2014, 1, 1)).dt.total_days())
)

results, res, est = evaluate(
    combine(cvd, {}), "Cardiovascular disease", bootstrap_c, metric="C-index"
)
score2 = {
    "task": "Cardiovascular disease",
    "horizon": 10,
    "model": "SCORE2",
    "type": "Published",
    "n_people": 8385,
    "metric": "C-index",
    "metric_value": 0.727,
    "metric_CI_low": None,
    "metric_CI_high": None,
    "delta": est[0, HORIZONS.index(10)] - 0.727,
    "delta_CI_low": None,
    "delta_CI_high": None,
}
pl.concat([results, pl.DataFrame([score2])], how="vertical_relaxed").write_csv(
    OUTPUT_FOLDER / "cvd_res.csv"
)


# Log-earnings: Mincer equation

log_earnings = pl.read_parquet(DATA / "outcomes_benchmark" / "log_earnings.parquet")

akm_le = employment.join(log_earnings, on="person_id", how="semi")
edu_le = education.join(log_earnings, on="person_id", how="semi")
income = (
    pl.read_parquet(
        FPATH.DUMP_DIR / "income.parquet",
        columns=["person_id", "referencetid", "perindkialt_13"],
    )
    .rename({"referencetid": "date_col", "perindkialt_13": "income"})
    .filter(pl.col("income") > 0)
    .with_columns(pl.col("income").log())
    .join(log_earnings, on="person_id", how="semi")
)
sex = info.select("person_id", female=pl.col("female").str.slice(-1, 1).cast(pl.Int8))


def mincer_features(rows_h):
    X = rows_h.join(sex, on="person_id", how="left", maintain_order="left")
    X = edu_years(X, edu_le)
    X = count_before(X, akm_le, "job_exp")  # years with an employment record
    X = latest_before(X, income)  # latest log income
    return X.with_columns(
        pl.col("income").fill_null(0), job_exp_squared=pl.col("job_exp") ** 2
    )


MINCER_COLS = [
    "female",
    "edu_exp",
    "job_exp",
    "job_exp_squared",
]  # classic Mincer equation
ALL_COLS = [*MINCER_COLS, "income"]

outputs = {
    ("Mincer", "Random forest"): {},
    ("Mincer", "OLS"): {},
    ("Mincer + last earnings", "Random forest"): {},
    ("Mincer + last earnings", "OLS"): {},
}
for h in HORIZONS:
    F = mincer_features(
        make_rows(log_earnings, h, target=pl.col("outcome"))
    )  # continuous target
    outputs["Mincer", "Random forest"][h] = predict_rows(
        F, MINCER_COLS, h, model=RandomForestRegressor(random_state=42)
    )
    outputs["Mincer + last earnings", "Random forest"][h] = predict_rows(
        F, ALL_COLS, h, model=RandomForestRegressor(random_state=42)
    )
    outputs["Mincer", "OLS"][h] = predict_rows(
        F, MINCER_COLS, h, model=LinearRegression()
    )
    outputs["Mincer + last earnings", "OLS"][h] = predict_rows(
        F, ALL_COLS, h, model=LinearRegression()
    )

dm = load_preds("log_earnings")
save(
    "earnings",
    combine(dm, outputs),
    "Log-earnings",
    bootstrap_r2,
    metric=r"$R^2$",
    est_name="r2s",
)


# Combined table for Figure 2

pl.concat(
    [
        pl.read_csv(path).cast(
            {
                "delta": pl.Float64,
                "delta_CI_low": pl.Float64,
                "delta_CI_high": pl.Float64,
            }
        )
        for path in OUTPUT_FOLDER.glob("*_res.csv")
    ]
).write_csv(OUTPUT_FOLDER / "fig2.csv")
