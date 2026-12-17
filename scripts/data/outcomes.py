"""Builds the outcome cohorts for finetuning, one file per outcome in
lifecaster_data/outcomes/ (the outcome_dir in configs/finetune.yaml).

Each outcome is a person's first matching event in a source (a diagnosis, drug,
grade, conviction, ...). Per year from 2010 to 2023, every positive gets one control
of the same birthyear who is observed at that date (see outcomes_common.get_cohort).
Prefixes name the domain: HEA (health), LAB (labour), EDU (education),
DEM (demographics) and SOC (social conditions).

Run after prep_structured.py and before outcomes_benchmark.py."""

import os

os.environ["POLARS_MAX_THREADS"] = "8"
os.environ["RAYON_NUM_THREADS"] = "8"

import polars as pl
from outcomes_common import DATA, GUILTY, fullpop, get_cohort, get_positives

from lifecaster.paths import FPATH

OUTCOMES = DATA / "outcomes"  # outcome_dir in configs/finetune.yaml
OUTCOMES.mkdir(exist_ok=True)

gender = pl.read_parquet(
    DATA / "background.parquet",
    columns=["person_id", "female"],
)
women = fullpop.join(
    gender.filter(pl.col("female") == "DEM_female_1"), on="person_id", how="semi"
)
men = fullpop.join(
    gender.filter(pl.col("female") == "DEM_female_0"), on="person_id", how="semi"
)


def save_outcome(task, positives, pop=fullpop):
    """Build the cohort from each person's first event in `positives` and save it"""
    print(f"***** {task} *****")
    cohort = get_cohort(get_positives(positives), pop)
    cohort = cohort.select("person_id", "censor", "outcome", "predict")
    cohort.write_parquet(OUTCOMES / f"{task}.parquet")
    print()


def starts_with(col, codes, prefix=""):
    return pl.any_horizontal(pl.col(col).str.starts_with(prefix + c) for c in codes)


def last(col):
    """Last `_`-separated part of a token, e.g. the grade in "EDU_grade_12" """
    return pl.col(col).str.split("_").list[-1]


# Health

# LPR (ICD-10 codes)
LPR = {
    # Cancer
    "Any-cancer": ["C"],
    "Breast-cancer": ["C50"],
    "Lung-cancer": ["C34"],
    "Colorectal-cancer": ["C18", "C19", "C20"],
    "Prostate-cancer": ["C61"],
    "Pancreatic-cancer": ["C25"],
    "Melanoma-cancer": ["C43"],
    # Cardiovascular & metabolic
    "Myocardial-infarction": ["I21"],
    "Stroke": ["I61", "I63", "I64", "G45"],
    "Heart-failure": ["I50"],
    "AF-Arrhythmia": ["I47", "I48", "I49"],
    "Type2-diabetes": ["E11"],
    "Hypertension": ["I10", "I11", "I12", "I13", "I15"],
    "Obesity": ["E66"],
    # Neurological & cognitive
    "Alzheimers": ["G30"],
    "Parkinsons": ["G20"],
    "Multiple-Sclerosis": ["G35"],
    "Epilepsy": ["G40", "G41"],
    "Dementia": ["F00", "F01", "F02", "F03"],
    # Respiratory
    "COPD": ["J44"],
    "Asthma": ["J45", "J46"],
    "Pneumonia": ["J12", "J13", "J14", "J15", "J16", "J18"],
    # Musculoskeletal
    "Osteoprosis": ["M80", "M81", "M82", "M83"],
    "Arthritis": ["M05", "M06"],
    "Hip-fracture": ["S720", "S721", "S722"],
    # Other organ systems
    "Chronic-kidney-disease": ["N18"],
    "Liver-cirrhosis-and-chronic-liver-failure": ["K70", "K71", "K72", "K74", "K76"],
    "Crohns-disease": ["K50"],
    "Ulcerative-colitis": ["K51"],
    "Sleep-disorder": ["F51", "G47"],
}
lpr = pl.read_parquet(
    DATA / "lpr.parquet",
    columns=["person_id", "date_col", "aktionsdiagnose_adaptrunc"],
)
pops = {"Breast-cancer": women, "Prostate-cancer": men}
for name, codes in LPR.items():
    df = lpr.filter(starts_with("aktionsdiagnose_adaptrunc", codes, "HEA_ICD10_D"))
    save_outcome(f"HEA_lpr_{name}", df, pops.get(name, fullpop))
del lpr

# LMDB (ATC codes)
LMDB = {
    "Antidepressants": ["N06A"],
    "ADHD": ["N06BA"],
    "Antipsychotics": ["N05A"],
    "Anxiolytika-benzodiazepines": ["N05B", "N05C"],
    "Opioids": ["N02A"],
    "Antiepileptics": ["N03A"],
    "Antidementia": ["N06D"],
    "Antidiabetes": ["A10"],
    "Statins-lipids": ["C10"],
    "Antihypertensives": ["C02", "C03", "C07", "C08", "C09"],
    "Anticoagulants": ["B01A"],
    "Inhalers": ["R03"],
    "Osteoporosis": ["M05B"],
    "Erectile-dysfunction": ["G04BE"],
    "Hormonal-contraceptives": ["G03A"],
    "Hormone-replacement-therapy": ["G03C", "G03F"],
    "Immunosuppressants": ["L04A"],
}
lmdb = pl.read_parquet(
    DATA / "lmdb.parquet",
    columns=["person_id", "date_col", "atc"],
)
pops = {
    "Erectile-dysfunction": men,
    "Hormonal-contraceptives": women,
    "Hormone-replacement-therapy": women,
}
for name, codes in LMDB.items():
    df = lmdb.filter(starts_with("atc", codes, "HEA_atc_"))
    save_outcome(f"HEA_lmdb_{name}", df, pops.get(name, fullpop))
del lmdb

# SYSI/SSSY (specialties)
SYGESIK = {
    "Psychiatry": ["24"],
    "Child-psychiatry": ["26"],
    "Psychologist": ["63"],
    "Gynaecologist": ["07"],
    "Ermatologist": ["04"],
    "ENT": ["21"],
    "Chiropractor-physio": ["53", "51", "61"],
}
sygesik = pl.read_parquet(
    DATA / "sygesik.parquet",
    columns=["person_id", "date_col", "speciale_adaptrunc"],
)
pops = {"Gynaecologist": women}
for name, codes in SYGESIK.items():
    df = sygesik.filter(starts_with("speciale_adaptrunc", codes, "HEA_speciale_"))
    save_outcome(f"HEA_sygesik_{name}", df, pops.get(name, fullpop))
del sygesik

# Death
lifelines = pl.read_parquet(
    DATA / "cohort" / "lifelines.parquet",
    columns=["person_id", "event_final_date", "event_cause_final"],
).rename({"event_final_date": "date_col"})
save_outcome(
    "HEA_lifelines_Death",
    lifelines.filter(pl.col("event_cause_final").str.starts_with("Doed")),
)

# Labour

# AKM
AKM = {
    "First-labour": ("socio13", "LAB_socio13_1"),
    "Self-employed": ("socio13", "LAB_socio13_11"),
    "Unemployment": ("socio13", "LAB_socio13_210"),
    "Disability-pension": ("socio13", "LAB_socio13_321"),
    "Cash-benefits": ("socio13", "LAB_socio13_330"),
    "Managers": ("disco08_alle_indk_13", "LAB_disco08_1"),
    "Professionals": ("disco08_alle_indk_13", "LAB_disco08_2"),
    "Technicans": ("disco08_alle_indk_13", "LAB_disco08_3"),
    "Clerks": ("disco08_alle_indk_13", "LAB_disco08_4"),
}
akm = pl.read_parquet(
    DATA / "akm.parquet",
    columns=["person_id", "date_col", "socio13", "disco08_alle_indk_13"],
)
for name, (column, code) in AKM.items():
    save_outcome(f"LAB_akm_{name}", akm.filter(pl.col(column).str.starts_with(code)))
del akm

# AMRUN
status = "LAB_soc_status_kode_"
AMRUN = {
    "Employment": ("soc_status_kode", [status + "1"]),
    "Unemployment": ("soc_status_kode", [status + "2"]),
    "Outside-employment": (
        "soc_status_kode",
        [
            status + c
            for c in ["31", "32", "33", "34", "35", "36", "37", "38", "39", "4"]
        ],
    ),
    "Disability-pension": ("soc_status_kode", [status + "411"]),
    "Sick-leave": (
        "fravaer_besk_kode_nullified",
        ["LAB_fravaer_besk_kode_nullified_2"],
    ),
    "Maternity-leave": (
        "fravaer_besk_kode_nullified",
        ["LAB_fravaer_besk_kode_nullified_3"],
    ),
    "Flex-job": ("stoette_besk_kode_nullified", ["LAB_stoette_besk_kode_nullified_3"]),
    "Working-student": ("udd_besk_kode_nullified", ["LAB_udd_besk_kode_nullified_1"]),
}
amrun = pl.scan_parquet(DATA / "amrun.parquet")
for name, (column, codes) in AMRUN.items():
    df = amrun.select("person_id", "date_col", column).filter(
        starts_with(column, codes)
    )
    save_outcome(f"LAB_amrun_{name}", df.collect())
del amrun

# IND (income percentiles and assets)
ind = pl.scan_parquet(DATA / "ind.parquet")
for name, column in [("disposable", "dispon_13"), ("wage", "loenmv_13")]:
    df = ind.select("person_id", "date_col", col := f"binned_grouped_{column}")
    top10 = [f"LAB_{column}_Q{q}" for q in range(90, 100)]
    save_outcome(f"LAB_ind_Top10-{name}", df.filter(pl.col(col).is_in(top10)).collect())
    save_outcome(f"LAB_ind_Top1-{name}", df.filter(pl.col(col) == top10[-1]).collect())

assets = (
    pl.scan_parquet(FPATH.DUMP_DIR / "ind.parquet")
    .select("person_id", "assets", date_col="referencetid")
    .collect()
)
save_outcome("LAB_ind_Millionare", assets.filter(pl.col("assets") > 1_000_000))
save_outcome("LAB_ind_10-Millionare", assets.filter(pl.col("assets") > 10_000_000))
save_outcome("LAB_ind_Debt", assets.filter(pl.col("assets") < 0))
save_outcome("LAB_ind_Major-debt", assets.filter(pl.col("assets") <= -1_000_000))

# Education


def grade_outcomes(prefix, grades, gpa):
    """Highest/failing grade and above-average GPA, among people with grades"""
    subpop = fullpop.join(grades, on="person_id", how="semi")
    above_average = (
        grades.sort("date_col")
        .group_by("person_id")
        .agg(pl.col("date_col").first(), gpa=gpa)
        .filter(pl.col("gpa") >= 7)
    )
    save_outcome(
        f"{prefix}_Highest-grade", grades.filter(pl.col("num_grade") == 12), subpop
    )
    save_outcome(
        f"{prefix}_Failing-grade", grades.filter(pl.col("num_grade") < 2), subpop
    )
    save_outcome(f"{prefix}_Above-average-GPA", above_average, subpop)


# Primary school grades
grades = (
    pl.read_parquet(DATA / "primary_school_grades.parquet")
    .filter(pl.col("grade").is_not_null())
    .with_columns(num_grade=last("grade").cast(pl.Int8))
)
grade_outcomes("EDU_primary", grades, pl.col("num_grade").mean())

# High school grades, GPA weighted by course level
grades = (
    pl.read_parquet(DATA / "high_school_grades.parquet")
    .filter(pl.col("grade").is_not_null())
    .with_columns(
        num_grade=last("grade").cast(pl.Int8),
        mult=pl.col("course_level")
        .str.slice(-1, 1)
        .replace_strict(
            {"A": 2.0, "B": 1.5, "C": 1.0, "-": 1.0}, return_dtype=pl.Float32
        ),
    )
)
gpa = (pl.col("num_grade") * pl.col("mult")).sum() / pl.col("mult").sum()
grade_outcomes("EDU_high", grades, gpa)

# Higher education grades, GPA weighted by ECTS
grades = (
    pl.read_parquet(FPATH.DUMP_DIR / "higher_ed_grades.parquet")
    .filter(pl.col("grade").is_not_null())
    .with_columns(
        date_col="bedommelsesdato",
        num_grade=pl.col("grade").cast(pl.Int8, strict=False),
    )
)
gpa = (pl.col("num_grade") * pl.col("ects")).sum() / pl.col("ects").sum()
grade_outcomes("EDU_higher", grades, gpa)

# Diploma grades
grades = pl.read_parquet(DATA / "diploma_grades.parquet").with_columns(
    last("grade_7_scale").cast(pl.Float32, strict=False) / 10
)
above_average = (
    grades.sort("date_col")
    .group_by("person_id")
    .agg(pl.col("date_col").first(), pl.col("grade_7_scale").first())
    .filter(pl.col("grade_7_scale") >= 7)
)
save_outcome(
    "EDU_diploma_Above-average-GPA",
    above_average,
    fullpop.join(grades, on="person_id", how="semi"),
)

# Enrollment
enrollment = pl.read_parquet(DATA / "enrollment.parquet")
ENROLLMENT = {
    "High-school": ["20"],
    "Vocational": ["30"],
    "Higher": ["40", "50", "60", "70"],
}
for name, codes in ENROLLMENT.items():
    df = enrollment.filter(starts_with("disced", codes, "EDU_disced_"))
    save_outcome(f"EDU_enrollment_{name}", df)

# Graduation
graduation = pl.read_parquet(DATA / "graduation.parquet")
save_outcome(
    "EDU_graduation_Dropout",
    graduation.filter(pl.col("audd") == "EDU_audd_0"),
    fullpop.join(graduation, on="person_id", how="semi"),
)

# Wellbeing (top or bottom three of ten bins)
wellbeing = pl.read_parquet(DATA / "wellbeing.parquet")
subpop = fullpop.join(wellbeing, on="person_id", how="semi")
good, bad = ["Q8", "Q9", "Q10"], ["Q1", "Q2", "Q3"]
for name, bins in [("Good", good), ("Bad", bad)]:
    overall = last("binned_wellbeing_overall_young").is_in(bins) | last(
        "binned_wellbeing_overall_old"
    ).is_in(bins)
    social = last("binned_wellbeing_social").is_in(bins)
    academic = last("binned_wellbeing_academic").is_in(bins)
    save_outcome(f"EDU_wellbeing_{name}-overall", wellbeing.filter(overall), subpop)
    save_outcome(f"EDU_wellbeing_{name}-social", wellbeing.filter(social), subpop)
    save_outcome(f"EDU_wellbeing_{name}-academic", wellbeing.filter(academic), subpop)

# National tests
tests = pl.read_parquet(DATA / "national_tests.parquet")
subpop = fullpop.join(tests, on="person_id", how="semi")
NATIONAL_TESTS = {"Top-score": [7], "Bottom-score": [1], "Above-average": [4, 5, 6, 7]}
for name, bins in NATIONAL_TESTS.items():
    df = tests.filter(pl.col("bin").is_in([f"EDU_dnt_bin_{b}" for b in bins]))
    save_outcome(f"EDU_national-tests_{name}", df, subpop)

# Absences
absences = pl.read_parquet(DATA / "absences.parquet").with_columns(
    illegal=last("dageulovfra").cast(pl.Int8),
    total=last("dageialtfra").cast(pl.Int8),
)
subpop = fullpop.join(absences, on="person_id", how="semi")
save_outcome("EDU_absences_High-absence", absences.filter(pl.col("total") > 5), subpop)
save_outcome(
    "EDU_absences_Illegal-absence",
    absences.filter(pl.col("illegal").is_not_null()),
    subpop,
)
save_outcome(
    "EDU_absences_High-illegal-absence", absences.filter(pl.col("illegal") > 5), subpop
)

# Demographics

# Marital status (divorce among the ever married)
marital = pl.read_parquet(DATA / "marital_status.parquet")
married = marital.filter(pl.col("civst") == "DEM_civst_G")
save_outcome(
    "DEM_marital_Marriage",
    marital.filter(pl.col("civst").str.starts_with("DEM_civst_G")),
)
save_outcome(
    "DEM_marital_Divorce",
    marital.filter(pl.col("civst").str.starts_with("DEM_civst_F")),
    fullpop.join(married, on="person_id", how="semi"),
)

# Migration
migration = pl.read_parquet(DATA / "migration.parquet")
save_outcome(
    "DEM_migration_Emigration",
    migration.filter(pl.col("event").str.starts_with("DEM_Udvandret")),
)

# Family births
family = pl.read_parquet(DATA / "family_births_deaths.parquet").filter(
    pl.col("event").str.contains("Birth")
)
save_outcome(
    "DEM_family_First-child",
    family.filter(pl.col("relation").str.starts_with("DEM_relation_Child")),
)

# Address change (as an adult); the major cities are Copenhagen, Aarhus, Aalborg
# and Odense
address = (
    pl.read_parquet(DATA / "address_change.parquet")
    .sort("date_col")
    .with_columns(prev=pl.col("kom").shift(1).over("person_id"))
)
address18 = (
    address.join(fullpop, on="person_id")
    .filter(pl.col("date_col") >= pl.col("birthday").dt.offset_by("18y"))
    .select(address.columns)
)
CITIES = {"Copenhagen": ["101"], "Major-city": ["101", "751", "851", "461"]}
for name, kom in CITIES.items():
    kom = [f"DEM_kom_{k}" for k in kom]
    lived = fullpop.join(
        address18.filter(pl.col("kom").is_in(kom)), on="person_id", how="semi"
    )
    leaving = pl.col("prev").is_in(kom) & ~pl.col("kom").is_in(kom)
    save_outcome(
        f"DEM_address_{name}-adult", address18.filter(pl.col("kom").is_in(kom))
    )
    leaving_name = (
        "Leaving-Copenhagen" if name == "Copenhagen" else "Leaving-major-city"
    )
    save_outcome(f"DEM_address_{leaving_name}-adult", address18.filter(leaving), lived)

# BEF updates (fm_mark 6: living on their own)
bef = (
    pl.read_parquet(
        FPATH.DUMP_DIR / "bef.parquet",
        columns=[
            "person_id",
            "referencetid",
            "statsb",
            "antboernf",
            "antpersf",
            "fm_mark",
            "familie_type",
        ],
    )
    .rename({"referencetid": "date_col"})
    .sort("date_col")
    .join(fullpop, on="person_id", how="semi")
)
own = pl.col("fm_mark") == 6
foreign = fullpop.join(
    bef.filter(~pl.col("statsb").is_in([5100, 5999, 5800, 0])),
    on="person_id",
    how="semi",
)
naturalized = (pl.col("statsb").shift(1).over("person_id") != 5100) & (
    pl.col("statsb") == 5100
)
save_outcome("DEM_bef_Naturalization", bef.filter(naturalized), foreign)
save_outcome("DEM_bef_Over-three-kids", bef.filter((pl.col("antboernf") >= 4) & own))
save_outcome("DEM_bef_Large-family", bef.filter((pl.col("antpersf") >= 5) & own))
save_outcome("DEM_bef_Moving-out", bef.filter(own))
single_parent = pl.col("familie_type").is_in([5, 9]) & (pl.col("antboernf") >= 1) & own
save_outcome("DEM_bef_Single-parent", bef.filter(single_parent))

# Social conditions (ger7 crime codes)

CRIMES = {
    "Penal": "1",
    "Sexual": "11",
    "Violent": "12",
    "Drug": "32",
    "Weapon": "34",
    "Financial": "36",
}
decisions = pl.read_parquet(DATA / "decisions.parquet")
charges = pl.read_parquet(DATA / "charges.parquet")
for name, code in CRIMES.items():
    crime = pl.col("ger7_adaptrunc").str.starts_with(f"SOC_ger7_{code}")
    conviction = crime & pl.col("afgtypko").is_in(GUILTY)
    save_outcome(f"SOC_decisions_{name}-conviction", decisions.filter(conviction))
    save_outcome(f"SOC_charges_{name}-charge", charges.filter(crime))

minor_charges = pl.read_parquet(DATA / "minor_charges.parquet")
save_outcome(
    "SOC_minor-charges_Penal-charge",
    minor_charges.filter(pl.col("ger7_adaptrunc").str.starts_with("SOC_ger7_1")),
)

# Jailing
jail = pl.read_parquet(DATA / "jail_parole_start.parquet")
for name, code in [("Remand-custody", "3"), ("Incarceration", "5")]:
    df = jail.filter(pl.col("fgslkod").str.starts_with(f"SOC_fgslkod_{code}"))
    save_outcome(f"SOC_jail_{name}", df)

# Out-of-home placements
ooh = pl.read_parquet(DATA / "out_of_home_placements.parquet")
OOH = {
    "Out-of-home-placement": ("haendelse", ["SOC_haendelse_0.0"]),
    "Consented": ("samtykke", ["SOC_samtykke_01"]),
    "Forced": ("samtykke", ["SOC_samtykke_02", "SOC_samtykke_03"]),
    "Foster-care": (
        "ansted_klas",
        [f"SOC_ansted_klas_{i:02}" for i in [1, 2, 3, 4, 5, 14, 15, *range(18, 31)]],
    ),
    "Instutution": ("ansted_klas", [f"SOC_ansted_klas_{i:02}" for i in range(7, 11)]),
    "Own-room": ("ansted_klas", ["SOC_ansted_klas_06"]),
}
for name, (column, codes) in OOH.items():
    save_outcome(f"SOC_ooh-placements_{name}", ooh.filter(pl.col(column).is_in(codes)))

# Preventative measures and drug treatment (any start)
preventative = pl.read_parquet(DATA / "preventative_measures_start.parquet")
save_outcome(
    "SOC_preventative-measures_Preventative-measures",
    preventative.filter(pl.col("pgf").str.starts_with("SOC_pgf_")),
)
drug = pl.read_parquet(DATA / "drug_treatment_start.parquet")
save_outcome(
    "SOC_drug-treatment_Drug-treatment",
    drug.filter(pl.col("start_drug_service").str.starts_with("SOC_")),
)
