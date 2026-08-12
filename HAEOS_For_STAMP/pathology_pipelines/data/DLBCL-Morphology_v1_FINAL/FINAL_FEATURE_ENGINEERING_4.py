from __future__ import annotations

from pathlib import Path
from datetime import datetime
import json
import re
import shutil
import sys

import pandas as pd


# =========================
# EDIT THIS PATH ONLY
# =========================
WSI_DIR = Path(
    r"D:\PKG - DLBCL-Morphology_v1\DLBCL-Morph\WSI"
)


# =========================
# FILENAMES
# =========================
CLINICAL_CSV_NAME = "clinical_data_cleaned.csv" #this is the original DLBCL clinical dataset from https://www.cancerimagingarchive.net/collection/dlbcl-morphology/

OUT_CLINI = "clinical_for_stamp.csv"
OUT_SLIDE = "slides_for_stamp.csv"
OUT_TARGETS = "targets.json"
OUT_FEATURE_DESCRIPTIONS = "clinical_for_stamp_feature_descriptions.csv"

BACKUP_EXISTING_OUTPUTS = True


# =========================
# OUTPUT COLUMN NAMES
# =========================
PATIENT_COL_OUT = "PATIENT"

STAGE_COL_OUT = "stage_bin"
LOW_LABEL = "low"
HIGH_LABEL = "high"

POS = "pos"
NEG = "neg"


# =========================
# CLINICAL THRESHOLDS
# =========================
# Tavolara-style clinical thresholds:
#   MYC positive  if >40%
#   BCL2 positive if >50%
MYC_CUTOFF = 40.0
BCL2_CUTOFF = 50.0

# Exploratory only: BCL6 is percentage-like in the source file.
BCL6_CUTOFF = 30.0


# =========================
# SURVIVAL THRESHOLDS
# =========================
# OS labels are censoring-aware because Follow-up Status is available.
OS_THRESHOLDS = [5, 7, 8]

# PFS labels are duration/proxy labels only because no distinct PFS event/censoring column is available.
PFS_THRESHOLDS = [3, 4, 5, 6, 7]

OS_COL_NAME = "OS"
PFS_COL_NAME = "PFS"
FUS_COL_NAME = "Follow-up Status"


# =========================
# HELPERS
# =========================
def script_dir() -> Path:
    return Path(__file__).resolve().parent


def norm_colname(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())


def find_col(df: pd.DataFrame, wanted: list[str]) -> str | None:
    norm_map = {norm_colname(c): c for c in df.columns}
    for w in wanted:
        key = norm_colname(w)
        if key in norm_map:
            return norm_map[key]
    return None


def backup_if_exists(path: Path) -> None:
    if not path.exists():
        return

    if not BACKUP_EXISTING_OUTPUTS:
        raise FileExistsError(
            f"Output already exists and BACKUP_EXISTING_OUTPUTS=False:\n{path}"
        )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = path.with_name(f"{path.stem}.backup_{stamp}{path.suffix}")
    shutil.copy2(path, backup_path)
    print(f"[BACKUP] Existing output backed up:\n  {backup_path}")


def detect_patient_id_column(df: pd.DataFrame) -> str:
    explicit = find_col(
        df,
        [
            "patient_id",
            "patient",
            "case_id",
            "case",
            "tcia_id",
            "tcia_case_id",
            "id",
        ],
    )
    if explicit:
        return explicit

    best = None
    best_score = -1.0

    for c in df.columns:
        vals = df[c].dropna().astype(str).str.strip()
        if len(vals) == 0:
            continue

        numericish = vals.str.match(r"^\d{3,10}$").mean()
        if numericish > best_score:
            best_score = numericish
            best = c

    if best is None or best_score < 0.5:
        raise ValueError(
            "Could not detect a patient ID column.\n"
            f"Columns found:\n{list(df.columns)}"
        )

    return best


def find_stage_column(df: pd.DataFrame) -> str:
    explicit = find_col(
        df,
        [
            "Stage",
            "Ann Arbor Stage",
            "Ann_Arbor_Stage",
            "clinical_stage",
            "clinical stage",
        ],
    )
    if explicit:
        return explicit

    candidates = []
    for c in df.columns:
        cl = norm_colname(c)

        if "ann" in cl and "arbor" in cl and "stage" in cl:
            candidates.append(c)
        elif cl == "stage":
            candidates.append(c)
        elif "stage" in cl and ("ann" in cl or "arbor" in cl):
            candidates.append(c)
        elif cl.endswith("stage") and "tumor" not in cl and "t_" not in cl:
            candidates.append(c)

    for pref in candidates:
        if "ann" in norm_colname(pref) and "arbor" in norm_colname(pref):
            return pref

    if candidates:
        return candidates[0]

    raise ValueError(
        "Could not auto-detect a staging column.\n"
        f"Columns found:\n{list(df.columns)}"
    )


def parse_stage_to_bin(x) -> str | None:
    if pd.isna(x):
        return None

    s = str(x).strip().upper()
    if not s or s in {"NA", "N/A", "NONE", "UNKNOWN", "UNK"}:
        return None

    # Roman: I, II, III, IV
    m = re.search(r"\b(I{1,3}|IV)\b", s)
    if m:
        roman = m.group(1)
        if roman in {"I", "II"}:
            return LOW_LABEL
        if roman in {"III", "IV"}:
            return HIGH_LABEL

    # Arabic: 1, 2, 3, 4
    m2 = re.search(r"\b([1-4])\b", s)
    if m2:
        n = int(m2.group(1))
        return LOW_LABEL if n in (1, 2) else HIGH_LABEL

    # Compact e.g. 2A, 4B
    m3 = re.search(r"^([1-4])", s)
    if m3:
        n = int(m3.group(1))
        return LOW_LABEL if n in (1, 2) else HIGH_LABEL

    return None


def to_int01(x):
    if pd.isna(x):
        return None

    s = str(x).strip().lower()
    if s == "":
        return None

    if s in {"1", "yes", "pos", "positive", "true", "dead", "deceased", "died"}:
        return 1

    if s in {"0", "no", "neg", "negative", "false", "alive", "living", "censored"}:
        return 0

    try:
        v = int(float(s))
        if v in (0, 1):
            return v
    except Exception:
        pass

    return None


def to_float(x):
    if pd.isna(x):
        return None

    s = str(x).strip()
    if s == "":
        return None

    try:
        return float(s)
    except Exception:
        return None


def clean_integer_string(x) -> str | None:
    v = to_float(x)
    if v is None:
        return None

    if float(v).is_integer():
        return str(int(v))

    return str(v)


def clean_prefixed_integer_string(x, prefix: str) -> str | None:
    """
    Convert numeric-ish risk group values to non-numeric string categories.

    Why:
        Plain string categories like "0", "1", "2" can be auto-read by pandas
        as numeric values when reloading the CSV, especially if the column has
        missing values. Prefixing avoids category mismatch in downstream tools.
    """
    clean = clean_integer_string(x)
    if clean is None:
        return None

    return f"{prefix}{clean}"


def ihc_pos(value, cutoff: float) -> str | None:
    value = to_float(value)
    if value is None:
        return None

    # Important: > cutoff, not >= cutoff.
    return POS if value > cutoff else NEG


def binary_duration_proxy(value, threshold: float) -> str | None:
    value = to_float(value)
    if value is None:
        return None

    threshold_int = int(threshold)
    return f"ge_{threshold_int}yr" if value >= threshold else f"lt_{threshold_int}yr"

def pfs_event_proxy(os_value, pfs_value, eps: float = 1e-6) -> str | None:
    """
    Proxy for progression/relapse/recurrence-like event.

    Logic:
        PFS < OS  -> event
        PFS == OS -> no_event
        PFS > OS  -> None, because that should not happen biologically/logically here

    Caveat:
        This is inferred from the relationship between PFS and OS.
        It is not a directly provided recurrence/progression event column.
    """
    os_value = to_float(os_value)
    pfs_value = to_float(pfs_value)

    if os_value is None or pfs_value is None:
        return None

    if pfs_value < os_value - eps:
        return "event"

    if abs(pfs_value - os_value) <= eps:
        return "no_event"

    # Defensive: PFS > OS should not happen.
    return None

# ============================================================
# NEW V2 PFS VARIABLES — DO NOT REPLACE ORIGINAL FUNCTIONS
# ============================================================
def pfs_event_proxy_corr_v2(
    os_value,
    pfs_value,
    fus_value,
    eps: float = 1e-6,
) -> str | None:
    """
    Revised PFS event proxy.
    """
    os_value = to_float(os_value)
    pfs_value = to_float(pfs_value)

    if os_value is None or pfs_value is None:
        return None

    # Progression/relapse clearly preceded death or final follow-up.
    if pfs_value < os_value - eps:
        return "event"

    # PFS should not exceed OS/final follow-up.
    if pfs_value > os_value + eps:
        return None

    # PFS == OS: follow-up status distinguishes death from censoring.
    fus_value = to_int01(fus_value)

    if fus_value is None:
        return None

    return "event" if fus_value == 1 else "no_event"


def pfs_ge_6yr_duration_class_censoraware_v2(
    pfs_value,
    corrected_event_proxy,
    threshold: float = 6.0,
) -> str | None:
    """
    Proxy-censoring-aware binary PFS target at six years.
    """
    pfs_value = to_float(pfs_value)

    if pfs_value is None:
        return None

    # Reaching six years is sufficient regardless of later event status.
    if pfs_value >= threshold:
        return "ge_6yr"

    # Below six years requires evidence of an event.
    if corrected_event_proxy == "event":
        return "lt_6yr"

    # Event-free censoring before six years remains indeterminate.
    return None

def os_threshold_censoring_aware(os_value, fus_value, threshold: float) -> str | None:
    """
    Censoring-aware OS threshold classifier.

    Rules:
        OS >= threshold                  -> ge_Nyr
        OS < threshold and FUS/event==1  -> lt_Nyr
        OS < threshold and FUS/event==0  -> None, because alive/censored before threshold
    """
    os_value = to_float(os_value)
    fus_value = to_int01(fus_value)

    if os_value is None or fus_value is None:
        return None

    threshold_int = int(threshold)

    if os_value >= threshold:
        return f"ge_{threshold_int}yr"

    if os_value < threshold and fus_value == 1:
        return f"lt_{threshold_int}yr"

    if os_value < threshold and fus_value == 0:
        return None

    return None


def three_class_duration_proxy(
    value,
    cut1: float,
    cut2: float,
    labels: list[str],
) -> str | None:
    value = to_float(value)
    if value is None:
        return None

    if value < cut1:
        return labels[0]

    if value < cut2:
        return labels[1]

    return labels[2]


def add_tertile_proxy(clini: pd.DataFrame, source_col: str, out_col: str) -> None:
    values = pd.to_numeric(clini[source_col], errors="coerce")
    clini[out_col] = None

    non_missing = values.dropna()
    if len(non_missing) == 0:
        print(f"[WARN] No non-missing values for tertile class: {source_col}")
        return

    try:
        tertiles = pd.qcut(
            non_missing,
            q=3,
            labels=["short", "medium", "long"],
            duplicates="drop",
        )
        clini.loc[non_missing.index, out_col] = tertiles.astype(str).values
    except Exception as e:
        print(f"[WARN] Could not create tertile class for {source_col}: {e}")


def build_slide_table_from_wsi(wsi_dir: Path) -> pd.DataFrame:
    if not wsi_dir.exists():
        raise FileNotFoundError(f"WSI_DIR does not exist: {wsi_dir}")

    svs = sorted(wsi_dir.rglob("*.svs"))
    if not svs:
        raise FileNotFoundError(f"No .svs files found under: {wsi_dir}")

    rows = []
    bad = 0

    for p in svs:
        stem = p.stem

        if "_" not in stem:
            bad += 1
            continue

        patient = stem.split("_", 1)[0]

        rows.append(
            {
                PATIENT_COL_OUT: patient,
                "FILENAME": f"{stem}.h5",
            }
        )

    slide = (
        pd.DataFrame(rows)
        .drop_duplicates()
        .sort_values([PATIENT_COL_OUT, "FILENAME"])
        .reset_index(drop=True)
    )

    if bad:
        print(f"[WARN] {bad} .svs files skipped because their stem had no '_'.")

    return slide


def print_counts(df: pd.DataFrame, cols: list[str]) -> None:
    print("\n=== Label counts ===")

    for col in cols:
        if col not in df.columns:
            continue

        print(f"\n{col}")
        print("-" * len(col))
        print(df[col].value_counts(dropna=False).to_string())


def classification_target(label: str, categories: list[str], true_class: str) -> dict:
    return {
        "task": "classification",
        "label": label,
        "categories": categories,
        "true_class": true_class,
    }


def regression_target(label: str) -> dict:
    return {
        "task": "regression",
        "label": label,
    }


def make_targets() -> dict:
    """
    Generate fresh target definitions matching the columns produced by this script.
    """
    targets = {
        # Core clinical classification targets
        "stage_bin": classification_target("stage_bin", ["low", "high"], "high"),
        "Stage_as_String": classification_target("Stage_as_String", ["1", "2", "3", "4"], "4"),
        "HANS_label": classification_target("HANS_label", ["gcb", "nongcb"], "nongcb"),
        "age_gt60": classification_target("age_gt60", ["young", "old"], "old"),
        "age_gt65": classification_target("age_gt65", ["young", "old"], "old"),
        "age_quartile": classification_target("age_quartile", ["q1", "q2", "q3", "q4"], "q4"),
        "LDH_Classes": classification_target("LDH_Classes", ["no", "yes"], "yes"),
        "EN_Classes": classification_target("EN_Classes", ["no", "yes"], "yes"),
        "ECOG_Binary_Classes": classification_target("ECOG_Binary_Classes", ["low", "high"], "high"),
        "IPI_Score_Binned": classification_target("IPI_Score_Binned", ["low", "high"], "high"),
        "RIPI_Risk_Group_String": classification_target("RIPI_Risk_Group_String", ["ripi0", "ripi1", "ripi2"], "ripi2"),
        "IPI_Risk_Group_4_Classes_as_string": classification_target(
            "IPI_Risk_Group_4_Classes_as_string",
            ["ipi0", "ipi1", "ipi2", "ipi3"],
            "ipi3",
        ),

        # IHC / FISH classification targets
        "MYC_IHC_pos": classification_target("MYC_IHC_pos", ["neg", "pos"], "pos"),
        "BCL2_IHC_pos": classification_target("BCL2_IHC_pos", ["neg", "pos"], "pos"),
        "BCL6_IHC_pos": classification_target("BCL6_IHC_pos", ["neg", "pos"], "pos"),
        "CD10_IHC_label": classification_target("CD10_IHC_label", ["neg", "pos"], "pos"),
        "MUM1_IHC_label": classification_target("MUM1_IHC_label", ["neg", "pos"], "pos"),
        "double_expressor": classification_target("double_expressor", ["neg", "pos"], "pos"),
        "MYC_FISH_label": classification_target("MYC_FISH_label", ["neg", "pos"], "pos"),
        "BCL2_FISH_label": classification_target("BCL2_FISH_label", ["neg", "pos"], "pos"),
        "BCL6_FISH_label": classification_target("BCL6_FISH_label", ["neg", "pos"], "pos"),
        "double_hit": classification_target("double_hit", ["neg", "pos"], "pos"),

        # Follow-up / OS classification targets
        "Follow_Up_Alive_State": classification_target("Follow_Up_Alive_State", ["alive", "dead"], "dead"),
        "pfs_event_proxy": classification_target(
            "pfs_event_proxy",
            ["no_event", "event"],
            "event",
        ),
        # NEW V2 PFS targets — originals retained unchanged
        "pfs_event_proxy_corr_v2": classification_target(
            "pfs_event_proxy_corr_v2",
            ["no_event", "event"],
            "event",
        ),
        "pfs_ge_6yr_duration_class_censoraware_v2": classification_target(
            "pfs_ge_6yr_duration_class_censoraware_v2",
            ["lt_6yr", "ge_6yr"],
            "ge_6yr",
        ),
        "os_ge_5yr_class": classification_target("os_ge_5yr_class", ["lt_5yr", "ge_5yr"], "ge_5yr"),
        "os_ge_7yr_class": classification_target("os_ge_7yr_class", ["lt_7yr", "ge_7yr"], "ge_7yr"),
        "os_ge_8yr_class": classification_target("os_ge_8yr_class", ["lt_8yr", "ge_8yr"], "ge_8yr"),

        # PFS duration/proxy labels only.
        "pfs_ge_3yr_duration_class": classification_target(
            "pfs_ge_3yr_duration_class",
            ["lt_3yr", "ge_3yr"],
            "ge_3yr",
        ),
        "pfs_ge_4yr_duration_class": classification_target(
            "pfs_ge_4yr_duration_class",
            ["lt_4yr", "ge_4yr"],
            "ge_4yr",
        ),
        "pfs_ge_5yr_duration_class": classification_target(
            "pfs_ge_5yr_duration_class",
            ["lt_5yr", "ge_5yr"],
            "ge_5yr",
        ),
        "pfs_ge_6yr_duration_class": classification_target(
            "pfs_ge_6yr_duration_class",
            ["lt_6yr", "ge_6yr"],
            "ge_6yr",
        ),
        "pfs_ge_7yr_duration_class": classification_target(
            "pfs_ge_7yr_duration_class",
            ["lt_7yr", "ge_7yr"],
            "ge_7yr",
        ),
        "os_tertile_3class_class": classification_target(
            "os_tertile_3class_class",
            ["short", "medium", "long"],
            "long",
        ),
        "pfs_duration_tertile_3class": classification_target(
            "pfs_duration_tertile_3class",
            ["short", "medium", "long"],
            "long",
        ),
        "os_3class_lt5_5to8_ge8_class": classification_target(
            "os_3class_lt5_5to8_ge8_class",
            ["lt_5yr", "5to8yr", "ge_8yr"],
            "ge_8yr",
        ),
        "pfs_duration_3class_lt3_3to6_ge6_class": classification_target(
            "pfs_duration_3class_lt3_3to6_ge6_class",
            ["lt_3yr", "3to6yr", "ge_6yr"],
            "ge_6yr",
        ),

        # Regression targets
        "Age": regression_target("Age"),
        "MYC_IHC_pct": regression_target("MYC_IHC_pct"),
        "BCL2_IHC_pct": regression_target("BCL2_IHC_pct"),
        "BCL6_IHC_pct": regression_target("BCL6_IHC_pct"),
        "EN": regression_target("EN"),
        "OS": regression_target("OS"),
        "PFS": regression_target("PFS"),
        "IPI_Score": regression_target("IPI_Score"),
    }

    return targets


def write_targets_json(path: Path) -> dict:
    targets = make_targets()

    with path.open("w", encoding="utf-8") as f:
        json.dump(targets, f, indent=2)

    return targets

def summarize_column_for_description(df: pd.DataFrame, column: str) -> tuple[int | None, str]:
    """
    Return non-missing count and compact class/value balance for feature descriptions.

    For categorical-like columns, class_balance is value counts:
        neg=168; pos=22; missing=19

    For numeric continuous columns with many unique values, class_balance is left blank.
    """
    if column not in df.columns:
        return None, ""

    s = df[column]
    n_non_missing = int(s.notna().sum())

    non_missing = s.dropna()

    if non_missing.empty:
        return n_non_missing, ""

    n_unique = int(non_missing.nunique())

    # Treat low-cardinality columns as categorical/describable.
    if n_unique <= 20:
        counts = s.value_counts(dropna=False)
        bits = []
        for val, count in counts.items():
            label = "missing" if pd.isna(val) else str(val)
            bits.append(f"{label}={int(count)}")
        return n_non_missing, "; ".join(bits)

    # Continuous-ish: do not dump dozens/hundreds of values.
    return n_non_missing, ""

def make_feature_descriptions(clini: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Human-readable feature/target dictionary for write-up and future reference.
    """
    rows: list[dict] = []

    def add(
        column: str,
        role: str,
        source: str,
        derivation: str,
        interpretation: str,
        task: str = "",
        categories: str = "",
        caveat: str = "",
    ) -> None:
        n_non_missing = None
        class_balance = ""

        if clini is not None:
            n_non_missing, class_balance = summarize_column_for_description(clini, column)

        rows.append(
            {
                "column": column,
                "role": role,
                "source_column": source,
                "task": task,
                "categories": categories,
                "n_non_missing": n_non_missing,
                "class_balance": class_balance,
                "derivation": derivation,
                "interpretation": interpretation,
                "caveat": caveat,
            }
        )

    add(
        "PATIENT",
        "identifier",
        "patient_id / detected patient column",
        "Converted to string and stripped.",
        "Patient identifier used to join clinical labels to WSI-derived feature files.",
    )

    add(
        "stage_bin",
        "target/covariate",
        "Stage",
        "Stage I/II -> low; Stage III/IV -> high.",
        "Binary stage grouping.",
        "classification",
        "low; high",
    )
    add(
        "Stage",
        "clinical covariate",
        "Stage",
        "Converted to numeric where possible.",
        "Original Ann Arbor stage as numeric value.",
        "regression or ordinal covariate",
        "",
    )
    add(
        "Stage_as_String",
        "target/covariate",
        "Stage",
        "Converted to clean string categories 1, 2, 3, 4.",
        "Four-class stage label.",
        "classification",
        "1; 2; 3; 4",
    )

    add(
        "HANS",
        "clinical biomarker",
        "HANS",
        "Converted to 0/1.",
        "Cell-of-origin prediction using Hans algorithm.",
        "",
        "0; 1",
        "Dataset coding assumed as 1=gcb, 0=nongcb. Confirm if reusing externally.",
    )
    add(
        "HANS_label",
        "target/covariate",
        "HANS",
        "1 -> gcb; 0 -> nongcb.",
        "Cell-of-origin class label.",
        "classification",
        "gcb; nongcb",
        "Dataset coding assumed as 1=gcb, 0=nongcb. Confirm if reusing externally.",
    )

    add(
        "Age",
        "clinical covariate",
        "Age",
        "Converted to numeric.",
        "Age in years at start of treatment.",
        "regression",
    )
    add(
        "age_gt60",
        "target/covariate",
        "Age",
        "Age > 60 -> old; otherwise young.",
        "Binary age group using 60-year threshold.",
        "classification",
        "young; old",
    )
    add(
        "age_gt65",
        "target/covariate",
        "Age",
        "Age > 65 -> old; otherwise young.",
        "Binary age group using 65-year threshold.",
        "classification",
        "young; old",
    )
    add(
        "age_quartile",
        "target/covariate",
        "Age",
        "Dataset-derived quartiles using pandas qcut.",
        "Age quartile group.",
        "classification",
        "q1; q2; q3; q4",
        "Quartile boundaries are dataset-specific.",
    )

    add(
        "MYC_IHC_pct",
        "biomarker target/covariate",
        "MYC IHC",
        "Converted to numeric percentage.",
        "Percentage of tumour cells positive for MYC/c-MYC by IHC.",
        "regression",
        "",
        "Patient-level marker annotation; not directly measured from H&E WSI.",
    )
    add(
        "BCL2_IHC_pct",
        "biomarker target/covariate",
        "BCL2 IHC",
        "Converted to numeric percentage.",
        "Percentage of tumour cells positive for BCL2 by IHC.",
        "regression",
        "",
        "Patient-level marker annotation; not directly measured from H&E WSI.",
    )
    add(
        "BCL6_IHC_pct",
        "biomarker target/covariate",
        "BCL6 IHC",
        "Converted to numeric percentage.",
        "Percentage of tumour cells positive for BCL6 by IHC.",
        "regression",
        "",
        "Patient-level marker annotation; not directly measured from H&E WSI.",
    )
    add(
        "MYC_IHC_pos",
        "target",
        "MYC IHC",
        "MYC_IHC_pct > 40 -> pos; otherwise neg.",
        "Clinically thresholded MYC/c-MYC IHC positivity.",
        "classification",
        "neg; pos",
        "Uses strict >40 threshold.",
    )
    add(
        "BCL2_IHC_pos",
        "target",
        "BCL2 IHC",
        "BCL2_IHC_pct > 50 -> pos; otherwise neg.",
        "Clinically thresholded BCL2 IHC positivity.",
        "classification",
        "neg; pos",
        "Uses strict >50 threshold.",
    )
    add(
        "BCL6_IHC_pos",
        "target/covariate",
        "BCL6 IHC",
        "BCL6_IHC_pct > 30 -> pos; otherwise neg.",
        "Exploratory thresholded BCL6 IHC positivity.",
        "classification",
        "neg; pos",
        "Exploratory cutoff; document explicitly if reported.",
    )

    add(
        "CD10_IHC",
        "biomarker covariate",
        "CD10 IHC",
        "Converted to 0/1.",
        "Original CD10 IHC binary status.",
        "",
        "0; 1",
        "Original column is treated as already binary, not percentage.",
    )
    add(
        "CD10_IHC_label",
        "target/covariate",
        "CD10 IHC",
        "1 -> pos; 0 -> neg.",
        "CD10 IHC binary label.",
        "classification",
        "neg; pos",
        "Original column is treated as already binary, not percentage.",
    )
    add(
        "MUM1_IHC",
        "biomarker covariate",
        "MUM1 IHC",
        "Converted to 0/1.",
        "Original MUM1 IHC binary status.",
        "",
        "0; 1",
        "Original column is treated as already binary, not percentage.",
    )
    add(
        "MUM1_IHC_label",
        "target/covariate",
        "MUM1 IHC",
        "1 -> pos; 0 -> neg.",
        "MUM1 IHC binary label.",
        "classification",
        "neg; pos",
        "Original column is treated as already binary, not percentage.",
    )
    add(
        "double_expressor",
        "target",
        "MYC IHC; BCL2 IHC",
        "pos if MYC_IHC_pos == pos and BCL2_IHC_pos == pos; otherwise neg.",
        "Double-expressor status based on MYC and BCL2 IHC thresholds.",
        "classification",
        "neg; pos",
    )

    for marker in ["MYC", "BCL2", "BCL6"]:
        add(
            f"{marker}_FISH",
            "genetic biomarker covariate",
            f"{marker} FISH",
            "Converted to 0/1.",
            f"{marker} FISH break-apart assay result.",
            "",
            "0; 1",
        )
        add(
            f"{marker}_FISH_label",
            "target/covariate",
            f"{marker} FISH",
            "1 -> pos; 0 -> neg.",
            f"{marker} FISH binary label.",
            "classification",
            "neg; pos",
        )

    add(
        "double_hit",
        "target",
        "MYC FISH; BCL2 FISH",
        "pos if MYC_FISH == 1 and BCL2_FISH == 1; otherwise neg.",
        "Double-hit proxy using MYC and BCL2 FISH positivity.",
        "classification",
        "neg; pos",
        "Does not include BCL6 in the double-hit definition used here.",
    )

    add(
        "Follow-up_Status",
        "survival/event covariate",
        "Follow-up Status",
        "Converted to 0/1.",
        "OS event/censoring indicator: 1=deceased, 0=alive at last follow-up.",
        "",
        "0; 1",
    )
    add(
        "Follow_Up_Alive_State",
        "target/covariate",
        "Follow-up Status",
        "1 -> dead; 0 -> alive.",
        "Alive/deceased state at last follow-up.",
        "classification",
        "alive; dead",
    )
    add(
        "OS",
        "survival covariate",
        "OS",
        "Converted to numeric years.",
        "Overall survival time in years from end of treatment until death or last follow-up.",
        "regression",
    )
    add(
        "PFS",
        "survival-duration covariate",
        "PFS",
        "Converted to numeric years.",
        "Recorded progression-free survival duration in years.",
        "regression",
        "",
        "No distinct PFS event/censoring column is available in this script.",
    )
    add(
        "pfs_event_proxy",
        "target",
        "PFS; OS",
        "event if PFS < OS; no_event if PFS == OS; missing if PFS > OS or either value is missing.",
        "Proxy label for recorded progression/relapse/recurrence-like event before final OS/follow-up endpoint.",
        "classification",
        "no_event; event",
        "Inferred from PFS being shorter than OS. This is not a directly provided recurrence/progression event column.",
    )

    add(
        "pfs_event_proxy_corr_v2",
        "target",
        "PFS; OS; Follow-up Status",
        (
            "event if PFS < OS; event if PFS == OS and Follow-up Status == 1; "
            "no_event if PFS == OS and Follow-up Status == 0; "
            "missing if PFS > OS or required values are missing."
        ),
        "Revised proxy for progression, relapse, recurrence, or death as a PFS event.",
        "classification",
        "no_event; event",
        (
            "New V2 derived variable. This remains a proxy because no directly "
            "recorded PFS event indicator is available."
        ),
    )
    add(
        "pfs_ge_6yr_duration_class_censoraware_v2",
        "target",
        "PFS; pfs_event_proxy_corr_v2",
        (
            "PFS >= 6 -> ge_6yr; PFS < 6 with event -> lt_6yr; "
            "PFS < 6 without an observed event -> missing."
        ),
        "New censoring-aware binary PFS classification at six years.",
        "classification",
        "lt_6yr; ge_6yr",
        (
            "New V2 derived variable. Patients censored event-free before six "
            "years are excluded from this endpoint."
        ),
    )

    for threshold in OS_THRESHOLDS:
        add(
            f"os_ge_{threshold}yr_class",
            "target",
            "OS; Follow-up Status",
            (
                f"OS >= {threshold} -> ge_{threshold}yr; "
                f"OS < {threshold} and Follow-up_Status==1 -> lt_{threshold}yr; "
                f"OS < {threshold} and Follow-up_Status==0 -> missing."
            ),
            f"Censoring-aware OS threshold label at {threshold} years.",
            "classification",
            f"lt_{threshold}yr; ge_{threshold}yr",
            "Alive/censored patients followed for less than threshold are excluded for this endpoint.",
        )

    for threshold in PFS_THRESHOLDS:
        add(
            f"pfs_ge_{threshold}yr_duration_class",
            "target",
            "PFS",
            f"PFS >= {threshold} -> ge_{threshold}yr; PFS < {threshold} -> lt_{threshold}yr.",
            f"Recorded PFS duration threshold label at {threshold} years.",
            "classification",
            f"lt_{threshold}yr; ge_{threshold}yr",
            "Duration/proxy label only; not censoring-aware without a true PFS event/status column.",
        )

    add(
        "os_tertile_3class_class",
        "target",
        "OS",
        "Dataset-derived tertiles of OS: short, medium, long.",
        "Exploratory three-class OS duration grouping.",
        "classification",
        "short; medium; long",
        "Not censoring-aware; exploratory duration grouping.",
    )
    add(
        "pfs_duration_tertile_3class",
        "target",
        "PFS",
        "Dataset-derived tertiles of PFS: short, medium, long.",
        "Exploratory three-class recorded PFS duration grouping.",
        "classification",
        "short; medium; long",
        "Duration/proxy label only; not censoring-aware.",
    )
    add(
        "os_3class_lt5_5to8_ge8_class",
        "target",
        "OS",
        "OS < 5 -> lt_5yr; 5 <= OS < 8 -> 5to8yr; OS >= 8 -> ge_8yr.",
        "Exploratory three-class OS duration grouping.",
        "classification",
        "lt_5yr; 5to8yr; ge_8yr",
        "Not censoring-aware; exploratory duration grouping.",
    )
    add(
        "pfs_duration_3class_lt3_3to6_ge6_class",
        "target",
        "PFS",
        "PFS < 3 -> lt_3yr; 3 <= PFS < 6 -> 3to6yr; PFS >= 6 -> ge_6yr.",
        "Exploratory three-class recorded PFS duration grouping.",
        "classification",
        "lt_3yr; 3to6yr; ge_6yr",
        "Duration/proxy label only; not censoring-aware.",
    )

    add(
        "IPI_Score",
        "clinical covariate",
        "IPI Score",
        "Converted to numeric.",
        "International Prognostic Index score.",
        "regression",
    )
    add(
        "IPI_Score_Binned",
        "target/covariate",
        "IPI Score",
        "IPI_Score <= 2 -> low; IPI_Score > 2 -> high.",
        "Binary IPI score group.",
        "classification",
        "low; high",
        "Simplified binary grouping.",
    )
    add(
        "EN",
        "clinical covariate",
        "EN",
        "Converted to numeric.",
        "Number of extranodal sites.",
        "regression",
    )
    add(
        "EN_Classes",
        "target/covariate",
        "EN",
        "EN > 0 -> yes; EN == 0 -> no.",
        "Presence of extranodal involvement.",
        "classification",
        "no; yes",
    )
    add(
        "LDH",
        "clinical covariate",
        "LDH",
        "Converted to 0/1.",
        "High LDH indicator.",
        "",
        "0; 1",
    )
    add(
        "LDH_Classes",
        "target/covariate",
        "LDH",
        "1 -> yes; 0 -> no.",
        "High LDH binary label.",
        "classification",
        "no; yes",
    )
    add(
        "ECOG PS",
        "clinical covariate",
        "ECOG PS",
        "Converted to numeric.",
        "ECOG performance status.",
        "",
    )
    add(
        "ECOG_Binary_Classes",
        "target/covariate",
        "ECOG PS",
        "ECOG PS >= 2 -> high; ECOG PS < 2 -> low.",
        "Binary ECOG performance status group.",
        "classification",
        "low; high",
    )
    add(
        "RIPI_Risk_Group",
        "clinical covariate",
        "RIPI Risk Group",
        "Converted to numeric where possible.",
        "Revised IPI risk group.",
        "",
    )
    add(
        "RIPI_Risk_Group_String",
        "target/covariate",
        "RIPI Risk Group",
        "Converted to prefixed string categories ripi0, ripi1, ripi2.",
        "Three-class Revised IPI risk group.",
        "classification",
        "ripi0; ripi1; ripi2",
    )
    add(
        "IPI Risk Group (4 Class)",
        "clinical covariate",
        "IPI Risk Group (4 Class)",
        "Converted to numeric where possible.",
        "Four-class IPI risk group.",
        "",
    )
    add(
        "IPI_Risk_Group_4_Classes_as_string",
        "target/covariate",
        "IPI Risk Group (4 Class)",
        "Converted to prefixed string categories ipi0, ipi1, ipi2, ipi3.",
        "Four-class IPI risk group label.",
        "classification",
        "ipi0; ipi1; ipi2; ipi3",
    )

    return pd.DataFrame(rows)


def write_feature_descriptions(path: Path, clini: pd.DataFrame | None = None) -> pd.DataFrame:
    descriptions = make_feature_descriptions(clini)
    descriptions.to_csv(path, index=False)
    return descriptions


# =========================
# MAIN
# =========================
def main() -> None:
    base = script_dir()
    clinical_path = base / CLINICAL_CSV_NAME

    if not clinical_path.exists():
        print(f"[ERROR] Could not find {CLINICAL_CSV_NAME} next to this script:\n{clinical_path}")
        sys.exit(1)

    df = pd.read_csv(clinical_path)

    patient_id_col = detect_patient_id_column(df)
    stage_col = find_stage_column(df)

    col_hans = find_col(df, ["HANS"])
    col_age = find_col(df, ["Age"])

    col_myc_ihc = find_col(df, ["MYC IHC"])
    col_bcl2_ihc = find_col(df, ["BCL2 IHC"])
    col_bcl6_ihc = find_col(df, ["BCL6 IHC"])
    col_cd10_ihc = find_col(df, ["CD10 IHC"])
    col_mum1_ihc = find_col(df, ["MUM1 IHC"])

    col_myc_fish = find_col(df, ["MYC FISH"])
    col_bcl2_fish = find_col(df, ["BCL2 FISH"])
    col_bcl6_fish = find_col(df, ["BCL6 FISH"])

    col_os = find_col(df, [OS_COL_NAME])
    col_pfs = find_col(df, [PFS_COL_NAME])
    col_fus = find_col(df, [FUS_COL_NAME, "FUS", "Follow-up_Status", "Followup Status"])

    col_ipi = find_col(df, ["IPI Score", "IPI_Score"])
    col_en = find_col(df, ["EN"])
    col_ldh = find_col(df, ["LDH"])
    col_ecog = find_col(df, ["ECOG PS", "ECOG"])
    col_ripi = find_col(df, ["RIPI Risk Group"])
    col_ipi_risk4 = find_col(df, ["IPI Risk Group (4 Class)"])

    clini = pd.DataFrame()
    clini[PATIENT_COL_OUT] = df[patient_id_col].astype(str).str.strip()

    # =========================
    # Stage
    # =========================
    clini[STAGE_COL_OUT] = df[stage_col].apply(parse_stage_to_bin)

    # =========================
    # HANS
    # =========================
    if col_hans is not None:
        clini["HANS"] = df[col_hans].apply(to_int01)
        clini["HANS_label"] = clini["HANS"].map({1: "gcb", 0: "nongcb"})
    else:
        clini["HANS"] = None
        clini["HANS_label"] = None

    # =========================
    # Age
    # =========================
    if col_age is not None:
        age = df[col_age].apply(to_float)
        clini["Age"] = age
        clini["age_gt60"] = age.apply(lambda v: None if v is None else ("old" if v > 60 else "young"))
        clini["age_gt65"] = age.apply(lambda v: None if v is None else ("old" if v > 65 else "young"))

        try:
            age_nonmissing = age.dropna()
            q = pd.qcut(age_nonmissing, 4, labels=["q1", "q2", "q3", "q4"])
            clini["age_quartile"] = None
            clini.loc[age_nonmissing.index, "age_quartile"] = q.astype(str).values
        except Exception:
            clini["age_quartile"] = None
    else:
        clini["Age"] = None
        clini["age_gt60"] = None
        clini["age_gt65"] = None
        clini["age_quartile"] = None

    # =========================
    # IHC / biomarker labels
    # =========================
    # Original clinical_data_cleaned.csv interpretation:
    #   MYC IHC  = percentage
    #   BCL2 IHC = percentage
    #   BCL6 IHC = percentage
    #   CD10 IHC = already binary 0/1
    #   MUM1 IHC = already binary 0/1

    clini["MYC_IHC_pct"] = df[col_myc_ihc].apply(to_float) if col_myc_ihc is not None else None
    clini["BCL2_IHC_pct"] = df[col_bcl2_ihc].apply(to_float) if col_bcl2_ihc is not None else None
    clini["BCL6_IHC_pct"] = df[col_bcl6_ihc].apply(to_float) if col_bcl6_ihc is not None else None

    clini["CD10_IHC"] = df[col_cd10_ihc].apply(to_int01) if col_cd10_ihc is not None else None
    clini["MUM1_IHC"] = df[col_mum1_ihc].apply(to_int01) if col_mum1_ihc is not None else None

    clini["CD10_IHC_label"] = clini["CD10_IHC"].map({1: POS, 0: NEG})
    clini["MUM1_IHC_label"] = clini["MUM1_IHC"].map({1: POS, 0: NEG})

    clini["MYC_IHC_pos"] = clini["MYC_IHC_pct"].apply(lambda v: ihc_pos(v, MYC_CUTOFF))
    clini["BCL2_IHC_pos"] = clini["BCL2_IHC_pct"].apply(lambda v: ihc_pos(v, BCL2_CUTOFF))
    clini["BCL6_IHC_pos"] = clini["BCL6_IHC_pct"].apply(lambda v: ihc_pos(v, BCL6_CUTOFF))

    def double_expressor(row) -> str | None:
        myc = row["MYC_IHC_pos"]
        bcl2 = row["BCL2_IHC_pos"]

        if myc is None or bcl2 is None:
            return None

        return POS if (myc == POS and bcl2 == POS) else NEG

    clini["double_expressor"] = clini.apply(double_expressor, axis=1)

    # =========================
    # FISH
    # =========================
    for out_raw, src in [
        ("MYC_FISH", col_myc_fish),
        ("BCL2_FISH", col_bcl2_fish),
        ("BCL6_FISH", col_bcl6_fish),
    ]:
        clini[out_raw] = df[src].apply(to_int01) if src is not None else None
        clini[out_raw + "_label"] = clini[out_raw].map({1: POS, 0: NEG})

    def double_hit(row) -> str | None:
        myc = row["MYC_FISH"]
        bcl2 = row["BCL2_FISH"]

        if myc is None or bcl2 is None:
            return None

        return POS if (myc == 1 and bcl2 == 1) else NEG

    clini["double_hit"] = clini.apply(double_hit, axis=1)

    # =========================
    # Follow-up / survival raw
    # =========================
    clini["Follow-up_Status"] = df[col_fus].apply(to_int01) if col_fus is not None else None
    clini["Follow_Up_Alive_State"] = clini["Follow-up_Status"].map({1: "dead", 0: "alive"})

    clini["OS"] = df[col_os].apply(to_float) if col_os is not None else None
    clini["PFS"] = df[col_pfs].apply(to_float) if col_pfs is not None else None

    if col_os is not None and col_pfs is not None:
        clini["pfs_event_proxy"] = clini.apply(
            lambda row: pfs_event_proxy(row["OS"], row["PFS"]),
            axis=1,
        )
    else:
        clini["pfs_event_proxy"] = None
        print("[WARN] Could not create pfs_event_proxy because OS or PFS is missing.")

    # ============================================================
    # NEW V2 PFS VARIABLES — ORIGINAL COLUMNS REMAIN UNCHANGED
    # ============================================================
    if col_os is not None and col_pfs is not None and col_fus is not None:
        clini["pfs_event_proxy_corr_v2"] = clini.apply(
            lambda row: pfs_event_proxy_corr_v2(
                row["OS"],
                row["PFS"],
                row["Follow-up_Status"],
            ),
            axis=1,
        )

        clini["pfs_ge_6yr_duration_class_censoraware_v2"] = clini.apply(
            lambda row: pfs_ge_6yr_duration_class_censoraware_v2(
                row["PFS"],
                row["pfs_event_proxy_corr_v2"],
                threshold=6.0,
            ),
            axis=1,
        )
    else:
        clini["pfs_event_proxy_corr_v2"] = None
        clini["pfs_ge_6yr_duration_class_censoraware_v2"] = None
        print(
            "[WARN] Could not create new V2 PFS variables because "
            "OS, PFS, or Follow-up Status is missing."
        )

    # Censoring-aware OS binary labels.
    if col_os is not None and col_fus is not None:
        for threshold in OS_THRESHOLDS:
            out_col = f"os_ge_{threshold}yr_class"
            clini[out_col] = clini.apply(
                lambda row: os_threshold_censoring_aware(
                    row["OS"],
                    row["Follow-up_Status"],
                    threshold,
                ),
                axis=1,
            )
    else:
        print("[WARN] Could not create censoring-aware OS labels because OS or Follow-up Status is missing.")

    # PFS duration/proxy labels only.
    if col_pfs is not None:
        for threshold in PFS_THRESHOLDS:
            out_col = f"pfs_ge_{threshold}yr_duration_class"
            clini[out_col] = clini["PFS"].apply(lambda v: binary_duration_proxy(v, threshold))

        add_tertile_proxy(clini, "PFS", "pfs_duration_tertile_3class")

        clini["pfs_duration_3class_lt3_3to6_ge6_class"] = clini["PFS"].apply(
            lambda v: three_class_duration_proxy(
                v,
                cut1=3,
                cut2=6,
                labels=["lt_3yr", "3to6yr", "ge_6yr"],
            )
        )

        print(
            "[NOTE] PFS labels are recorded-duration threshold/proxy labels only. "
            "They are not censoring-aware unless you add a true PFS event/status column."
        )

    # OS exploratory multiclass/proxy labels.
    if col_os is not None:
        add_tertile_proxy(clini, "OS", "os_tertile_3class_class")

        clini["os_3class_lt5_5to8_ge8_class"] = clini["OS"].apply(
            lambda v: three_class_duration_proxy(
                v,
                cut1=5,
                cut2=8,
                labels=["lt_5yr", "5to8yr", "ge_8yr"],
            )
        )

    # =========================
    # Other clinical variables
    # =========================
    if col_ipi is not None:
        clini["IPI_Score"] = df[col_ipi].apply(to_float)
        clini["IPI_Score_Binned"] = clini["IPI_Score"].apply(
            lambda v: None if v is None else ("low" if v <= 2 else "high")
        )

    if col_en is not None:
        clini["EN"] = df[col_en].apply(to_float)
        clini["EN_Classes"] = clini["EN"].apply(
            lambda v: None if v is None else ("yes" if v > 0 else "no")
        )

    if col_ldh is not None:
        clini["LDH"] = df[col_ldh].apply(to_int01)
        clini["LDH_Classes"] = clini["LDH"].map({1: "yes", 0: "no"})

    if col_ecog is not None:
        clini["ECOG PS"] = df[col_ecog].apply(to_float)
        clini["ECOG_Binary_Classes"] = clini["ECOG PS"].apply(
            lambda v: None if v is None else ("high" if v >= 2 else "low")
        )

    clini["Stage"] = df[stage_col].apply(to_float)
    clini["Stage_as_String"] = df[stage_col].apply(clean_integer_string)

    if col_ripi is not None:
        clini["RIPI_Risk_Group"] = df[col_ripi].apply(to_float)
        clini["RIPI_Risk_Group_String"] = df[col_ripi].apply(
            lambda v: clean_prefixed_integer_string(v, "ripi")
        )

    if col_ipi_risk4 is not None:
        clini["IPI Risk Group (4 Class)"] = df[col_ipi_risk4].apply(to_float)
        clini["IPI_Risk_Group_4_Classes_as_string"] = df[col_ipi_risk4].apply(
            lambda v: clean_prefixed_integer_string(v, "ipi")
        )

    # Deduplicate patient table.
    clini = clini.drop_duplicates(subset=[PATIENT_COL_OUT]).reset_index(drop=True)

    # Slide table.
    slide = build_slide_table_from_wsi(WSI_DIR)
    slide = slide[slide[PATIENT_COL_OUT].isin(set(clini[PATIENT_COL_OUT]))].copy()
    slide = slide.drop_duplicates().reset_index(drop=True)

    out_clini = base / OUT_CLINI
    out_slide = base / OUT_SLIDE
    out_targets = base / OUT_TARGETS
    out_descriptions = base / OUT_FEATURE_DESCRIPTIONS

    backup_if_exists(out_clini)
    backup_if_exists(out_slide)
    backup_if_exists(out_targets)
    backup_if_exists(out_descriptions)

    clini.to_csv(out_clini, index=False)
    slide.to_csv(out_slide, index=False)
    targets = write_targets_json(out_targets)
    descriptions = write_feature_descriptions(out_descriptions, clini)

    label_cols = [
        STAGE_COL_OUT,
        "Stage_as_String",
        "HANS_label",
        "age_gt60",
        "age_gt65",
        "age_quartile",
        "MYC_IHC_pos",
        "BCL2_IHC_pos",
        "BCL6_IHC_pos",
        "CD10_IHC_label",
        "MUM1_IHC_label",
        "double_expressor",
        "MYC_FISH_label",
        "BCL2_FISH_label",
        "BCL6_FISH_label",
        "double_hit",
        "Follow_Up_Alive_State",
        "pfs_event_proxy",
        "pfs_event_proxy_corr_v2",
        "pfs_ge_6yr_duration_class_censoraware_v2",
        "LDH_Classes",
        "EN_Classes",
        "ECOG_Binary_Classes",
        "IPI_Score_Binned",
        "RIPI_Risk_Group_String",
        "IPI_Risk_Group_4_Classes_as_string",
        "os_ge_5yr_class",
        "os_ge_7yr_class",
        "os_ge_8yr_class",
        "pfs_ge_3yr_duration_class",
        "pfs_ge_4yr_duration_class",
        "pfs_ge_5yr_duration_class",
        "pfs_ge_6yr_duration_class",
        "pfs_ge_7yr_duration_class",
        "os_tertile_3class_class",
        "pfs_duration_tertile_3class",
        "os_3class_lt5_5to8_ge8_class",
        "pfs_duration_3class_lt3_3to6_ge6_class",
    ]

    print("\n=== STAMP TABLES GENERATED ===")
    print(f"Clinical source: {clinical_path.name}")
    print(f"Detected patient id column: {patient_id_col}")
    print(f"Detected stage column: {stage_col}")

    print(f"\nWrote clinical table: {out_clini}")
    print(f"  Rows/patients: {len(clini)}")

    print(f"\nWrote slide table: {out_slide}")
    print(f"  Rows/slides: {len(slide)}")
    print(f"  Unique patients: {slide[PATIENT_COL_OUT].nunique()}")

    print(f"\nWrote targets: {out_targets}")
    print(f"  Targets: {len(targets)}")

    print(f"\nWrote feature descriptions: {out_descriptions}")
    print(f"  Described columns: {len(descriptions)}")

    print_counts(clini, label_cols)

    print("\nSuggested high-value STAMP targets:")
    print('  ground_truth_label: "MYC_IHC_pos"')
    print('  categories: ["neg", "pos"]')
    print('  ground_truth_label: "BCL2_IHC_pos"')
    print('  categories: ["neg", "pos"]')
    print('  ground_truth_label: "double_expressor"')
    print('  categories: ["neg", "pos"]')
    print('  ground_truth_label: "CD10_IHC_label"')
    print('  categories: ["neg", "pos"]')
    print('  ground_truth_label: "MUM1_IHC_label"')
    print('  categories: ["neg", "pos"]')
    print('  ground_truth_label: "os_ge_5yr_class"')
    print('  categories: ["lt_5yr", "ge_5yr"]')
    print('  ground_truth_label: "pfs_ge_6yr_duration_class"')
    print('  categories: ["lt_6yr", "ge_6yr"]')
    print('  ground_truth_label: "pfs_event_proxy"')
    print('  categories: ["no_event", "event"]')
    print('  ground_truth_label: "pfs_event_proxy_corr_v2"')
    print('  categories: ["no_event", "event"]')
    print('  ground_truth_label: "pfs_ge_6yr_duration_class_censoraware_v2"')
    print('  categories: ["lt_6yr", "ge_6yr"]')

    print("\nDone.")


if __name__ == "__main__":
    main()