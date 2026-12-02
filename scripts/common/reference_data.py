"""OMOP harmonisation reference tables used by the injection scripts.

Since kanta v4 the public harmonisation repo (FINNGEN/kanta_lab_harmonisation_public) publishes one table,
DATA/4_BuildHarmonisationTable/harmonisationTable.tsv, that does the mapping, the secondary unit fixes and the
conversion in one row per (TEST_NAME, MEASUREMENT_UNIT): the unit after primary injection, before the fix. It
replaces the old Usagi LABfi.tsv, quantity_source_unit_conversion.tsv and kanta_lab_preprocessing's
omop_injection.tsv. kanta_lab_preprocessing's engine reads it the same way (src/kanta/engine/reference_data.py).

It is read straight from the repo on first load (branch: --harmonization-branch). If that fails (offline, 404), the
scripts fall back to kanta_lab_preprocessing's copy next to this repo (src/kanta/engine/data/harmonisationTable.tsv,
which each engine run refreshes), so both repos read the same table; with no copy either, they stop. Nothing is
written to disk. The loaders below derive from it what the scripts use:

  get_mapping()    (TEST_NAME_ABBREVIATION, MEASUREMENT_UNIT) -> OMOP_ID, OMOP_QUANTITY, MAPPING_STATUS, keyed
                         on the unit the engine output carries (after the fix)
  get_unit_conversion()  (OMOP_QUANTITY, source unit, harmonised unit) -> factor, ONLY_TO_OMOP_CONCEPTS
  get_unit_fix_rules()   (test, unit before the fix) -> fixed unit: the secondary-injection rules
  get_concept_names()    concept id -> name
"""

import io
import re
import urllib.request
import warnings
from functools import lru_cache
from pathlib import Path
from urllib.error import URLError

import pandas as pd

# Default branch kept in sync with kanta_lab_preprocessing's config.DEFAULT_HARMONIZATION_BRANCH; switchable per run
# via set_harmonization_branch() (--harmonization-branch in the scripts).
DEFAULT_HARMONIZATION_BRANCH = "kanta_v4_matchtogeneratedname_wip"
HARMONISATION_TABLE_URL_TEMPLATE = (
    "https://raw.githubusercontent.com/FINNGEN/kanta_lab_harmonisation_public/"
    "refs/heads/{branch}/DATA/4_BuildHarmonisationTable/harmonisationTable.tsv"
)
_HARMONIZATION_BRANCH: str = DEFAULT_HARMONIZATION_BRANCH

# Fallback when the repo can't be reached: kanta_lab_preprocessing's copy (it sits next to this repo on every machine).
PREPROCESSING_TABLE_FILE = (Path(__file__).resolve().parents[3] / "kanta_lab_preprocessing" / "src" / "kanta" / "engine"
                            / "data" / "harmonisationTable.tsv")

TABLE_COLUMNS = ["mapping_status", "TEST_NAME", "MEASUREMENT_UNIT", "UNIT", "concept_id", "concept_name",
                 "has_property", "HARMONISED_UNIT", "CONVERSION"]
OPTIONAL_COLUMNS = ["ignore_mapping_reason", "mapping_warning_messages"]  # "NA" when the table has none
_FORMULA = re.compile(r"^[0-9eE.+*/() X-]+$")


def set_harmonization_branch(branch: str) -> None:
    """Point the remote refresh at this branch of kanta_lab_harmonisation_public.

    Must be called before the first loader call — loaders are cached per process.
    """
    global _HARMONIZATION_BRANCH
    _HARMONIZATION_BRANCH = branch


def add_branch_argument(parser) -> None:
    """Add the shared --harmonization-branch option to a script's argparse parser."""
    parser.add_argument("--harmonization-branch", default=DEFAULT_HARMONIZATION_BRANCH, metavar="BRANCH",
                        help="Branch of kanta_lab_harmonisation_public to read harmonisationTable.tsv from "
                             "(default: %(default)s)")


_SOURCE: str | None = None  # where the table was read from, once loaded


def harmonisation_table_source() -> str:
    """Where the table was read from (the URL, or the fallback file), for log lines; loads it if needed."""
    get_harmonisation_table()
    return _SOURCE


@lru_cache(maxsize=1)
def get_harmonisation_table(verbose: bool = False, timeout: float = 15.0) -> pd.DataFrame:
    """The columns of harmonisationTable.tsv the scripts use, as strings, empty cells as "NA" (the engine's missing
    value, also for "no unit"). Read from the repo's branch, else from PREPROCESSING_TABLE_FILE (with a warning)."""
    global _SOURCE
    url = HARMONISATION_TABLE_URL_TEMPLATE.format(branch=_HARMONIZATION_BRANCH)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            raw = response.read()
        _SOURCE = url
    except (URLError, OSError) as e:
        if not PREPROCESSING_TABLE_FILE.exists():
            raise FileNotFoundError(f"Could not fetch {url} ({e}) and there is no {PREPROCESSING_TABLE_FILE} "
                                    f"to fall back on") from e
        warnings.warn(f"Could not fetch {url} ({e}); using {PREPROCESSING_TABLE_FILE} (as of its last engine run)")
        raw, _SOURCE = PREPROCESSING_TABLE_FILE.read_bytes(), str(PREPROCESSING_TABLE_FILE)
    if verbose:
        print(f"[reference_data] harmonisationTable.tsv from {_SOURCE}")
    t = pd.read_csv(io.BytesIO(raw), sep="\t", dtype=str, keep_default_na=False)
    missing = [c for c in TABLE_COLUMNS if c not in t.columns]
    if missing:
        raise ValueError(f"{_SOURCE}: missing columns {missing}")
    for c in OPTIONAL_COLUMNS:
        if c not in t.columns:
            t[c] = ""
    return t[TABLE_COLUMNS + OPTIONAL_COLUMNS].replace("", "NA")


def linear_conversion(cf: str) -> str | None:
    """A table CONVERSION as the scripts' 'a' or 'a*X+b' form: a plain factor as is, a formula in X (e.g.
    '(X+23.50)/10.93', '703*X+0') evaluated to its linear form; None when it is neither (or not linear)."""
    cf = str(cf).strip()
    if cf in ("", "NA"):
        return None
    try:
        float(cf)
        return cf
    except ValueError:
        pass
    if "X" not in cf or not _FORMULA.match(cf):
        return None
    try:
        f = [eval(cf, {"__builtins__": {}}, {"X": x}) for x in (0.0, 1.0, 2.0)]  # noqa: S307 (digits, X, + - * / ( ) only)
    except (SyntaxError, ZeroDivisionError, NameError, TypeError):
        return None
    a, b = f[1] - f[0], f[0]
    if abs((f[2] - f[1]) - a) > 1e-9 * max(1.0, abs(a)):
        return None
    return f"{a:.10g}" if b == 0 else f"{a:.10g}*X{b:+.10g}"


@lru_cache(maxsize=1)
def get_mapping(verbose: bool = False) -> pd.DataFrame:
    """The mapping: MAPPING_STATUS / OMOP_ID / OMOP_QUANTITY per (TEST_NAME_ABBREVIATION, MEASUREMENT_UNIT), with
    MEASUREMENT_UNIT the unit after the table's fix (UNIT): the unit the engine output's rows carry. A (test, fixed unit) reached from several units keeps its
    APPROVED row first. "NA" for missing values, as in the engine."""
    t = get_harmonisation_table(verbose=verbose)
    m = pd.DataFrame({
        "TEST_NAME_ABBREVIATION": t["TEST_NAME"],
        "MEASUREMENT_UNIT": t["UNIT"],
        "harmonization_omop::OMOP_ID": t["concept_id"],
        "harmonization_omop::OMOP_QUANTITY": t["has_property"],
        "harmonization_omop::MAPPING_STATUS": t["mapping_status"],
    }).drop_duplicates()
    m = m.assign(_o=(m["harmonization_omop::MAPPING_STATUS"] != "APPROVED")).sort_values("_o", kind="stable")
    return m.drop_duplicates(["TEST_NAME_ABBREVIATION", "MEASUREMENT_UNIT"]).drop(columns="_o").reset_index(drop=True)


@lru_cache(maxsize=1)
def get_pair_reasons(verbose: bool = False) -> dict[tuple[str, str], str]:
    """(TEST_NAME_ABBREVIATION, MEASUREMENT_UNIT after the fix) -> the table's own explanation of a row that is not
    approved: ignore_mapping_reason, else mapping_warning_messages ("" when it gives none)."""
    t = get_harmonisation_table(verbose=verbose)
    t = t[t["mapping_status"] != "APPROVED"]
    why = t["ignore_mapping_reason"].where(t["ignore_mapping_reason"] != "NA", t["mapping_warning_messages"])
    return {k: ("" if w == "NA" else w) for k, w in zip(zip(t["TEST_NAME"], t["UNIT"]), why)}


@lru_cache(maxsize=1)
def get_concept_names(verbose: bool = False) -> dict[str, str]:
    """concept id -> concept name, over every row with a concept."""
    t = get_harmonisation_table(verbose=verbose)
    t = t[~t["concept_id"].isin(["NA", "0"]) & (t["concept_name"] != "NA")]
    return dict(zip(t["concept_id"], t["concept_name"]))


@lru_cache(maxsize=1)
def get_unit_conversion(verbose: bool = False) -> pd.DataFrame:
    """The conversions: per (OMOP_QUANTITY, source unit, harmonised unit) the factor, from the APPROVED rows with a conversion (source unit = the fixed UNIT, harmonised unit in UCUM
    as the engine output carries it). A (quantity, unit, harmonised unit) with one factor across its concepts holds
    for the whole quantity (ONLY_TO_OMOP_CONCEPTS empty); one whose concepts disagree gets a row per concept with
    ONLY_TO_OMOP_CONCEPTS set. Formulas are given as 'a*X+b' (linear_conversion); a non-linear one is kept as written
    (the scripts list it apart, untested)."""
    t = get_harmonisation_table(verbose=verbose)
    r = t[(t["mapping_status"] == "APPROVED") & (t["CONVERSION"] != "NA") & ~t["concept_id"].isin(["NA", "0"])
          & (t["has_property"] != "NA") & (t["HARMONISED_UNIT"] != "NA")].copy()
    r["CF"] = [linear_conversion(c) or c for c in r["CONVERSION"]]
    r = r[["has_property", "UNIT", "HARMONISED_UNIT", "CF", "concept_id"]].drop_duplicates()
    key = ["has_property", "UNIT", "HARMONISED_UNIT"]
    n_cf = r.groupby(key)["CF"].transform("nunique")
    shared = r[n_cf == 1].drop_duplicates(key).assign(ONLY=pd.NA)
    own = r[n_cf > 1].assign(ONLY=lambda d: d["concept_id"])
    df = pd.concat([shared, own], ignore_index=True).drop(columns="concept_id")
    df.columns = ["harmonization_omop::OMOP_QUANTITY", "MEASUREMENT_UNIT", "harmonization_omop::MEASUREMENT_UNIT",
                  "harmonization_omop::CONVERSION_FACTOR", "ONLY_TO_OMOP_CONCEPTS"]
    return df.reset_index(drop=True)


@lru_cache(maxsize=1)
def get_unit_fix_rules(verbose: bool = False) -> dict[tuple[str, str], str]:
    """The secondary-injection rules: (test, unit before the fix) -> fixed unit, the table's rows whose UNIT differs
    from MEASUREMENT_UNIT ("NA" = no unit)."""
    t = get_harmonisation_table(verbose=verbose)
    f = t[t["UNIT"] != t["MEASUREMENT_UNIT"]]
    return dict(zip(zip(f["TEST_NAME"], f["MEASUREMENT_UNIT"]), f["UNIT"]))


def read_unit_fixes(path) -> dict[tuple[str, str], str]:
    """Unit-fix rules from a TSV in the harmonisation table's columns (TEST_NAME, MEASUREMENT_UNIT, UNIT; empty = no
    unit), e.g. the stand-in rules of a synthetic test set: (test, unit before the fix) -> fixed unit."""
    t = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False).replace("", "NA")
    f = t[t["UNIT"] != t["MEASUREMENT_UNIT"]]
    return dict(zip(zip(f["TEST_NAME"], f["MEASUREMENT_UNIT"]), f["UNIT"]))
