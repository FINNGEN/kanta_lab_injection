#!/usr/bin/env python3
"""
injection_metadata.py

Writes injection_metadata.json next to injection_results.tsv: the settings the release was made with, the engine run
it was made from, and the sha256 of the injection_results.tsv it describes, so that kanta_lab_preprocessing (which
pins injection_results.tsv by its sha256) can say which thresholds are behind the units it injects.

  {"schema": 1,
   "results_file": "injection_results.tsv", "results_sha256": "...",
   "settings": {"min_count": 1000, "prevalence_threshold": 98, "min_target_n": 30, "min_subjects": 5,
                "dip_threshold": 0.05, "split_threshold": 0.15},
   "release_rules": {"min_subjects": 5, "min_dist_subjects": 60, "min_dist_records": 100},
   "input_engine_run": "<engine output parquet stem>",
   "code_commit": "<git sha of this repo when the release was made>", "code_dirty": false,
   "written": "YYYY-MM-DD", "source": "release" | "reconstructed", "unverified": [...]}

test_name_injection.py --inject writes it with every full run (source: release), with the arguments it ran with, and
--release copies it into data/ with the other release files. Run on its own, this script writes it for the release
already in data/ without re-running the injection (source: reconstructed):

  * min_count and prevalence_threshold from the first line of summary_table.md;
  * min_subjects, min_target_n, dip_threshold, split_threshold and the engine run from the private result cache
    (<dump-dir>/<input stem>_<hash>/results/*.json: each test's result is saved with the arguments it was computed
    with), reading only the tests that are in the release;
  * a setting the cache can't give (no cache, not on this machine, or result files written after the release was
    committed, so possibly by a later run) is set to its default and listed in
    "unverified"; code_commit is null (the code that made the release can't be known afterwards; the commit that
    released it is in git, and kanta_lab_preprocessing's refs lock records the commit it fetched).

It stops, writing nothing, when the cache holds more than one value of a setting for the released tests, or more than
one cache folder could be the release's (pass --cache).

Usage
-----
  python3 scripts/primary/injection_metadata.py [--data-dir data/] [--dump-dir DIR | --cache DIR] [--dry-run]
"""

import argparse
import datetime
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parents[1]          # scripts/
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from common import disclosure   # noqa: E402

SCHEMA = 1
FILENAME = "injection_metadata.json"
RESULTS = "injection_results.tsv"
REPO_DIR = Path(__file__).resolve().parents[2]
DUMP_DIR = "/mnt/disks/data/kanta/inject/tmp/"

# The defaults of test_name_injection.py's arguments that shape the release (its parser takes them from here)
DEFAULTS = {
    "min_count": 1000,             # minimum no-unit records per TEST_NAME
    "prevalence_threshold": 98,    # minimum dominant-unit prevalence (%) to be unambiguous
    "min_target_n": 30,            # minimum reference records a unit must have to be tested
    "min_subjects": disclosure.MIN_SUBJECTS,  # minimum people behind every analysed or published group
    "dip_threshold": 0.05,         # Hartigan dip test p-value threshold for bimodality
    "split_threshold": 0.15,       # minimum relative KS improvement to prefer a split
}
_FROM_CACHE = ("min_subjects", "min_target_n", "dip_threshold", "split_threshold")   # in the ambiguous pass's keys


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _git(*args):
    try:
        return subprocess.run(["git", "-C", str(REPO_DIR), *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build(results_path, settings, input_engine_run, source="release", unverified=()):
    """The metadata of results_path (an injection_results.tsv) made with `settings` (every key of DEFAULTS)."""
    missing = set(DEFAULTS) - set(settings)
    if missing:
        raise ValueError(f"settings missing: {', '.join(sorted(missing))}")
    if source == "release":
        commit = _git("rev-parse", "HEAD")
        status = _git("status", "--porcelain", "--", "scripts")
        dirty = None if status is None else bool(status)
    else:
        commit = dirty = None
    return {
        "schema": SCHEMA,
        "results_file": RESULTS,
        "results_sha256": sha256(results_path),
        "settings": {k: settings[k] for k in DEFAULTS},
        "release_rules": {"min_subjects": settings["min_subjects"],
                          "min_dist_subjects": disclosure.MIN_DIST_SUBJECTS,
                          "min_dist_records": disclosure.MIN_DIST_RECORDS},
        "input_engine_run": input_engine_run,
        "code_commit": commit,
        "code_dirty": dirty,
        "written": datetime.date.today().isoformat(),
        "source": source,
        "unverified": sorted(unverified),
    }


def write(path, meta):
    path = Path(path)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(meta, indent=2) + "\n")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# The release already in data/
# ---------------------------------------------------------------------------

_ACTIVE = re.compile(r"Active threshold:\s*([\d.]+)%\s*[—-]+\s*min count:\s*([\d,]+)")


def from_summary_table(path):
    """(prevalence_threshold, min_count) from summary_table.md's first line."""
    first = Path(path).read_text().splitlines()[0] if Path(path).exists() else ""
    m = _ACTIVE.search(first)
    if not m:
        raise SystemExit(f"{path}: no 'Active threshold: ..% — min count: ..' on its first line")
    prevalence = float(m.group(1))
    return int(prevalence) if prevalence.is_integer() else prevalence, int(m.group(2).replace(",", ""))


def released_tags(results_path):
    """The cache tags of the TEST_NAMEs in the release (test_name_injection.py: name with '/' and ' ' -> '_')."""
    with open(results_path) as fh:
        header = fh.readline().rstrip("\n").split("\t")
        i = header.index("TEST_NAME")
        names = {line.rstrip("\n").split("\t")[i] for line in fh if line.strip()}
    return {n.replace("/", "_").replace(" ", "_") for n in names}


def find_cache(dump_dir, tags):
    """The one <dump_dir>/<stem>_<hash>/ whose results/ hold the released tests, else stop."""
    found = []
    for d in sorted(Path(dump_dir).glob("*/results")):
        n = sum((d / f"{p}_{t}.json").exists() for t in tags for p in ("unambiguous", "ambiguous"))
        if n:
            found.append((d.parent, n))
    if not found:
        return None
    best = max(n for _, n in found)
    top = [d for d, n in found if n == best]
    if len(top) > 1:
        listing = "\n".join(f"  {d}  ({n} released tests cached)" for d, n in found)
        raise SystemExit(f"More than one cache folder could be the release's: pass --cache\n{listing}")
    return top[0]


def from_cache(cache_dir, tags, released_at=None):
    """{setting: value} for _FROM_CACHE, read from the released tests' cached keys; stops on conflicting values.
    Returns {} when a result file is newer than released_at (epoch seconds): a later run may have recomputed it."""
    values = {k: set() for k in _FROM_CACHE}
    n_files = n_newer = 0
    for p in ("unambiguous", "ambiguous"):
        for t in tags:
            f = Path(cache_dir) / "results" / f"{p}_{t}.json"
            if not f.exists():
                continue
            params = json.loads(f.read_text()).get("key", {}).get("params", {})
            n_files += 1
            n_newer += released_at is not None and f.stat().st_mtime > released_at
            for k in _FROM_CACHE:
                if k in params:
                    values[k].add(json.dumps(params[k]))
    print(f"Cache: {cache_dir} ({n_files} result files of released tests)")
    if n_newer:
        print(f"WARNING: {n_newer} of them were written after the release was committed (a later run may have "
              "recomputed them with other settings): not used")
        return {}
    conflicts = {k: sorted(v) for k, v in values.items() if len(v) > 1}
    if conflicts:
        raise SystemExit(f"{cache_dir}: the released tests were computed with different settings: {conflicts}. "
                         "Re-release with --force, or pass the right --cache")
    return {k: json.loads(next(iter(v))) for k, v in values.items() if v}


def released_at(results_path):
    """Commit time (epoch seconds) of results_path's last commit, or None (not committed / no git)."""
    t = _git("log", "-1", "--format=%ct", "--", str(Path(results_path).resolve()))
    return int(t) if t else None


def main():
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[2],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=REPO_DIR / "data",
                   help=f"Folder with the release ({RESULTS}, summary_table.md); the json is written here")
    p.add_argument("--dump-dir", type=Path, default=Path(DUMP_DIR),
                   help="test_name_injection.py's --dump-dir: the cache folder of the release is looked for in it")
    p.add_argument("--cache", type=Path, default=None,
                   help="The release's cache folder (<dump-dir>/<input stem>_<hash>), when more than one fits")
    p.add_argument("--dry-run", action="store_true", help="Print the json, don't write it")
    args = p.parse_args()

    results = args.data_dir / RESULTS
    if not results.exists():
        raise SystemExit(f"{results}: missing")
    prevalence, min_count = from_summary_table(args.data_dir / "summary_table.md")
    print(f"{args.data_dir / 'summary_table.md'}: min_count {min_count}, prevalence_threshold {prevalence}")

    tags = released_tags(results)
    cache = args.cache or (find_cache(args.dump_dir, tags) if args.dump_dir.is_dir() else None)
    cached = from_cache(cache, tags, released_at(results)) if cache else {}
    if not cache:
        print(f"No cache of the release found in {args.dump_dir}: {', '.join(_FROM_CACHE)} are the defaults")
    unverified = [k for k in _FROM_CACHE if k not in cached]
    settings = {**DEFAULTS, **cached, "min_count": min_count, "prevalence_threshold": prevalence}
    # <stem>_<8-hex hash>: the engine run is the stem
    run = re.sub(r"_[0-9a-f]{8}$", "", Path(cache).name) if cache else None

    meta = build(results, settings, run, source="reconstructed", unverified=unverified)
    text = json.dumps(meta, indent=2)
    if args.dry_run:
        print(text)
        return
    write(args.data_dir / FILENAME, meta)
    print(f"Wrote {args.data_dir / FILENAME}" + (f" (unverified: {', '.join(unverified)})" if unverified else ""))


if __name__ == "__main__":
    main()
