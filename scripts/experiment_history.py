"""Merge diagnostic attempts into a CSV that can be carried between Kaggle sessions."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "docs/experiments/experiment_comparison.csv"
ATTEMPT = re.compile(r"^(H(?:[2-8]\.\d+|8\.5[ab])-\d{8}T\d{6}Z-[0-9a-f]{8})(?: \(\d+\))?$")
FIELDS = (
    "experiment", "scenario", "quality_acc", "goodput_per_min", "ttft_p50", "ttft_p95",
    "tpot_p50", "tpot_p95", "e2e_p50", "errors", "timeouts", "gpu0_pct", "gpu1_pct",
    "attempt", "mode", "status", "commit", "quality_n", "quality_correct",
    "published_baseline_score", "e2e_p95", "model_revision",
)


def normalize(row):
    return {field: str(row[field]) if row.get(field) is not None else "" for field in FIELDS}


def rows_for_attempt(attempt, summary, commit, model_revision=""):
    quality = summary.get("quality") or {}
    common = {**{key: summary[key] for key in ("experiment", "mode", "status")},
              "attempt": attempt, "commit": commit, "model_revision": model_revision,
              "quality_acc": quality.get("acc"), "quality_n": quality.get("n")}
    if quality.get("n") and quality.get("acc") is not None:
        common["quality_correct"] = round(quality["acc"] * quality["n"])
    rows = []
    for row in summary["rows"]:
        gpu = row.get("gpu") or {}
        rows.append(normalize({**common, **row,
                               "gpu0_pct": gpu.get("0", {}).get("utilization_pct"),
                               "gpu1_pct": gpu.get("1", {}).get("utilization_pct")}))
    if not rows:
        rows.append(normalize({**common, "scenario": "Quality" if summary["mode"] == "quality-only" else ""}))
    return rows


def read_attempt(path):
    name = path.stem if path.is_file() else path.name
    match = ATTEMPT.fullmatch(name)
    if not match:
        return []
    if path.is_dir():
        if not (path / "diagnostic_summary.json").is_file():
            return []
        files = {name: (path / name).read_bytes() for name in
                 ("diagnostic_summary.json", "git_commit.txt", "requested_config.json") if (path / name).is_file()}
    else:
        sidecar = path.with_suffix(".zip.sha256")
        if sidecar.is_file():
            expected = sidecar.read_text(encoding="ascii").split()[0]
            checksum = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    checksum.update(block)
            if checksum.hexdigest() != expected:
                raise ValueError(f"Archive SHA-256 mismatch: {path.name}")
        with ZipFile(path) as archive:
            files = {name: archive.read(name) for name in
                     ("diagnostic_summary.json", "git_commit.txt", "requested_config.json") if name in archive.namelist()}
    summary = json.loads(files["diagnostic_summary.json"])
    if summary.get("attempt", match[1]) != match[1]:
        raise ValueError(f"Attempt ID disagrees with diagnostic summary: {path.name}")
    requested = json.loads(files.get("requested_config.json", b"{}"))
    return rows_for_attempt(match[1], summary, files.get("git_commit.txt", b"").decode().strip(),
                            requested.get("model_revision", ""))


def source_rows(path):
    if path.suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as stream:
            yield from (normalize(row) for row in csv.DictReader(stream))
    elif path.is_file() or ATTEMPT.fullmatch(path.name):
        yield from read_attempt(path)
    else:
        for item in sorted(path.rglob("*")):
            if item.is_dir() or item.suffix == ".zip":
                yield from read_attempt(item)


def update_history(output, sources, reference=REFERENCE):
    rows = {}
    for path in (reference, output, *sources):
        if not path.exists():
            continue
        for row in source_rows(path):
            key = (row["attempt"], row["scenario"]) if row["attempt"] else tuple(row.values())
            if key in rows:
                for field, value in row.items():
                    if value:
                        if rows[key][field] and rows[key][field] != value:
                            raise ValueError(f"Conflicting {field} for {row['attempt']} {row['scenario']}")
                        rows[key][field] = value
            else:
                rows[key] = row
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            writer = csv.DictWriter(stream, FIELDS)
            writer.writeheader()
            writer.writerows(rows.values())
        os.replace(temporary, output)
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)
    return list(rows.values())


def quality_passes(rows, experiment, commit):
    return len({row["attempt"] for row in rows if row["attempt"]
                and row["experiment"] == experiment and row["commit"] == commit
                and row["mode"] == "quality-only"
                and row["status"] == "complete" and row["scenario"] == "Quality"
                and row["quality_n"] == "300" and int(row["quality_correct"] or 0) >= 222})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("sources", type=Path, nargs="*")
    args = parser.parse_args()
    rows = update_history(args.output, args.sources)
    print(f"Saved {len(rows)} history rows to {args.output}")


if __name__ == "__main__":
    main()
