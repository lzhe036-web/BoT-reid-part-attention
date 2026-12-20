#!/usr/bin/env python
"""Validate completed G2-E intervention evidence and export a deterministic archive."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import tarfile

BASE = "63761021a40693694f037d850066deb2237a5c41"
SEED123_SHA = "cefa60cd3cd0b336ee9e77ed1d683c0339ec0969928f9fb9b17ef8fb76eb4f96"
SEED42_SHA = "74f8bdd1197a41c890f04c160527c9656343ad72167d6661696df43a802f7c1e"
SEED42_TRAINING_SHA = "dbdcdf524137b93d0cdbe6216d6851953308c23f"
REQUIRED = ("README.md", "retrieval_metrics.csv", "fixed_mean_weights.csv",
            "calibration_per_sample.tsv", "run_manifest.json", "config_source.yml",
            "config_resolved.yml", "validation_report.json", "code_diff.patch",
            "test_results.txt", "evaluation_samples.tsv")
METRICS = ("rank1_percent", "rank5_percent", "rank10_percent", "map_percent")
WEIGHTS = ("w2", "w4", "w6")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def number(value, label):
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid number for " + label) from exc
    if not math.isfinite(value):
        raise ValueError("Non-finite number for " + label)
    return value


def rows(path, delimiter=","):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def validate(directory):
    directory = Path(directory).resolve(strict=True)
    if not directory.is_dir():
        raise ValueError("Result directory does not exist")
    for name in REQUIRED:
        p = directory / name
        if p.is_symlink() or not p.is_file() or p.stat().st_size == 0:
            raise ValueError("Missing, empty, or symlinked required file: " + name)
    manifest = json.loads((directory / "run_manifest.json").read_text(encoding="utf-8"))
    report = json.loads((directory / "validation_report.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete" or manifest.get("baseline_commit") != BASE:
        raise ValueError("Run incomplete or original baseline identity mismatch")
    if not re.fullmatch(r"[0-9a-f]{40}", str(manifest.get("experiment_code_sha", ""))):
        raise ValueError("Missing experiment code commit")
    if any(report.get(flag) is not True for flag in
           ("dynamic_equivalence", "same_eval_samples", "identity_verified", "full_evaluation")):
        raise ValueError("Required validation flags are not all true")
    seed = manifest.get("seed")
    if type(seed) is not int or seed not in (42, 123):
        raise ValueError("Unsupported or missing seed")
    if type(manifest.get("selected_epoch")) is not int or manifest["selected_epoch"] <= 0:
        raise ValueError("Selected epoch is missing")
    checkpoint = Path(manifest.get("checkpoint_path", ""))
    sha = manifest.get("checkpoint_sha256")
    if not checkpoint.is_file() or not re.fullmatch(r"[0-9a-f]{64}", str(sha)):
        raise ValueError("Checkpoint or checkpoint SHA256 is missing")
    if digest(checkpoint) != sha:
        raise ValueError("Checkpoint SHA256 mismatch")
    if seed == 123 and (sha != SEED123_SHA or manifest.get("selected_epoch") != 120):
        raise ValueError("seed=123 checkpoint identity mismatch")
    if seed == 42 and (sha != SEED42_SHA or manifest.get("selected_epoch") != 120 or
                       manifest.get("training_code_sha") != SEED42_TRAINING_SHA):
        raise ValueError("seed=42 checkpoint or training identity mismatch")
    tolerance = number(manifest.get("dynamic_tolerance_pp"), "dynamic tolerance")
    if tolerance <= 0 or tolerance > 0.01:
        raise ValueError("Dynamic tolerance must be > 0 and <= 0.01 percentage points")
    metrics_rows = rows(directory / "retrieval_metrics.csv")
    modes = {r.get("mode"): r for r in metrics_rows}
    if len(metrics_rows) != 3 or set(modes) != {"dynamic", "fixed_mean", "equal"}:
        raise ValueError("Exactly one result for each of the three modes is required")
    for mode, row in modes.items():
        for field in METRICS:
            value = number(row.get(field), mode + ":" + field)
            if not 0 <= value <= 100:
                raise ValueError("Metric outside percentage range")
    ref = manifest.get("reference_metrics")
    if not isinstance(ref, dict):
        raise ValueError("Reference metrics missing")
    for field in ("rank1_percent", "map_percent"):
        if abs(number(modes["dynamic"].get(field), field) - number(ref.get(field), field)) > tolerance:
            raise ValueError("Dynamic metric differs from recorded reference: " + field)
    if seed == 123 and (abs(number(ref["rank1_percent"], "reference rank1") - 94.62589025497437) > 1e-9 or
                        abs(number(ref["map_percent"], "reference mAP") - 87.5462583934686) > 1e-9):
        raise ValueError("seed=123 historical reference mismatch")
    if seed == 42 and (abs(number(ref["rank1_percent"], "reference rank1") - 94.95249390602112) > 1e-9 or
                       abs(number(ref["map_percent"], "reference mAP") - 87.81679071397187) > 1e-9):
        raise ValueError("seed=42 historical reference mismatch")
    calib = rows(directory / "calibration_per_sample.tsv", "\t")
    if not calib or manifest.get("calibration_sample_count") != len(calib):
        raise ValueError("Calibration count mismatch or empty samples")
    if manifest.get("calibration_split") != "market1501_train_test_transform_no_random_augmentation":
        raise ValueError("Calibration split or preprocessing provenance mismatch")
    if manifest.get("calibration_sample_sha256") != digest(directory / "calibration_per_sample.tsv"):
        raise ValueError("Calibration sample list SHA256 mismatch")
    if manifest.get("evaluation_sample_sha256") != digest(directory / "evaluation_samples.tsv"):
        raise ValueError("Evaluation sample list SHA256 mismatch")
    query_count = manifest.get("evaluation_query_count")
    gallery_count = manifest.get("evaluation_gallery_count")
    if (type(query_count) is not int or query_count <= 0 or type(gallery_count) is not int or
            gallery_count <= 0 or len(rows(directory / "evaluation_samples.tsv", "\t")) != query_count + gallery_count):
        raise ValueError("Evaluation sample counts mismatch")
    keys = [r.get("sample_key") for r in calib]
    if any(not key for key in keys) or len(set(keys)) != len(keys):
        raise ValueError("Calibration sample keys are missing or duplicated")
    vectors = []
    for row in calib:
        w = [number(row.get(k), k) for k in WEIGHTS]
        if min(w) < 0 or abs(sum(w) - 3.0) > 1e-4:
            raise ValueError("Invalid per-sample calibration weights")
        vectors.append(w)
    avg_rows = rows(directory / "fixed_mean_weights.csv")
    if len(avg_rows) != 1:
        raise ValueError("Expected one frozen mean weight row")
    for index, name in enumerate(WEIGHTS):
        avg = math.fsum(vector[index] for vector in vectors) / len(vectors)
        if abs(avg - number(avg_rows[0].get(name), name)) > 1e-6:
            raise ValueError("Frozen mean cannot be recomputed: " + name)
    files = []
    for p in sorted(directory.rglob("*")):
        if p.is_symlink():
            raise ValueError("Symlinks are not permitted in result packages")
        if p.is_file() and p.name != "SHA256SUMS":
            if p.suffix.lower() in (".pt", ".pth", ".tar", ".gz"):
                raise ValueError("Checkpoint or archive in result directory")
            files.append(p)
    return directory, files


def package(directory, archive):
    directory, files = validate(directory)
    archive = Path(archive).absolute()
    checksum_path = Path(str(archive) + ".sha256")
    if archive.exists() or checksum_path.exists():
        raise ValueError("Refusing to overwrite archive or checksum")
    if directory == archive.parent or directory in archive.parents:
        raise ValueError("Archive must be outside result directory")
    sums = "".join("{}  {}\n".format(digest(p), p.relative_to(directory).as_posix()) for p in files)
    sums_path = directory / "SHA256SUMS"
    if sums_path.exists():
        if sums_path.is_symlink() or sums_path.read_text(encoding="utf-8") != sums:
            raise ValueError("Existing SHA256SUMS does not match results")
    else:
        with sums_path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(sums)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with archive.open("xb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz:
            with tarfile.open(fileobj=gz, mode="w") as tar:
                for p in files + [sums_path]:
                    data = p.read_bytes()
                    info = tarfile.TarInfo((Path(directory.name) / p.relative_to(directory)).as_posix())
                    info.size = len(data)
                    info.mode = 0o644
                    info.mtime = info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    tar.addfile(info, io.BytesIO(data))
    with checksum_path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write("{}  {}\n".format(digest(archive), archive.name))
    return archive, checksum_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--archive", required=True)
    args = parser.parse_args()
    archive, checksum = package(args.result_dir, args.archive)
    print("archive={}".format(archive))
    print("sha256={}".format(checksum))


if __name__ == "__main__":
    main()
