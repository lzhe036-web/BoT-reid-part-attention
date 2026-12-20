"""Fail-closed verification of original G2-E experiment provenance.

This module reads evidence only. It never changes a training run or checkpoint.
"""
from __future__ import absolute_import

import hashlib
import json
import math
import subprocess
from pathlib import Path

from yacs.config import CfgNode

from config import cfg as defaults
from utils.config_serialization import deserialize_cfg_node_yaml, cfg_node_to_plain_mapping

BASELINE = "63761021a40693694f037d850066deb2237a5c41"
ORIGINAL_COMMITS = {BASELINE, "dbdcdf524137b93d0cdbe6216d6851953308c23f"}
MODEL_SHA256 = "73291227fff07dfb9f2564510e48885a1a7029cf76a93285d06ce1afbe5f62fc"
KNOWN_SEED123 = {
    "checkpoint": "cefa60cd3cd0b336ee9e77ed1d683c0339ec0969928f9fb9b17ef8fb76eb4f96",
    "source": "4739b07815138f40a793b6bb07bdfe4d69882ee5b05bd66279876b105ee2ec6c",
    "resolved": "fa28c957698c25b35820a30c438ec522b7be88206790e9fdeac0c542a1968d0e",
    "selected": "7381c4c5fbdc11ff3c874852a963596ce356cbb28d153f571809db431eb725a9",
    "history": "960c3122bb8a9e31b895e5f175c53c3f10f83ac1868a7c771e42d6fc2fbb4d62",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError("G2-E evidence rejected: " + message)


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _same_path(first, second):
    return Path(first).resolve() == Path(second).resolve()


def _manifest_artifacts(value):
    """Yield explicit path/hash evidence regardless of manifest nesting."""
    if isinstance(value, dict):
        if isinstance(value.get("path"), str) and isinstance(value.get("sha256"), str):
            yield value
        for child in value.values():
            yield from _manifest_artifacts(child)
    elif isinstance(value, list):
        for child in value:
            yield from _manifest_artifacts(child)


def _verify_model_source(training_commit, recorded_hash, repo):
    _require(training_commit in ORIGINAL_COMMITS, "unrecognized original training commit")
    _require(recorded_hash == MODEL_SHA256, "unexpected training model source hash")
    repo = Path(repo).resolve()
    try:
        raw = subprocess.check_output(
            ["git", "-c", "safe.directory=" + repo.as_posix(), "-C", str(repo),
             "show", training_commit + ":modeling/baseline.py"], stderr=subprocess.STDOUT)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError("cannot verify the recorded training model git blob") from exc
    _require(hashlib.sha256(raw).hexdigest() == recorded_hash,
             "training commit model blob hash mismatch")
    current = (repo / "modeling" / "baseline.py").read_bytes()
    _require(current.replace(b"\r\n", b"\n") == raw.replace(b"\r\n", b"\n"),
             "runtime model source differs from original training model")


def _load_configs(source_path, resolved_path):
    source = defaults.clone()
    source.merge_from_file(str(source_path))
    decoded = deserialize_cfg_node_yaml(Path(resolved_path).read_text(encoding="utf-8"))
    # YACS merge decodes literal-like strings a second time (e.g. DEVICE_ID
    # "0" -> integer 0); the typed decoder already reconstructed exact types.
    resolved = CfgNode(decoded)
    _require(cfg_node_to_plain_mapping(source) == cfg_node_to_plain_mapping(resolved),
             "source and resolved configurations differ")
    resolved.freeze()
    return resolved


def _validate_config(cfg, seed):
    m = cfg.MODEL
    checks = [
        (int(cfg.SEED) == seed, "seed"),
        (str(cfg.DATASETS.NAMES).lower() in ("market1501", "('market1501',)"), "dataset"),
        (m.NAME == "resnet50", "backbone"),
        (m.MULTI_GRANULARITY_PART is True, "multi-granularity part"),
        (tuple(m.MULTI_GRANULARITY_PART_SCALES) == (2, 4, 6), "scale order"),
        (int(m.MULTI_GRANULARITY_PART_DIM) == 256, "part dimension"),
        (m.MULTI_GRANULARITY_PART_AGGREGATION == "mean", "part aggregation"),
        (m.MULTI_GRANULARITY_PART_FUSION == "concat", "part fusion"),
        (m.MULTI_GRANULARITY_DYNAMIC_GATING is True, "dynamic gating"),
        (m.MULTI_GRANULARITY_GATING_INPUT == "concat_global_local", "gate input"),
        (float(m.MULTI_GRANULARITY_GATING_TAU) == 0.5, "gate tau"),
        (m.MULTI_GRANULARITY_GATING_NORMALIZATION == "scaled_softmax", "normalization"),
        (m.MULTI_GRANULARITY_STATIC_DYNAMIC_RESIDUAL is True, "residual fusion"),
        (float(m.MULTI_GRANULARITY_STATIC_DYNAMIC_ALPHA) == 0.3, "alpha"),
        (cfg.TEST.NECK_FEAT == "after", "evaluation neck"),
        (cfg.TEST.FEAT_NORM == "yes", "feature normalization"),
        (cfg.TEST.RE_RANKING == "no", "re-ranking"),
    ]
    for ok, name in checks:
        _require(ok, "wrong " + name)


def verify_run(run_dir, seed, checkpoint=None, repo=None):
    """Validate train run identity; unsupported/incomplete evidence raises ValueError.

    `run_dir` must contain the multiseed run's manifest, selected metrics, source
    config, and output/{reproducibility,config_resolved,validation_history}.
    """
    _require(type(seed) is int and seed in (42, 123), "seed must be 42 or 123")
    root = Path(run_dir).resolve()
    out = root / "output"
    paths = {"source": root / "config.yml", "resolved": out / "config_resolved.yml",
             "selected": root / "selected_metrics.json",
             "history": out / "validation_history.jsonl",
             "repro": out / "reproducibility.json", "manifest": root / "run_manifest.json"}
    for name, path in paths.items():
        _require(path.is_file(), "missing {}: {}".format(name, path))
    manifest, selected, repro = (_json(paths[k]) for k in ("manifest", "selected", "repro"))
    artifacts = list(_manifest_artifacts(manifest))
    for key in ("source", "resolved", "selected", "history", "repro"):
        entries = [item for item in artifacts if _same_path(item["path"], paths[key])]
        _require(entries and all(item["sha256"] == sha256(paths[key]) for item in entries),
                 "manifest {} evidence hash missing or mismatched".format(key))
    for name, obj in (("manifest", manifest), ("selected", selected), ("repro", repro)):
        _require(obj.get("seed") == seed, name + " seed mismatch")
    _require(selected.get("method") == "G2-E", "selected method is not G2-E")
    _require(selected.get("selection_rule") == "maximum Rank-1; tie-break with maximum mAP",
             "unrecognized selection rule")
    train_commit = manifest.get("project_commit")
    _require(repro.get("code", {}).get("commit") == train_commit, "training commit mismatch")
    _verify_model_source(train_commit, manifest.get("model_source_sha256"),
                         repo or Path(__file__).resolve().parents[1])
    configuration = _load_configs(paths["source"], paths["resolved"])
    _validate_config(configuration, seed)
    chain = repro.get("seed_chain", {})
    _require(all(chain.get(key) == seed for key in ("source_config_seed", "resolved_config_seed",
                                                    "applied_training_seed", "reproducibility_metadata_seed")),
             "incomplete or inconsistent seed chain")
    rc = repro.get("configuration", {})
    _require(rc.get("cli_overrides") == [], "unverified CLI configuration overrides")
    for key, field in (("source", "source_file_sha256"), ("resolved", "resolved_file_sha256")):
        _require(rc.get(field) == sha256(paths[key]), key + " config hash mismatch")
    _require(manifest.get("config_sha256") == sha256(paths["source"]), "manifest source hash mismatch")
    selected_checkpoint = selected.get("checkpoint")
    _require(isinstance(selected_checkpoint, str), "selected checkpoint path missing")
    weight = Path(checkpoint or selected_checkpoint).resolve()
    _require(weight.is_file(), "selected checkpoint missing")
    _require(_same_path(weight, selected_checkpoint), "checkpoint is not the selected checkpoint")
    checkpoint_hash = sha256(weight)
    matches = [item for item in manifest.get("checkpoints", [])
               if isinstance(item, dict) and item.get("path") and _same_path(item["path"], weight)]
    _require(len(matches) == 1 and matches[0].get("sha256") == checkpoint_hash,
             "checkpoint hash or manifest identity mismatch")
    if seed == 123:
        for key in ("source", "resolved", "selected", "history"):
            _require(sha256(paths[key]) == KNOWN_SEED123[key], "seed123 known " + key + " hash mismatch")
        _require(checkpoint_hash == KNOWN_SEED123["checkpoint"], "seed123 known checkpoint hash mismatch")
        _require(train_commit == BASELINE, "seed123 training commit mismatch")
    rows = [json.loads(line) for line in paths["history"].read_text(encoding="utf-8").splitlines() if line.strip()]
    _require(rows, "empty validation history")
    for row in rows:
        for metric in ("epoch", "global_iteration", "rank1_percent", "map_percent", "rank5_percent", "rank10_percent"):
            _require(isinstance(row.get(metric), (int, float)) and math.isfinite(row[metric]), "invalid history " + metric)
        _require(row.get("feat_norm") == "yes" and row.get("neck_feat") == "after" and row.get("re_ranking") == "no", "history evaluation protocol mismatch")
    best = max(rows, key=lambda r: (r["rank1_percent"], r["map_percent"]))
    for key in ("epoch", "global_iteration"):
        selected_key = "selected_epoch" if key == "epoch" else key
        _require(selected.get(selected_key) == best[key], "selected " + key + " mismatch")
    for key in ("rank1_percent", "rank5_percent", "rank10_percent", "map_percent"):
        _require(isinstance(selected.get(key), (float, int)) and
                 math.isclose(selected[key], best[key], rel_tol=0.0, abs_tol=1e-10),
                 "selected " + key + " mismatch")
    return {"run_dir": str(root), "checkpoint_path": str(weight), "checkpoint_sha256": checkpoint_hash,
            "baseline_commit": train_commit, "seed": seed, "selected_epoch": best["epoch"],
            "reference_metrics": {k: best[k] for k in ("rank1_percent", "rank5_percent", "rank10_percent", "map_percent")},
            "cfg": configuration}
