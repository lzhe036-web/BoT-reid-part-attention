"""Fail-closed provenance verification for the original seed-42 G2-E run.

This older run has a different, separately archived formal-result schema from
the multiseed runs. Never manufacture a multiseed manifest for it.
"""
from __future__ import absolute_import

import json
import math
from pathlib import Path

from tools.g2e_ablation_evidence import (
    _json, _load_configs, _require, _same_path, _validate_config,
    _verify_model_source, sha256, MODEL_SHA256,
)

TRAIN_COMMIT = "dbdcdf524137b93d0cdbe6216d6851953308c23f"
CHECKPOINT_NAME = "resnet50_checkpoint_22320.pt"
PACKAGE_DIR = "g2_e_alpha0p3_delivery_20260908T115833Z-71944"
EXPECTED_SHA256 = {
    "formal": "2238932893b4917f79d2ce6ea361ed84b10227788945e796e442392232f23350",
    "manifest": "a8edd428637f143c553c96bb61537b12b671cebc16a19c1f04aae856582d4eb9",
    "repro": "84b3423d02761a0b8f06b2d835ee40058007e55d6c8835419217a0bc355e7aaa",
    "source": "3a56212d94a078353249e103f7325fd2f678565e01e950990f7e83b48419248b",
    "resolved": "9aef0e53e47a06be2f2773f7388f727ab913795643b9ae9e71a2a3d82fe4569c",
    "history": "0d1d3b67ef88112a20d70ec8eb51bc375cac7ee5f73cfec86d7b6ee4c47e8c2d",
    "checkpoint": "74f8bdd1197a41c890f04c160527c9656343ad72167d6661696df43a802f7c1e",
}
METRICS = ("rank1_percent", "rank5_percent", "rank10_percent", "map_percent")
RULE = "highest Rank-1; if tied, highest mAP; if still tied, earliest epoch"


def verify_formal42(run_dir, repo=None):
    """Validate original formal-run evidence, weights, configs and selection.

    Expected layout: original output directory, with its published evidence
    copied into PACKAGE_DIR and its original history and checkpoint at root.
    Recorded checkpoint and output paths must resolve to that directory.
    """
    root = Path(run_dir).resolve()
    package = root / PACKAGE_DIR
    paths = {
        "formal": package / "formal_result.json",
        "manifest": package / "run_manifest.json",
        "repro": package / "reproducibility.json",
        "source": package / "config_source.yml",
        "resolved": package / "config_resolved.yml",
        "history": root / "validation_history.jsonl",
        "checkpoint": root / CHECKPOINT_NAME,
    }
    for name, path in paths.items():
        _require(path.is_file(), "missing seed42 {}: {}".format(name, path))
        _require(sha256(path) == EXPECTED_SHA256[name],
                 "seed42 {} hash mismatch".format(name))

    formal, manifest, repro = (_json(paths[name]) for name in ("formal", "manifest", "repro"))
    _require(formal.get("seed") == manifest.get("seed") == repro.get("seed") == 42,
             "seed42 metadata seed mismatch")
    _require(formal.get("commit") == manifest.get("training_commit") ==
             repro.get("code", {}).get("commit") == TRAIN_COMMIT,
             "seed42 training commit mismatch")
    _require(formal.get("branch") == manifest.get("branch") ==
             repro.get("code", {}).get("branch") == "codex/g2-e-static-dynamic-alpha0p3-tau0p5",
             "seed42 training branch mismatch")
    _require(repro.get("code", {}).get("dirty") is False, "seed42 training source was dirty")
    _verify_model_source(TRAIN_COMMIT, MODEL_SHA256,
                         repo or Path(__file__).resolve().parents[1])

    cfg = _load_configs(paths["source"], paths["resolved"])
    _validate_config(cfg, 42)
    _require(_same_path(cfg.OUTPUT_DIR, root), "seed42 original output path mismatch")
    chain = repro.get("seed_chain", {})
    _require(all(chain.get(key) == 42 for key in (
        "source_config_seed", "resolved_config_seed", "applied_training_seed",
        "reproducibility_metadata_seed")), "seed42 inconsistent seed chain")
    rc = repro.get("configuration", {})
    _require(rc.get("cli_overrides") == [], "seed42 unverified configuration overrides")
    _require(rc.get("source_file_sha256") == manifest.get("source_config_sha256") ==
             formal.get("evidence", {}).get("config_sha256") == EXPECTED_SHA256["source"],
             "seed42 source configuration hash disagreement")
    _require(rc.get("resolved_file_sha256") == manifest.get("resolved_config_sha256") ==
             EXPECTED_SHA256["resolved"], "seed42 resolved configuration hash disagreement")
    _require(manifest.get("reproducibility_sha256") == EXPECTED_SHA256["repro"],
             "seed42 reproducibility hash disagreement")
    _require(formal.get("evidence", {}).get("validation_history_sha256") == EXPECTED_SHA256["history"],
             "seed42 history hash disagreement")
    _require(_same_path(formal.get("evidence", {}).get("validation_history", ""), paths["history"]),
             "seed42 history path mismatch")

    for data in (formal, manifest):
        _require(data.get("fusion_mode") == "static_concat_plus_gated_residual" and
                 data.get("fusion_formula") == "concat(g,(1+0.3*w2)z2,(1+0.3*w4)z4,(1+0.3*w6)z6)" and
                 data.get("static_dynamic_alpha") == 0.3 and
                 data.get("gating_temperature") == 0.5 and
                 data.get("gating_input_dim") == 2816 and
                 data.get("descriptor_dim") == 2816 and
                 data.get("controller") == "Linear(2816,3)",
                 "seed42 original fusion identity mismatch")
        ckpt = data.get("selected_checkpoint", {})
        _require(ckpt.get("epoch") == 120 and ckpt.get("global_iteration") == 22320 and
                 ckpt.get("sha256") == EXPECTED_SHA256["checkpoint"] and
                 _same_path(ckpt.get("path", ""), paths["checkpoint"]),
                 "seed42 selected checkpoint identity mismatch")
    _require(formal.get("gate_normalization") == manifest.get("gating_normalization") == "scaled_softmax",
             "seed42 gate normalization mismatch")
    _require(formal.get("checkpoint_selection_rule") == RULE, "seed42 selection rule mismatch")

    rows = [json.loads(line) for line in paths["history"].read_text(encoding="utf-8").splitlines() if line.strip()]
    _require(rows, "seed42 empty validation history")
    for row in rows:
        for key in ("epoch", "global_iteration") + METRICS:
            _require(type(row.get(key)) in (int, float) and math.isfinite(row[key]),
                     "seed42 invalid history {}".format(key))
        _require(row.get("feat_norm") == "yes" and row.get("neck_feat") == "after" and
                 row.get("re_ranking") == "no", "seed42 evaluation protocol mismatch")
    best = max(rows, key=lambda row: (row["rank1_percent"], row["map_percent"], -row["epoch"]))
    _require(best["epoch"] == 120 and best["global_iteration"] == 22320,
             "seed42 validation selection mismatch")
    metrics = formal.get("metrics", {})
    for key in METRICS:
        _require(type(metrics.get(key)) in (int, float) and
                 math.isclose(metrics[key], best[key], rel_tol=0.0, abs_tol=1e-10),
                 "seed42 selected {} mismatch".format(key))
    return {"run_dir": str(root), "checkpoint_path": str(paths["checkpoint"]),
            "checkpoint_sha256": EXPECTED_SHA256["checkpoint"], "baseline_commit": TRAIN_COMMIT,
            "seed": 42, "selected_epoch": best["epoch"],
            "reference_metrics": {key: best[key] for key in METRICS}, "cfg": cfg}
