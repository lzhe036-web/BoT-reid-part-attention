# G2-E inference-only dynamic-gating intervention

This is a post-training inference intervention, not an ablation trained from
scratch. All three modes share one strictly loaded original G2-E checkpoint,
input images, unweighted features, BNNeck and full Market1501 evaluation.
Original training code baseline: `63761021a40693694f037d850066deb2237a5c41`.

* `dynamic`: the original sample-specific scaled softmax weights `w=3p`.
* `fixed_mean`: each of K2/K4/K6 is the average of the original `w` over every
  training image, evaluated once with deterministic test preprocessing. The
  frozen vector is applied equally to all query and gallery images.
* `equal`: `w=(1,1,1)` for every image.

All modes fuse `concat(g,(1+0.3*w2)z2,(1+0.3*w4)z4,(1+0.3*w6)z6)`.
Identity verification checks the selected checkpoint SHA and code/configuration
provenance; it does not infer identity from parameter shapes. The program
compares dynamic features and weights with the original forward, and refuses a
formal result if full dynamic mAP or Rank-1 differs from historical evidence by
more than 0.01 percentage points. No automatic switch to another dataset, seed,
checkpoint or evaluation protocol is allowed.

Run on the machine holding the original seed-123 run and its Market1501 data.
These commands require the environment dependencies already used to train the
model. Each output directory must be new. A smoke run performs bounded
calibration and inference only; it intentionally does not produce metrics.

```bash
cd /root/autodl-tmp/BoT-reid-g2-e-dynamic-gating-ablation
export OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=123
RUN=/root/autodl-tmp/experiments/BoT/market1501_multiseed8_20261211_191854/G2-E_seed123
STAMP="$(date -u +%Y%m%dT%H%M%SZ)-$$"
SMOKE="/root/autodl-tmp/analysis_outputs/g2_e_ablation_seed123_smoke_${STAMP}"
OUT="/root/autodl-tmp/analysis_outputs/g2_e_ablation_seed123_${STAMP}"
ARCHIVE="/root/autodl-tmp/exports/g2_e_ablation_seed123_${STAMP}.tar.gz"

python -B -m unittest tests.test_g2e_ablation_features tests.test_g2e_ablation_evidence tests.test_g2e_ablation_seed42 tests.test_g2e_ablation_runner tests.test_package_g2_e_dynamic_ablation -v
python -B tools/run_g2_e_dynamic_ablation.py --run-dir "$RUN" --seed 123 --output-dir "$SMOKE" --device cuda --smoke
```

Only after both commands succeed:

```bash
python -B tools/run_g2_e_dynamic_ablation.py --run-dir "$RUN" --seed 123 --output-dir "$OUT" --device cuda
```

Only after the full run prints `complete=...`:

```bash
python -B tools/package_g2_e_dynamic_ablation.py --result-dir "$OUT" --archive "$ARCHIVE"
cd /root/autodl-tmp/exports
sha256sum -c "$(basename "$ARCHIVE").sha256"
```

For seed 42 use the original formal result layout and set `PYTHONHASHSEED=42`.
The expected run directory is
`/root/autodl-tmp/experiments/BoT/c2_l03_mgdg_g2_e_static_dynamic_alpha0p3_tau0p5_seed42_market1501`.
It must contain the original `validation_history.jsonl`, selected checkpoint,
and `g2_e_alpha0p3_delivery_20260908T115833Z-71944` evidence directory. Exact
file hashes, original output paths, the seed chain, code and selection rule are
all checked; an incomplete or different record is rejected. Run the same smoke,
formal and package commands, changing `--seed 123` to `--seed 42` and using new,
independent output and archive paths. Do not train or load another checkpoint.

No checkpoint is included in an export archive. A new output path is mandatory
on retry; incomplete results are retained for diagnosis and rejected by packager.
