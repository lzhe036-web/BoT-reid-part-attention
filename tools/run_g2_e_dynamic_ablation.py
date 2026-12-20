#!/usr/bin/env python
"""Evaluate inference-only gate interventions on an evidence-verified G2-E run."""
import argparse
import csv
import hashlib
import json
import os
import platform
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import torch
from torch.utils.data import DataLoader
from data.collate_batch import val_collate_fn
from data.datasets import ImageDataset, init_dataset
from data.transforms import build_transforms
from modeling import build_model
from tools.analyze_dynamic_gating import _state_dict
from tools.g2e_ablation_features import extract_components, three_mode_descriptors, verify_original_forward
from tools.g2e_ablation_evidence import verify_run
from tools.g2e_ablation_seed42 import verify_formal42
from utils.reid_metric import R1_mAP
from utils.reproducibility import seed_everything

BASELINE = '63761021a40693694f037d850066deb2237a5c41'
MODES = ('dynamic', 'fixed_mean', 'equal')
EXPECTED_COUNTS = (12936, 3368, 15913)


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True).strip()


def dump_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_rows(path, fields, rows, delimiter=','):
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter=delimiter, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def split_rows(entries, root, split):
    result, keys = [], set()
    for image, pid, cam in entries:
        relative = Path(image).resolve().relative_to(Path(root).resolve()).as_posix()
        key = split + '|' + relative
        if key in keys:
            raise ValueError('Duplicate sample path: ' + key)
        keys.add(key)
        result.append({'sample_key': key, 'relative_path': relative, 'pid': int(pid), 'camid': int(cam)})
    if not result:
        raise ValueError('Empty ' + split + ' split')
    return result


def loader(entries, transform, batch_size, workers):
    return DataLoader(ImageDataset(entries, transform), batch_size=batch_size,
                      shuffle=False, drop_last=False, num_workers=workers,
                      collate_fn=val_collate_fn)


def check_batch_metadata(expected, position, pids, camids):
    if len(pids) != len(camids):
        raise ValueError('PID/camera batch length mismatch')
    actual = [(int(pid), int(cam)) for pid, cam in zip(pids, camids)]
    planned = [(row['pid'], row['camid']) for row in expected[position:position + len(actual)]]
    if actual != planned:
        raise ValueError('Data-loader sample order or identity changed')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', required=True)
    p.add_argument('--seed', type=int, choices=(42, 123), required=True)
    p.add_argument('--output-dir', required=True, help='new independent output directory')
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--batch-size', type=int, default=None)
    p.add_argument('--smoke', action='store_true', help='bounded functional test only; no retrieval metrics')
    args = p.parse_args()
    if args.workers < 0 or (args.batch_size is not None and args.batch_size <= 0):
        raise ValueError('workers and batch size must be nonnegative/positive')
    if os.environ.get('PYTHONHASHSEED') != str(args.seed):
        raise ValueError('Set PYTHONHASHSEED to the requested seed before starting Python')
    if not args.smoke and git('status', '--porcelain', '--untracked-files=all'):
        raise ValueError('Official run requires a clean committed experiment worktree')
    code_sha = git('rev-parse', 'HEAD')
    if git('merge-base', BASELINE, code_sha) != BASELINE:
        raise ValueError('Experiment code is not descended from required baseline')
    evidence = verify_run(args.run_dir, args.seed) if args.seed == 123 else verify_formal42(args.run_dir)
    cfg = evidence['cfg']
    if cfg.TEST.RE_RANKING != 'no':
        raise ValueError('Only the original no-reranking evaluation protocol is supported')
    reproducibility = seed_everything(args.seed)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable; choose another machine or explicitly use --device cpu')
    out = Path(args.output_dir).resolve()
    run = Path(args.run_dir).resolve()
    if out == run or run in out.parents or out in run.parents or out == ROOT or ROOT in out.parents:
        raise ValueError('Output must be independent of training and code directories')
    out.mkdir(parents=True, exist_ok=False)
    dump_json(out / 'status.json', {'status': 'running', 'smoke': args.smoke})
    test_env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    tests = subprocess.run([sys.executable, '-B', '-m', 'unittest',
                            'tests.test_g2e_ablation_features',
                            'tests.test_g2e_ablation_evidence',
                            'tests.test_g2e_ablation_seed42',
                            'tests.test_g2e_ablation_runner',
                            'tests.test_package_g2_e_dynamic_ablation', '-v'],
                           cwd=str(ROOT), env=test_env, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
    (out / 'test_results.txt').write_text(tests.stdout, encoding='utf-8')
    if tests.returncode:
        raise ValueError('Required tests failed; see test_results.txt')
    transform = build_transforms(cfg, is_train=False)
    dataset = init_dataset(cfg.DATASETS.NAMES, root=cfg.DATASETS.ROOT_DIR, verbose=False)
    train = list(dataset.train)
    query, gallery = list(dataset.query), list(dataset.gallery)
    if (len(train), len(query), len(gallery)) != EXPECTED_COUNTS:
        raise ValueError('Market1501 split counts differ from full expected dataset: {}'.format(
            (len(train), len(query), len(gallery))))
    train_meta = split_rows(train, cfg.DATASETS.ROOT_DIR, 'train')
    query_meta = split_rows(query, cfg.DATASETS.ROOT_DIR, 'query')
    gallery_meta = split_rows(gallery, cfg.DATASETS.ROOT_DIR, 'gallery')
    if args.smoke:
        train, train_meta = train[:16], train_meta[:16]
        query, query_meta = query[:8], query_meta[:8]
        gallery, gallery_meta = gallery[:16], gallery_meta[:16]
    batch_size = args.batch_size or int(cfg.TEST.IMS_PER_BATCH)
    model_cfg = cfg.clone()
    model_cfg.defrost()
    model_cfg.MODEL.PRETRAIN_CHOICE = 'none'
    model_cfg.MODEL.PRETRAIN_PATH = ''
    model_cfg.freeze()
    model = build_model(model_cfg, int(dataset.num_train_pids))
    checkpoint = torch.load(str(evidence['checkpoint_path']), map_location='cpu')
    model.load_state_dict(_state_dict(checkpoint), strict=True)
    model.to(args.device).eval()
    calibration, position = [], 0
    with torch.no_grad():
        for images, pids, camids in loader(train, transform, batch_size, args.workers):
            check_batch_metadata(train_meta, position, pids, camids)
            _, _, _, weights = extract_components(model, images.to(args.device))
            for row, weight in zip(train_meta[position:position + len(weights)], weights.cpu().double().tolist()):
                calibration.append(dict(row, w2=weight[0], w4=weight[1], w6=weight[2]))
            position += len(weights)
    if position != len(train_meta):
        raise ValueError('Calibration sample count mismatch')
    means = [sum(row['w' + str(k)] for row in calibration) / len(calibration) for k in (2, 4, 6)]
    if abs(sum(means) - 3.0) > 1e-5:
        raise ValueError('Calibration weights do not sum to 3')
    write_rows(out / 'calibration_per_sample.tsv', ['sample_key', 'relative_path', 'pid', 'camid', 'w2', 'w4', 'w6'], calibration, '\t')
    write_rows(out / 'fixed_mean_weights.csv', ['w2', 'w4', 'w6'], [dict(zip(('w2', 'w4', 'w6'), means))])
    eval_meta = query_meta + gallery_meta
    write_rows(out / 'evaluation_samples.tsv', ['sample_key', 'relative_path', 'pid', 'camid'], eval_meta, '\t')
    evaluators = {mode: R1_mAP(len(query), max_rank=50, feat_norm=cfg.TEST.FEAT_NORM) for mode in MODES}
    for evaluator in evaluators.values():
        evaluator.reset()
    position, equivalent = 0, None
    with torch.no_grad():
        for images, pids, camids in loader(query + gallery, transform, batch_size, args.workers):
            check_batch_metadata(eval_meta, position, pids, camids)
            images = images.to(args.device)
            if equivalent is None:
                equivalent = verify_original_forward(model, images)
            g, zs, _, dynamic = extract_components(model, images)
            outputs = three_mode_descriptors(model, g, zs, dynamic, means)
            for mode in MODES:
                evaluators[mode].update((outputs[mode], pids, camids))
            position += len(images)
    if position != len(eval_meta) or equivalent is None:
        raise ValueError('Evaluation sample count mismatch')
    if args.seed == 123:
        source_cfg, resolved_cfg = run / 'config.yml', run / 'output' / 'config_resolved.yml'
    else:
        package = run / 'g2_e_alpha0p3_delivery_20260908T115833Z-71944'
        source_cfg, resolved_cfg = package / 'config_source.yml', package / 'config_resolved.yml'
    shutil.copy2(source_cfg, out / 'config_source.yml')
    shutil.copy2(resolved_cfg, out / 'config_resolved.yml')
    (out / 'code_diff.patch').write_text(git('diff', BASELINE, code_sha), encoding='utf-8')
    report = {'identity_verified': True, 'dynamic_equivalence': True,
              'same_eval_samples': True, 'full_evaluation': not args.smoke,
              'forward_errors': equivalent, 'query_count': len(query), 'gallery_count': len(gallery)}
    dump_json(out / 'validation_report.json', report)
    if args.smoke:
        dump_json(out / 'status.json', {'status': 'smoke_only', 'message': 'No retrieval metrics produced'})
        print('smoke_only=' + str(out))
        return
    results = []
    for mode in MODES:
        cmc, m_ap = evaluators[mode].compute()
        results.append({'mode': mode, 'rank1_percent': float(cmc[0] * 100),
                        'rank5_percent': float(cmc[4] * 100), 'rank10_percent': float(cmc[9] * 100),
                        'map_percent': float(m_ap * 100)})
    ref = evidence['reference_metrics']
    dynamic = results[0]
    tolerance = 0.01
    for key in ('rank1_percent', 'map_percent'):
        if abs(dynamic[key] - float(ref[key])) > tolerance:
            dump_json(out / 'status.json', {'status': 'baseline_mismatch', 'dynamic': dynamic, 'reference': ref})
            raise ValueError('Dynamic full evaluation differs from historical reference: ' + key)
    for row in results:
        row['seed'] = args.seed
        row['rank1_delta_pp'] = row['rank1_percent'] - dynamic['rank1_percent']
        row['map_delta_pp'] = row['map_percent'] - dynamic['map_percent']
    write_rows(out / 'retrieval_metrics.csv', ['seed', 'mode', 'rank1_percent', 'rank5_percent', 'rank10_percent', 'map_percent', 'rank1_delta_pp', 'map_delta_pp'], results)
    manifest = {'status': 'complete', 'seed': args.seed, 'baseline_commit': BASELINE,
                'experiment_code_sha': code_sha, 'checkpoint_path': str(evidence['checkpoint_path']),
                'training_code_sha': evidence['baseline_commit'],
                'checkpoint_sha256': evidence['checkpoint_sha256'], 'selected_epoch': evidence['selected_epoch'],
                'reference_metrics': ref, 'dynamic_tolerance_pp': tolerance,
                'calibration_sample_count': len(calibration), 'evaluation_query_count': len(query),
                'evaluation_gallery_count': len(gallery), 'fixed_mean': means,
                'calibration_split': 'market1501_train_test_transform_no_random_augmentation',
                'command': sys.argv, 'torch_version': torch.__version__, 'device': args.device,
                'python_version': platform.python_version(), 'platform': platform.platform(),
                'cuda_build_version': torch.version.cuda,
                'gpu_name': torch.cuda.get_device_name(0) if args.device == 'cuda' else None,
                'reproducibility': reproducibility,
                'model_construction': 'pretrained loading disabled; complete selected checkpoint loaded strict=True',
                'test_feat_norm': cfg.TEST.FEAT_NORM, 'test_neck_feat': cfg.TEST.NECK_FEAT,
                'test_re_ranking': cfg.TEST.RE_RANKING,
                'calibration_sample_sha256': hashlib.sha256((out / 'calibration_per_sample.tsv').read_bytes()).hexdigest(),
                'evaluation_sample_sha256': hashlib.sha256((out / 'evaluation_samples.tsv').read_bytes()).hexdigest()}
    (out / 'README.md').write_text('# G2-E inference-only gate intervention\n\n'
        'This is an inference-time intervention, not independently retrained ablations.\n\n'
        'Fusion: concat(g, (1+0.3*w2)z2, (1+0.3*w4)z4, (1+0.3*w6)z6). '
        'Dynamic uses per-image w=3p; fixed_mean freezes mean w; equal sets w=[1,1,1].\n\n'
        'Calibration: every Market1501 training image once with the deterministic evaluation '
        'transform; no random augmentation; frozen w=mean(3p). The identical fixed mean applies '
        'to all query and gallery images. See calibration_per_sample.tsv and fixed_mean_weights.csv.\n\n'
        'All modes use the same checkpoint, query/gallery order, BNNeck and full evaluation protocol. '
        'Feature normalization: {}; neck feature: {}; re-ranking: {}.\n\n'
        'Training seed: {}; selected epoch: {}; checkpoint SHA256: {}.\n\n'
        'Reproduction command (run from the recorded clean code checkout):\n\n    {}\n'.format(
            cfg.TEST.FEAT_NORM, cfg.TEST.NECK_FEAT, cfg.TEST.RE_RANKING,
            args.seed, evidence['selected_epoch'], evidence['checkpoint_sha256'],
            shlex.join(sys.argv)), encoding='utf-8')
    dump_json(out / 'run_manifest.json', manifest)
    dump_json(out / 'status.json', {'status': 'complete'})
    print('complete=' + str(out))


if __name__ == '__main__':
    main()
