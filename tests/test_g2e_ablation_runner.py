import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from tests.test_g2e_ablation_features import FakeModel
from tools import run_g2_e_dynamic_ablation as runner


class FakeCfg:
    def __init__(self, root):
        self.MODEL = SimpleNamespace(PRETRAIN_CHOICE='imagenet', PRETRAIN_PATH='unused')
        self.DATASETS = SimpleNamespace(NAMES='market1501', ROOT_DIR=str(root))
        self.TEST = SimpleNamespace(IMS_PER_BATCH=2, RE_RANKING='no', FEAT_NORM='yes', NECK_FEAT='after')

    def clone(self):
        return FakeCfg(self.DATASETS.ROOT_DIR)

    def defrost(self):
        pass

    def freeze(self):
        pass


class FakeMetric:
    def __init__(self, *args, **kwargs):
        self.count = 0

    def reset(self):
        self.count = 0

    def update(self, batch):
        self.count += len(batch[0])

    def compute(self):
        if self.count != 4:
            raise ValueError('incorrect evaluation sample count')
        return np.array([.9, .91, .92, .93, .95, .96, .97, .98, .99, .99]), .8


class RunnerIntegrationTest(unittest.TestCase):
    def test_wrong_python_hash_seed_fails_before_run(self):
        argv = ['runner', '--run-dir', 'unused', '--seed', '123', '--output-dir', 'unused']
        with patch.dict(os.environ, {'PYTHONHASHSEED': '42'}), patch.object(sys, 'argv', argv):
            with self.assertRaisesRegex(ValueError, 'PYTHONHASHSEED'):
                runner.main()

    def execute(self, smoke, reference=90.0, seed=123):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = root / 'run'
            (run / 'output').mkdir(parents=True)
            (run / 'config.yml').write_text('source', encoding='utf-8')
            (run / 'output' / 'config_resolved.yml').write_text('resolved', encoding='utf-8')
            formal = run / 'g2_e_alpha0p3_delivery_20260908T115833Z-71944'
            formal.mkdir()
            (formal / 'config_source.yml').write_text('source42', encoding='utf-8')
            (formal / 'config_resolved.yml').write_text('resolved42', encoding='utf-8')
            data = root / 'data'
            data.mkdir()
            entries = [(str(data / ('image%d.jpg' % i)), i, 0) for i in range(8)]
            ds = SimpleNamespace(train=entries[:4], query=entries[4:6], gallery=entries[6:], num_train_pids=4)
            model = FakeModel().eval()
            model.load_state_dict = lambda *a, **k: None
            cfg = FakeCfg(data)
            evidence = {'cfg': cfg, 'checkpoint_path': str(run / 'model.pt'),
                        'checkpoint_sha256': 'a' * 64, 'selected_epoch': 120,
                        'baseline_commit': runner.BASELINE,
                        'reference_metrics': {'rank1_percent': reference, 'map_percent': 80.0}}
            def fake_loader(items, transform, batch_size, workers):
                for start in range(0, len(items), batch_size):
                    group = items[start:start + batch_size]
                    yield torch.ones(len(group), 2048, 1, 1), [x[1] for x in group], [x[2] for x in group]
            def fake_git(*args):
                if args[0] == 'status':
                    return ''
                if args[0] == 'merge-base':
                    return runner.BASELINE
                if args[0] == 'diff':
                    return 'diff --git a/test b/test\n'
                return 'b' * 40
            output = root / 'new-result'
            argv = ['runner', '--run-dir', str(run), '--seed', str(seed), '--device', 'cpu',
                    '--output-dir', str(output)] + (['--smoke'] if smoke else [])
            with patch.dict(runner.os.environ, {'PYTHONHASHSEED': str(seed)}), \
                 patch.object(sys, 'argv', argv), patch.object(runner, 'git', side_effect=fake_git), \
                 patch.object(runner, 'EXPECTED_COUNTS', (4, 2, 2)), \
                 patch.object(runner, 'verify_run', return_value=evidence), \
                 patch.object(runner, 'verify_formal42', return_value=evidence), \
                 patch.object(runner, 'build_transforms', return_value=None), \
                 patch.object(runner, 'init_dataset', return_value=ds), \
                 patch.object(runner, 'build_model', return_value=model), \
                 patch.object(runner, 'loader', side_effect=fake_loader), \
                 patch.object(runner, 'R1_mAP', FakeMetric), \
                 patch.object(runner, '_state_dict', return_value={}), \
                 patch.object(runner.torch, 'load', return_value={}), \
                 patch.object(runner.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout='tests OK')):
                if reference != 90.0:
                    with self.assertRaisesRegex(ValueError, 'historical reference'):
                        runner.main()
                    self.assertFalse((output / 'run_manifest.json').exists())
                    self.assertEqual(json.loads((output / 'status.json').read_text())['status'], 'baseline_mismatch')
                else:
                    runner.main()
                    status = json.loads((output / 'status.json').read_text())['status']
                    self.assertEqual(status, 'smoke_only' if smoke else 'complete')
                    self.assertEqual((output / 'retrieval_metrics.csv').exists(), not smoke)
                    if seed == 42:
                        self.assertEqual((output / 'config_source.yml').read_text(), 'source42')

    def test_smoke_is_not_formal(self):
        self.execute(True)

    def test_complete_synthetic_flow(self):
        self.execute(False)

    def test_baseline_mismatch_cannot_be_complete(self):
        self.execute(False, 91.0)

    def test_seed42_formal_layout_and_run(self):
        self.execute(False, seed=42)


if __name__ == '__main__':
    unittest.main()
