"""Synthetic formal-run fixtures; no private checkpoint or external path required."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from config import cfg as defaults
from tools import g2e_ablation_seed42 as verifier
from utils.config_serialization import serialize_cfg_node_yaml


class Seed42FormalEvidenceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.package = self.root / verifier.PACKAGE_DIR
        self.package.mkdir()
        self.paths = {
            'source': self.package / 'config_source.yml',
            'resolved': self.package / 'config_resolved.yml',
            'formal': self.package / 'formal_result.json',
            'manifest': self.package / 'run_manifest.json',
            'repro': self.package / 'reproducibility.json',
            'history': self.root / 'validation_history.jsonl',
            'checkpoint': self.root / verifier.CHECKPOINT_NAME,
        }
        self.checkpoint = self.paths['checkpoint']
        self.checkpoint.write_bytes(b'synthetic checkpoint, not a model')
        m = {
            'NAME': 'resnet50', 'MULTI_GRANULARITY_PART': True,
            'MULTI_GRANULARITY_PART_SCALES': [2, 4, 6], 'MULTI_GRANULARITY_PART_DIM': 256,
            'MULTI_GRANULARITY_PART_AGGREGATION': 'mean', 'MULTI_GRANULARITY_PART_FUSION': 'concat',
            'MULTI_GRANULARITY_DYNAMIC_GATING': True, 'MULTI_GRANULARITY_GATING_INPUT': 'concat_global_local',
            'MULTI_GRANULARITY_GATING_TAU': 0.5, 'MULTI_GRANULARITY_GATING_NORMALIZATION': 'scaled_softmax',
            'MULTI_GRANULARITY_STATIC_DYNAMIC_RESIDUAL': True, 'MULTI_GRANULARITY_STATIC_DYNAMIC_ALPHA': 0.3,
        }
        source = {'SEED': 42, 'OUTPUT_DIR': str(self.root), 'DATASETS': {'NAMES': 'market1501'},
                  'MODEL': m, 'TEST': {'NECK_FEAT': 'after', 'FEAT_NORM': 'yes', 'RE_RANKING': 'no'}}
        self.paths['source'].write_text(yaml.safe_dump(source), encoding='utf-8')
        cfg = defaults.clone()
        cfg.merge_from_file(str(self.paths['source']))
        self.paths['resolved'].write_text(serialize_cfg_node_yaml(cfg), encoding='utf-8')
        self.metrics = dict(rank1_percent=94.95249390602112, rank5_percent=98.5154390335083,
                            rank10_percent=99.02018904685974, map_percent=87.81679071397187)
        self.rows = [dict(epoch=40, global_iteration=7440, rank1_percent=90., rank5_percent=97.,
                          rank10_percent=98., map_percent=80., feat_norm='yes', neck_feat='after', re_ranking='no'),
                     dict(epoch=120, global_iteration=22320, **self.metrics, feat_norm='yes',
                          neck_feat='after', re_ranking='no')]
        self.paths['history'].write_text(''.join(json.dumps(row) + '\n' for row in self.rows), encoding='utf-8')
        self.identity = dict(fusion_mode='static_concat_plus_gated_residual',
                             fusion_formula='concat(g,(1+0.3*w2)z2,(1+0.3*w4)z4,(1+0.3*w6)z6)',
                             static_dynamic_alpha=0.3, gating_temperature=0.5, gating_input_dim=2816,
                             descriptor_dim=2816, controller='Linear(2816,3)')
        self.selected = dict(epoch=120, global_iteration=22320, path=str(self.checkpoint),
                             sha256=verifier.sha256(self.checkpoint))
        source_hash = verifier.sha256(self.paths['source'])
        resolved_hash = verifier.sha256(self.paths['resolved'])
        self.repro = dict(seed=42, code={'commit': verifier.TRAIN_COMMIT,
            'branch': 'codex/g2-e-static-dynamic-alpha0p3-tau0p5', 'dirty': False},
            configuration={'cli_overrides': [], 'source_file_sha256': source_hash,
                           'resolved_file_sha256': resolved_hash},
            seed_chain={key: 42 for key in ('source_config_seed', 'resolved_config_seed',
                                            'applied_training_seed', 'reproducibility_metadata_seed')})
        self._write_json('repro', self.repro)
        self.formal = dict(self.identity, seed=42, commit=verifier.TRAIN_COMMIT,
            branch='codex/g2-e-static-dynamic-alpha0p3-tau0p5', selected_checkpoint=self.selected,
            gate_normalization='scaled_softmax', checkpoint_selection_rule=verifier.RULE, metrics=self.metrics,
            evidence={'config_sha256': source_hash, 'validation_history': str(self.paths['history']),
                      'validation_history_sha256': verifier.sha256(self.paths['history'])})
        self.manifest = dict(self.identity, seed=42, training_commit=verifier.TRAIN_COMMIT,
            branch='codex/g2-e-static-dynamic-alpha0p3-tau0p5', selected_checkpoint=self.selected,
            gating_normalization='scaled_softmax', source_config_sha256=source_hash,
            resolved_config_sha256=resolved_hash, reproducibility_sha256=verifier.sha256(self.paths['repro']))
        self._write_json('formal', self.formal)
        self._write_json('manifest', self.manifest)
        self.expected = {key: verifier.sha256(path) for key, path in self.paths.items()}
        expected_mock = patch.object(verifier, 'EXPECTED_SHA256', self.expected)
        expected_mock.start()
        self.addCleanup(expected_mock.stop)
        model_mock = patch.object(verifier, '_verify_model_source')
        model_mock.start()
        self.addCleanup(model_mock.stop)

    def _write_json(self, key, value):
        self.paths[key].write_text(json.dumps(value), encoding='utf-8')

    def test_verified_formal42(self):
        result = verifier.verify_formal42(self.root)
        self.assertEqual(result['seed'], 42)
        self.assertEqual(result['selected_epoch'], 120)
        self.assertEqual(result['reference_metrics'], self.metrics)
        self.assertEqual(result['checkpoint_sha256'], self.expected['checkpoint'])

    def test_each_file_missing_is_rejected(self):
        for name, path in self.paths.items():
            with self.subTest(name=name):
                original = path.read_bytes()
                path.unlink()
                try:
                    with self.assertRaisesRegex(ValueError, 'missing seed42'):
                        verifier.verify_formal42(self.root)
                finally:
                    path.write_bytes(original)

    def test_each_file_tampering_is_rejected(self):
        for name, path in self.paths.items():
            with self.subTest(name=name):
                original = path.read_bytes()
                path.write_bytes(original + b'X')
                try:
                    with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                        verifier.verify_formal42(self.root)
                finally:
                    path.write_bytes(original)

    def test_centered_fusion_rejected_even_if_hash_is_refreshed(self):
        self.formal['fusion_formula'] = 'concat(g,(1+0.3*(w2-1))z2,...)'
        self._write_json('formal', self.formal)
        self.expected['formal'] = verifier.sha256(self.paths['formal'])
        with self.assertRaisesRegex(ValueError, 'fusion identity mismatch'):
            verifier.verify_formal42(self.root)

    def test_bad_selected_metric_rejected_even_if_hash_is_refreshed(self):
        self.formal['metrics']['map_percent'] = 1.0
        self._write_json('formal', self.formal)
        self.expected['formal'] = verifier.sha256(self.paths['formal'])
        with self.assertRaisesRegex(ValueError, 'selected map_percent mismatch'):
            verifier.verify_formal42(self.root)

    def test_wrong_seed_rejected_even_if_hash_is_refreshed(self):
        self.formal['seed'] = 123
        self._write_json('formal', self.formal)
        self.expected['formal'] = verifier.sha256(self.paths['formal'])
        with self.assertRaisesRegex(ValueError, 'seed mismatch'):
            verifier.verify_formal42(self.root)


if __name__ == '__main__':
    unittest.main()
