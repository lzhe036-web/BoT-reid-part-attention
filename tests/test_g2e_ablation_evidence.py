import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import yaml

from config import cfg as defaults
from tools import g2e_ablation_evidence as evidence
from utils.config_serialization import serialize_cfg_node_yaml


class G2EAblationEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.out = self.root / 'output'
        self.out.mkdir()
        self.cfg = defaults.clone()
        self.cfg.SEED = 123
        self.cfg.DATASETS.NAMES = 'market1501'
        m = self.cfg.MODEL
        m.NAME = 'resnet50'
        m.MULTI_GRANULARITY_PART = True
        m.MULTI_GRANULARITY_PART_SCALES = [2, 4, 6]
        m.MULTI_GRANULARITY_PART_DIM = 256
        m.MULTI_GRANULARITY_PART_AGGREGATION = 'mean'
        m.MULTI_GRANULARITY_PART_FUSION = 'concat'
        m.MULTI_GRANULARITY_DYNAMIC_GATING = True
        m.MULTI_GRANULARITY_GATING_INPUT = 'concat_global_local'
        m.MULTI_GRANULARITY_GATING_TAU = 0.5
        m.MULTI_GRANULARITY_GATING_NORMALIZATION = 'scaled_softmax'
        m.MULTI_GRANULARITY_STATIC_DYNAMIC_RESIDUAL = True
        m.MULTI_GRANULARITY_STATIC_DYNAMIC_ALPHA = 0.3
        self.cfg.TEST.NECK_FEAT = 'after'
        self.cfg.TEST.FEAT_NORM = 'yes'
        self.cfg.TEST.RE_RANKING = 'no'
        source = {'SEED': 123, 'DATASETS': {'NAMES': 'market1501'}, 'MODEL': {
            k: getattr(m, k) for k in ('NAME', 'MULTI_GRANULARITY_PART',
            'MULTI_GRANULARITY_PART_SCALES', 'MULTI_GRANULARITY_PART_DIM',
            'MULTI_GRANULARITY_PART_AGGREGATION', 'MULTI_GRANULARITY_PART_FUSION',
            'MULTI_GRANULARITY_DYNAMIC_GATING', 'MULTI_GRANULARITY_GATING_INPUT',
            'MULTI_GRANULARITY_GATING_TAU', 'MULTI_GRANULARITY_GATING_NORMALIZATION',
            'MULTI_GRANULARITY_STATIC_DYNAMIC_RESIDUAL', 'MULTI_GRANULARITY_STATIC_DYNAMIC_ALPHA')},
            'TEST': {'NECK_FEAT': 'after', 'FEAT_NORM': 'yes', 'RE_RANKING': 'no'}}
        (self.root / 'config.yml').write_text(yaml.safe_dump(source), encoding='utf-8')
        (self.out / 'config_resolved.yml').write_text(serialize_cfg_node_yaml(self.cfg), encoding='utf-8')
        self.checkpoint = self.out / 'resnet50_checkpoint_22320.pt'
        self.checkpoint.write_bytes(b'fixture, not a real checkpoint')
        self.history = [
            dict(epoch=40, global_iteration=7440, rank1_percent=90.0, rank5_percent=97.0,
                 rank10_percent=98.0, map_percent=80.0, feat_norm='yes', neck_feat='after', re_ranking='no'),
            dict(epoch=120, global_iteration=22320, rank1_percent=94.0, rank5_percent=98.0,
                 rank10_percent=99.0, map_percent=87.0, feat_norm='yes', neck_feat='after', re_ranking='no'),
        ]
        (self.out / 'validation_history.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in self.history), encoding='utf-8')
        self.selected = dict(method='G2-E', seed=123, selected_epoch=120, global_iteration=22320,
                             rank1_percent=94.0, rank5_percent=98.0, rank10_percent=99.0,
                             map_percent=87.0, checkpoint=str(self.checkpoint),
                             selection_rule='maximum Rank-1; tie-break with maximum mAP')
        self.write_json(self.root / 'selected_metrics.json', self.selected)
        self.repro = dict(seed=123, code={'commit': evidence.BASELINE},
                          seed_chain={k: 123 for k in ('source_config_seed', 'resolved_config_seed',
                                                       'applied_training_seed', 'reproducibility_metadata_seed')},
                          configuration={'source_file_sha256': evidence.sha256(self.root / 'config.yml'),
                                         'resolved_file_sha256': evidence.sha256(self.out / 'config_resolved.yml'),
                                         'cli_overrides': []})
        self.write_json(self.out / 'reproducibility.json', self.repro)
        self.manifest = dict(seed=123, project_commit=evidence.BASELINE, model_source_sha256=evidence.MODEL_SHA256,
                             config_sha256=evidence.sha256(self.root / 'config.yml'),
                             checkpoints=[{'path': str(self.checkpoint), 'sha256': evidence.sha256(self.checkpoint)}],
                             artifacts=[{'path': str(path), 'sha256': evidence.sha256(path)} for path in
                                        (self.root / 'config.yml', self.out / 'config_resolved.yml',
                                         self.root / 'selected_metrics.json', self.out / 'validation_history.jsonl',
                                         self.out / 'reproducibility.json')])
        self.write_json(self.root / 'run_manifest.json', self.manifest)
        self.known = dict(checkpoint=evidence.sha256(self.checkpoint), source=evidence.sha256(self.root / 'config.yml'),
                          resolved=evidence.sha256(self.out / 'config_resolved.yml'),
                          selected=evidence.sha256(self.root / 'selected_metrics.json'),
                          history=evidence.sha256(self.out / 'validation_history.jsonl'))
        self.model_mock = patch.object(evidence, '_verify_model_source')
        self.model_mock.start()
        self.addCleanup(self.model_mock.stop)
        self.known_mock = patch.object(evidence, 'KNOWN_SEED123', self.known)
        self.known_mock.start()
        self.addCleanup(self.known_mock.stop)

    @staticmethod
    def write_json(path, value):
        path.write_text(json.dumps(value), encoding='utf-8')

    def test_valid_and_cfg_is_yacs(self):
        result = evidence.verify_run(self.root, 123)
        self.assertEqual(result['selected_epoch'], 120)
        self.assertEqual(result['checkpoint_sha256'], self.known['checkpoint'])
        self.assertEqual(result['cfg'].MODEL.MULTI_GRANULARITY_STATIC_DYNAMIC_ALPHA, 0.3)
        self.assertEqual(result['cfg'].clone().SEED, 123)

    def test_checkpoint_tamper_is_rejected(self):
        self.checkpoint.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'checkpoint hash'):
            evidence.verify_run(self.root, 123)

    def test_seed_mismatch_and_other_seed_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'seed mismatch'):
            evidence.verify_run(self.root, 42)
        with self.assertRaisesRegex(ValueError, 'seed must'):
            evidence.verify_run(self.root, 2026)

    def test_selection_mismatch_even_if_file_hash_is_updated(self):
        self.selected['selected_epoch'] = 40
        self.write_json(self.root / 'selected_metrics.json', self.selected)
        self.known['selected'] = evidence.sha256(self.root / 'selected_metrics.json')
        for item in self.manifest['artifacts']:
            if item['path'] == str(self.root / 'selected_metrics.json'):
                item['sha256'] = self.known['selected']
        self.write_json(self.root / 'run_manifest.json', self.manifest)
        with self.assertRaisesRegex(ValueError, 'selected epoch'):
            evidence.verify_run(self.root, 123)

    def test_configuration_identity_mismatch_is_rejected(self):
        self.cfg.MODEL.MULTI_GRANULARITY_STATIC_DYNAMIC_ALPHA = 0.5
        (self.out / 'config_resolved.yml').write_text(serialize_cfg_node_yaml(self.cfg), encoding='utf-8')
        for item in self.manifest['artifacts']:
            if item['path'] == str(self.out / 'config_resolved.yml'):
                item['sha256'] = evidence.sha256(self.out / 'config_resolved.yml')
        self.write_json(self.root / 'run_manifest.json', self.manifest)
        with self.assertRaisesRegex(ValueError, 'configurations differ'):
            evidence.verify_run(self.root, 123)

    def test_evaluation_cli_overrides_are_not_assumed_safe(self):
        self.repro['configuration']['cli_overrides'] = ['MODEL.MULTI_GRANULARITY_GATING_TAU', '1.0']
        self.write_json(self.out / 'reproducibility.json', self.repro)
        for item in self.manifest['artifacts']:
            if item['path'] == str(self.out / 'reproducibility.json'):
                item['sha256'] = evidence.sha256(self.out / 'reproducibility.json')
        self.write_json(self.root / 'run_manifest.json', self.manifest)
        with self.assertRaisesRegex(ValueError, 'CLI configuration overrides'):
            evidence.verify_run(self.root, 123)

    def test_source_model_modifications_are_rejected(self):
        self.model_mock.stop()
        with tempfile.TemporaryDirectory() as repo:
            path = Path(repo) / 'modeling'
            path.mkdir()
            (path / 'baseline.py').write_bytes(b'centered or modified implementation')
            with patch.object(evidence.subprocess, 'check_output', return_value=b'original blob'):
                with patch.object(evidence, 'MODEL_SHA256', evidence.hashlib.sha256(b'original blob').hexdigest()):
                    with self.assertRaisesRegex(ValueError, 'runtime model source differs'):
                        evidence._verify_model_source(evidence.BASELINE, evidence.MODEL_SHA256, repo)

    def test_training_source_verifier_checks_actual_original_blob(self):
        self.model_mock.stop()
        evidence._verify_model_source(evidence.BASELINE, evidence.MODEL_SHA256, Path(__file__).resolve().parents[1])


if __name__ == '__main__':
    unittest.main()
