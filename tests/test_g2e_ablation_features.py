import unittest

import torch
from torch import nn

from tools.g2e_ablation_features import (
    extract_components, fused_descriptor, three_mode_descriptors,
    validate_weights, verify_original_forward,
)


class FakeHead(nn.Module):
    scales = (2, 4, 6)

    def forward(self, x):
        z = x.flatten(1)[:, :256]
        return z, z * 0.5, z * 2.0


class FakeGate(nn.Module):
    gating_input = 'concat_global_local'
    temperature = 0.5

    def __init__(self):
        super().__init__()
        self.controller = nn.Linear(2816, 3)

    def forward(self, g, zs):
        logits = self.controller(torch.cat((g,) + zs, dim=1))
        p = torch.softmax(logits / self.temperature, dim=1)
        return logits, p, 3.0 * p


class FakeModel(nn.Module):
    multi_granularity_part = True
    multi_granularity_dynamic_gating = True
    multi_granularity_static_dynamic_residual = True
    multi_granularity_static_dynamic_alpha = 0.3
    part_attention = False
    neck = 'bnneck'
    neck_feat = 'after'

    def __init__(self):
        super().__init__()
        self.base = nn.Identity()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.multi_granularity_part_head = FakeHead()
        self.multi_granularity_dynamic_gate = FakeGate()
        self.bottleneck = nn.BatchNorm1d(2816)
        self._last_dynamic_gating = None

    def forward(self, x):
        fm = self.base(x)
        g = self.gap(fm).flatten(1)
        zs = self.multi_granularity_part_head(fm)
        _, p, w = self.multi_granularity_dynamic_gate(g, zs)
        self._last_dynamic_gating = {'probabilities': p.detach(), 'weights': w.detach()}
        fused = torch.cat((g,) + tuple(z * (1 + 0.3 * w[:, i:i + 1])
                                       for i, z in enumerate(zs)), dim=1)
        return self.bottleneck(fused) if self.neck_feat == 'after' else fused


class FeatureInterventionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = FakeModel().eval()
        self.images = torch.randn(3, 2048, 1, 1)

    def test_original_and_modes(self):
        verify_original_forward(self.model, self.images)
        with torch.no_grad():
            g, zs, p, w = extract_components(self.model, self.images)
            results = three_mode_descriptors(self.model, g, zs, w, [0.5, 1.0, 1.5])
            self.assertEqual(set(results), {'dynamic', 'fixed_mean', 'equal'})
            self.assertTrue(torch.allclose(results['dynamic'], self.model(self.images)))
            self.assertEqual(tuple(results['equal'].shape), (3, 2816))
            self.assertTrue(torch.allclose(p.sum(1), torch.ones(3)))
            self.assertTrue(torch.allclose(w.sum(1), torch.full((3,), 3.0)))
            self.model.neck_feat = 'before'
            raw = three_mode_descriptors(self.model, g, zs, w, [0.5, 1.0, 1.5])
            self.assertTrue(torch.equal(raw['equal'][:, :2048], g))
            for i, z in enumerate(zs):
                self.assertTrue(torch.allclose(raw['equal'][:, 2048+i*256:2048+(i+1)*256], z * 1.3))
                coefficient = 1 + 0.3 * [0.5, 1.0, 1.5][i]
                self.assertTrue(torch.allclose(raw['fixed_mean'][:, 2048+i*256:2048+(i+1)*256], z * coefficient))

    def test_invalid_weights_and_identity_rejected(self):
        for weights in (torch.tensor([[1., 1., float('nan')]]),
                        torch.tensor([[1., 1., 0.]]),
                        torch.tensor([[-1., 2., 2.]])):
            with self.assertRaises(ValueError):
                validate_weights(weights)
        self.model.multi_granularity_static_dynamic_alpha = 0.5
        with self.assertRaises(ValueError):
            extract_components(self.model, self.images)
        self.model.multi_granularity_static_dynamic_alpha = 0.3
        self.model.train()
        with self.assertRaises(ValueError):
            extract_components(self.model, self.images)

    def test_original_baseline_forward_with_real_part_and_gate_heads(self):
        from tests.test_g2_e_static_dynamic_alpha0p3_tau0p5 import model
        original = model(True).eval()
        with torch.no_grad():
            torch.nn.init.normal_(original.multi_granularity_dynamic_gate.controller.weight, std=.01)
            report = verify_original_forward(original, torch.randn(2, 3, 8, 4))
        self.assertLessEqual(report['descriptor_max_abs_error'], 1e-6)


if __name__ == '__main__':
    unittest.main()
