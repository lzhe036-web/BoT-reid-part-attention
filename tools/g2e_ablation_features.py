"""Inference-only, shared-feature G2-E gate interventions.

This module does not change model parameters or the baseline forward method.
"""
import math

import torch


def validate_weights(weights, batch_size=None):
    """Validate [B,3] actual scaled-softmax weights, returning the tensor."""
    if not isinstance(weights, torch.Tensor) or weights.ndim != 2 or weights.shape[1] != 3:
        raise ValueError('weights must be a [B,3] tensor')
    if not weights.is_floating_point() or not torch.isfinite(weights).all():
        raise ValueError('weights must contain finite floating-point values')
    if batch_size is not None and weights.shape[0] != batch_size:
        raise ValueError('weights batch size differs from features')
    if torch.any(weights < 0):
        raise ValueError('scaled-softmax weights must be nonnegative')
    if not torch.allclose(weights.sum(1), torch.full_like(weights[:, 0], 3.0),
                          rtol=1e-5, atol=1e-5):
        raise ValueError('scaled-softmax weights must sum to 3 per sample')
    return weights


def extract_components(model, images):
    """Extract original pre-gate descriptors and gate values in eval mode.

    Returns (global_feature, scale_features, probabilities, dynamic_weights).
    The gate consumes the unweighted features as in the original G2-E.
    """
    if model.training:
        raise ValueError('model must be in eval mode')
    if not (model.multi_granularity_part and model.multi_granularity_dynamic_gating
            and model.multi_granularity_static_dynamic_residual):
        raise ValueError('model must use original G2-E residual gating')
    if getattr(model, 'part_attention', False):
        raise ValueError('unexpected additional part attention')
    if not math.isclose(float(model.multi_granularity_static_dynamic_alpha), 0.3, abs_tol=1e-9):
        raise ValueError('expected G2-E alpha=0.3')
    gate = model.multi_granularity_dynamic_gate
    if gate.gating_input != 'concat_global_local' or not math.isclose(float(gate.temperature), 0.5, abs_tol=1e-9):
        raise ValueError('expected concat_global_local gate with tau=0.5')
    if tuple(model.multi_granularity_part_head.scales) != (2, 4, 6):
        raise ValueError('expected scale order [2,4,6]')
    fmap = model.base(images)
    global_feature = model.gap(fmap).flatten(1)
    scale_features = model.multi_granularity_part_head(fmap)
    if global_feature.ndim != 2 or global_feature.shape[1] != 2048:
        raise ValueError('expected a 2048-dimensional global feature')
    if len(scale_features) != 3 or any(z.ndim != 2 or z.shape != (global_feature.shape[0], 256) for z in scale_features):
        raise ValueError('expected three 256-dimensional local features')
    if not all(torch.isfinite(z).all() for z in (global_feature,) + tuple(scale_features)):
        raise ValueError('nonfinite descriptor')
    _, probabilities, weights = gate(global_feature, scale_features)
    validate_weights(weights, global_feature.shape[0])
    if not torch.isfinite(probabilities).all() or not torch.allclose(weights, 3.0 * probabilities, atol=1e-6, rtol=1e-5):
        raise ValueError('probabilities and scaled weights disagree')
    return global_feature, tuple(scale_features), probabilities, weights


def fused_descriptor(model, global_feature, scale_features, weights):
    """Return exactly the baseline evaluation descriptor for given weights."""
    validate_weights(weights, global_feature.shape[0])
    if weights.device != global_feature.device or weights.dtype != global_feature.dtype:
        raise ValueError('weights and descriptors must share device and dtype')
    if len(scale_features) != 3:
        raise ValueError('expected three local scale features')
    alpha = model.multi_granularity_static_dynamic_alpha
    coefficients = 1.0 + alpha * weights
    fused = torch.cat((global_feature,) + tuple(
        z * coefficients[:, i:i + 1] for i, z in enumerate(scale_features)), dim=1)
    if fused.shape[1] != 2816 or not torch.isfinite(fused).all():
        raise ValueError('expected finite 2816-dimensional descriptor')
    if model.neck == 'no':
        feat = fused
    elif model.neck == 'bnneck':
        feat = model.bottleneck(fused)
    else:
        raise ValueError('unsupported neck')
    return feat if model.neck_feat == 'after' else fused


def three_mode_descriptors(model, global_feature, scale_features, dynamic_weights, fixed_mean):
    """Fuse a single shared feature batch with dynamic, fixed mean, and equal w."""
    validate_weights(dynamic_weights, global_feature.shape[0])
    fixed_mean = torch.as_tensor(fixed_mean, dtype=global_feature.dtype, device=global_feature.device)
    if fixed_mean.shape != (3,):
        raise ValueError('fixed mean must have three elements')
    fixed = fixed_mean.unsqueeze(0).expand(global_feature.shape[0], -1)
    equal = torch.ones_like(dynamic_weights)
    return {name: fused_descriptor(model, global_feature, scale_features, weights)
            for name, weights in (('dynamic', dynamic_weights), ('fixed_mean', fixed), ('equal', equal))}


def verify_original_forward(model, images, *, atol=1e-6, rtol=1e-5):
    """Independently verify baseline forward and extracted gate/descriptor."""
    with torch.no_grad():
        original = model(images)
        baseline_gate = model._last_dynamic_gating
        if not baseline_gate or baseline_gate.get('weights') is None:
            raise ValueError('baseline did not report dynamic weights')
        expected_w = baseline_gate['weights'].clone()
        expected_p = baseline_gate['probabilities'].clone()
        g, zs, p, w = extract_components(model, images)
        reconstructed = fused_descriptor(model, g, zs, w)
    if not torch.allclose(w, expected_w, atol=atol, rtol=rtol):
        raise ValueError('dynamic gate weights disagree with baseline forward')
    if not torch.allclose(p, expected_p, atol=atol, rtol=rtol):
        raise ValueError('dynamic gate probabilities disagree with baseline forward')
    if not torch.allclose(original, reconstructed, atol=atol, rtol=rtol):
        raise ValueError('dynamic descriptor disagrees with baseline forward')
    return {'descriptor_max_abs_error': float((original - reconstructed).abs().max().item()),
            'weight_max_abs_error': float((expected_w - w).abs().max().item())}
