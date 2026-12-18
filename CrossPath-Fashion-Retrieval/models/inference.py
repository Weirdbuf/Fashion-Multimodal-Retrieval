"""Label-free inference interface over two frozen, compatible encoder outputs.

The score and rank operations follow the X-centered experiment snapshot.
No third-party encoder implementation or target annotation is required here.
"""

import numpy as np
import torch
import torch.nn.functional as F

from models.ranking import RankPath, boundary_trace, build_rank_path, estimate_utilities, select_action
from models.gate import aggregate_cutoff_utilities, build_candidate_features


def _float_tensor(value):
    """Detach tensors; copy arrays so read-only memory maps remain safe."""
    if isinstance(value, torch.Tensor):
        return value.detach().to(dtype=torch.float32)
    return torch.tensor(np.asarray(value), dtype=torch.float32)


def four_path_scores(query0, query1, gallery0, gallery1):
    """Compute S00, S11, S01 and S10 using normalized frozen outputs.

    Queries are [D] or [B,D]; galleries are [N,D] with identical candidate order.
    The caller supplies encoder outputs under no_grad and validates ID alignment.
    Matching dimensions alone do not establish cross-model semantic compatibility.
    """
    arrays = [_float_tensor(v) for v in (query0, query1, gallery0, gallery1)]
    q0, q1, g0, g1 = arrays
    if q0.shape != q1.shape or g0.shape != g1.shape or g0.ndim != 2 or q0.ndim not in (1, 2) or q0.shape[-1] != g0.shape[-1]:
        raise ValueError('Aligned query and gallery embeddings must share dimensions')
    if not all(torch.isfinite(a).all() for a in arrays):
        raise ValueError('Encoder outputs must be finite')
    q0, q1, g0, g1 = [F.normalize(a, dim=-1) for a in arrays]
    with torch.no_grad():
        return {'S00': (q0 @ g0.T).cpu().numpy(), 'S11': (q1 @ g1.T).cpu().numpy(),
                'S01': (q0 @ g1.T).cpu().numpy(), 'S10': (q1 @ g0.T).cpu().numpy()}


def fused_scores(scores):
    """Return the fixed, equal-weight bidirectional cross-path fusion X."""
    return 0.5 * (scores['S01'] + scores['S10'])


def candidate_rankings(candidate_ids, scores):
    """Return X, eight X-to-S00 actions and eight X-to-S11 actions.

    Each branch uses alpha=0,1/8,...,1 in endpoint rank-percentile space.
    The shared alpha=0 action is included only once.
    """
    x = fused_scores(scores)
    left = build_rank_path(candidate_ids, x, scores['S00'])
    right = build_rank_path(candidate_ids, x, scores['S11'])
    return RankPath(left.candidate_ids, np.arange(17),
                    np.vstack([left.endpoint_percentiles, right.endpoint_percentiles[1:]]),
                    np.concatenate([left.orders, right.orders[1:]]))


def fashioniq_fixed_ranking(candidate_ids, scores):
    """Return fixed X ordering; no FashionGen MLP or adaptive policy is used.

    Remove the reference image consistently before calling this function.
    """
    ids = np.asarray(candidate_ids, dtype=str)
    values = fused_scores(scores)
    if values.shape != ids.shape or ids.ndim != 1 or np.unique(ids).size != ids.size or not np.isfinite(values).all():
        raise ValueError('Unique candidate IDs and finite per-candidate scores are required')
    return np.lexsort((ids, -values))


def fashiongen_adaptive_ranking(candidate_ids, scores, query0, gallery0, gate, threshold, regression_cost=2.0):
    """Select one complete ordering without consulting ground-truth targets."""
    path = candidate_rankings(candidate_ids, scores)
    query = F.normalize(_float_tensor(query0), dim=-1).cpu().numpy()
    gallery = F.normalize(_float_tensor(gallery0), dim=-1).cpu().numpy()
    if query.ndim != 1 or gallery.ndim != 2 or gallery.shape != (len(candidate_ids), query.size):
        raise ValueError('Expected one query and an aligned gallery')
    device = next(gate.parameters()).device
    gate.eval()
    cutoff_utilities = []
    with torch.no_grad():
        for k in (1, 5, 10):
            trace = boundary_trace(path, k)
            indices = trace.candidate_indices
            # Training feature order is S00, S11, X, not native path order X,S00,S11.
            ranks = path.endpoint_percentiles[[1, 2, 0]][:, indices].T
            features = build_candidate_features(query, gallery[indices], ranks, trace.membership, k)
            probabilities = gate.probabilities(torch.as_tensor(features, device=device)).cpu().numpy()
            cutoff_utilities.append(estimate_utilities(trace.membership, probabilities, regression_cost))
    utilities = aggregate_cutoff_utilities(cutoff_utilities)
    action, order = select_action(utilities, threshold, path.orders)
    return {'action': action, 'order': order, 'utilities': utilities}
