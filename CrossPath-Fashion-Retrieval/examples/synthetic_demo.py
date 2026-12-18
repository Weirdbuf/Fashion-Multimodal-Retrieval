"""Small generated-input demonstration; not a benchmark or pretrained result."""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.inference import four_path_scores, candidate_rankings, fashioniq_fixed_ranking, fashiongen_adaptive_ranking
from models.gate import CrossPathGate


def main():
    rng = np.random.default_rng(42)
    torch.manual_seed(42)
    ids = [f'item_{i:03d}' for i in range(20)]
    q0,q1 = rng.normal(size=(2,8)).astype('float32')
    g0,g1 = rng.normal(size=(2,20,8)).astype('float32')
    scores = four_path_scores(q0,q1,g0,g1)
    print('Candidate strategies:', candidate_rankings(ids,scores).orders.shape[0])
    print('Fixed cross-fusion top 5:', np.asarray(ids)[fashioniq_fixed_ranking(ids,scores)[:5]].tolist())
    gate = CrossPathGate(8, hidden_width=16)
    result = fashiongen_adaptive_ranking(ids,scores,q0,g0,gate,threshold=100.)
    print('Untrained synthetic scorer, forced fallback action:',result['action'])
    print('This example verifies interfaces only; it does not demonstrate retrieval quality.')


if __name__ == '__main__':
    main()
