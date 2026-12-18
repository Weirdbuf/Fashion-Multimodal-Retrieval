"""Emit a single complete candidate-ID ordering for one encoded query."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.inference import four_path_scores, fashioniq_fixed_ranking, fashiongen_adaptive_ranking
from utils.embeddings import load_embeddings
from utils.checkpoints import load_gate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['fashiongen','fashioniq'], required=True)
    parser.add_argument('--embedding-dir', type=Path, required=True)
    parser.add_argument('--gate-dir', type=Path)
    parser.add_argument('--query-index', type=int, default=0)
    parser.add_argument('--source-id', help='Required for FashionIQ if source metadata is unavailable')
    args = parser.parse_args()
    ids, arrays, rows = load_embeddings(args.embedding_dir)
    if not 0 <= args.query_index < len(arrays['base_queries']):
        raise ValueError('Query index is out of range')
    q0, q1 = [arrays[n][args.query_index] for n in ('base_queries','correction_queries')]
    g0, g1 = [arrays[n] for n in ('base_gallery','correction_gallery')]
    if args.dataset == 'fashioniq':
        source = args.source_id or (rows[args.query_index].get('source_id') if rows else None)
        if source is None:
            raise ValueError('FashionIQ requires a source ID for explicit exclusion')
        keep = np.asarray(ids) != source
        ids, g0, g1 = np.asarray(ids)[keep].tolist(), g0[keep], g1[keep]
    scores = four_path_scores(q0,q1,g0,g1)
    if args.dataset == 'fashiongen':
        if args.gate_dir is None:
            raise ValueError('FashionGen adaptive inference requires --gate-dir')
        gate, cfg = load_gate(args.gate_dir)
        result = fashiongen_adaptive_ranking(ids,scores,q0,g0,gate,cfg['threshold'],cfg['regression_cost'])
        action, order = result['action'], result['order']
    else:
        action, order = None, fashioniq_fixed_ranking(ids,scores)
    print(json.dumps({'policy':args.dataset,'action':action,'candidate_ids':np.asarray(ids)[order].tolist()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
