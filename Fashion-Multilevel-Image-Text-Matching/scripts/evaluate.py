"""Evaluate bidirectional FashionGen retrieval with fixed Sample candidates."""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import ruamel.yaml
from torch.utils.data import DataLoader
from transformers.models.bert.tokenization_bert import BertTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset import create_dataset
from models.model_fashion_retrieval import FashionSAP
from scripts.train import evaluation


def sample_candidates(dataset, protocol, queries, seed):
    """Return query indices and 101 candidates, with the positive in column 100."""
    if protocol == 'fashionsap':
        state = random.getstate()
        random.seed(seed)
        try:
            return dataset.get_i2t_test(set_len=queries), dataset.get_t2i_test(set_len=queries)
        finally:
            random.setstate(state)
    groups = defaultdict(list)
    category = {}
    text_index = {pid: i for i, pid in enumerate(dataset.product_list)}
    for pid in dataset.product_list:
        cat = dataset.info_data[dataset.product_indexmap[pid][0]]['input_subcategory']
        groups[cat].append(pid)
        category[pid] = cat
    eligible = [pid for pid in dataset.product_list if len(groups[category[pid]]) >= 101]
    if not eligible:
        raise ValueError('No subcategory contains 101 distinct products')
    result = []
    for direction, offset in [('i2t', 0), ('t2i', 1)]:
        rng = random.Random(seed + offset)
        query_indices, candidates = [], []
        for pid in rng.sample(eligible, min(queries, len(eligible))):
            cat = category[pid]
            negatives = rng.sample([p for p in groups[cat] if p != pid], 100)
            def image_for(product):
                rows = [i for i in dataset.product_indexmap[product]
                        if dataset.info_data[i]['input_subcategory'] == cat]
                return rng.choice(rows)
            positive_image = image_for(pid)
            if direction == 'i2t':
                query_indices.append(positive_image)
                candidates.append([text_index[p] for p in negatives] + [text_index[pid]])
            else:
                query_indices.append(text_index[pid])
                candidates.append([image_for(p) for p in negatives] + [positive_image])
        result.append((np.asarray(query_indices), np.asarray(candidates)))
    return tuple(result)


def sample_metrics(scores, query_indices, candidates):
    selected = scores[query_indices[:, None], candidates]
    ranks = np.array([int(np.where(np.argsort(row)[::-1] == 100)[0][0]) for row in selected])
    return {'queries': len(ranks), **{'R@' + str(k): 100. * float((ranks < k).mean())
                                    for k in (1, 5, 10)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/fashion_retrieval.yaml')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--val-data-root', '--val_data_root', dest='val_data_root', required=True)
    parser.add_argument('--output-dir', '--output_dir', dest='output_dir', default='outputs/evaluation')
    parser.add_argument('--protocol', choices=['fashionsap', 'same-subcategory'], default='fashionsap')
    parser.add_argument('--queries', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=66)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--text-batch-size', type=int, default=256)
    parser.add_argument('--max-word-num', dest='max_word_num', type=int, default=180)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.queries < 1:
        parser.error('--queries must be positive')
    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = ruamel.yaml.YAML(typ='safe').load(Path(args.config))
    args.evaluate = True
    args.data_root = args.val_data_root
    args.catemap_filename = 'categorys_to_sign.txt'
    args.product_list_filename = 'productid_list.json'
    tokenizer = BertTokenizer.from_pretrained(config['tokenizer_config'], local_files_only=True)
    _, dataset = create_dataset('retrieval', config, args, tokenizer)
    candidates = sample_candidates(dataset, args.protocol, args.queries, args.seed)
    model = FashionSAP(config=config, args=args)
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    model.load_state_dict(checkpoint['model'], strict=True)
    del checkpoint
    model.to(args.device).eval()
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=4, pin_memory=args.device.startswith('cuda'))
    i2t, t2i = evaluation(model, loader, tokenizer, torch.device(args.device), config, args)
    result = {'protocol': args.protocol, 'seed': args.seed,
              'I2T': sample_metrics(i2t, *candidates[0]),
              'T2I': sample_metrics(t2i, *candidates[1])}
    result['Mean R@1'] = (result['I2T']['R@1'] + result['T2I']['R@1']) / 2
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
