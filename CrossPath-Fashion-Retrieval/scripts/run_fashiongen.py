"""Run the retained cache, training/calibration and frozen evaluation stages."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/fashiongen.json')
    parser.add_argument('--internal-embeddings', type=Path, required=True)
    parser.add_argument('--evaluation-embeddings', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding='utf8'))
    if cfg['cutoffs'] != [1, 5, 10] or cfg['alpha_grid'] != [i/8 for i in range(9)] or cfg['exclude_source'] or cfg['branches'] != ['X->S00','X->S11'] or cfg['correction_path'] != 'joint':
        raise ValueError('This entry point implements the retained X-centered FashionGen configuration only')
    if args.work_dir.exists() and any(args.work_dir.iterdir()):
        raise FileExistsError('Use an empty work directory; existing outputs are not overwritten')
    args.work_dir.mkdir(parents=True, exist_ok=True)
    def run(script, *options):
        subprocess.run([sys.executable, str(ROOT/script), *map(str, options), '--device', args.device], check=True)
    for name, emb in [('internal',args.internal_embeddings),('evaluation',args.evaluation_embeddings)]:
        run('scripts/build_cache.py', '--embedding-dir',emb,'--output-dir',args.work_dir/name/'cache','--correction-path','joint')
    train = ['--embedding-dir',args.internal_embeddings,'--cache-dir',args.work_dir/'internal/cache','--output-dir',args.work_dir/'gate','--widths',*cfg['widths']]
    for key in ('epochs','batch_records','learning_rate','weight_decay','grad_clip','regression_cost','seed'):
        train += ['--'+key.replace('_','-'),cfg[key]]
    run('scripts/train_gate.py', *train)
    run('scripts/evaluate.py','--embedding-dir',args.evaluation_embeddings,'--cache-dir',args.work_dir/'evaluation/cache','--gate-dir',args.work_dir/'gate','--output-dir',args.work_dir/'evaluation/report')


if __name__ == '__main__':
    main()
