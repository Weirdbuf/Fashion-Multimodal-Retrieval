"""Validate the aligned embedding interface without importing base models."""
import json
from pathlib import Path
import numpy as np


def load_embeddings(directory):
    root = Path(directory)
    ids = json.loads((root / 'gallery_ids.json').read_text(encoding='utf8'))
    if not ids or not all(isinstance(x, str) for x in ids) or ids != sorted(set(ids)):
        raise ValueError('Gallery IDs must be nonempty, unique, sorted strings')
    names = ('base_queries', 'correction_queries', 'base_gallery', 'correction_gallery')
    arrays = {name: np.load(root / (name + '.npy'), mmap_mode='r') for name in names}
    q0, q1, g0, g1 = (arrays[name] for name in names)
    if any(a.ndim != 2 or not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError('All embedding arrays must be finite matrices')
    if q0.shape != q1.shape or g0.shape != g1.shape or g0.shape[0] != len(ids) or q0.shape[1] != g0.shape[1]:
        raise ValueError('The two endpoints must share query count, gallery order and dimension')
    queries = None
    path = root / 'queries.jsonl'
    if path.exists():
        queries = [json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line.strip()]
        if len(queries) != len(q0) or any(row.get('query_index') != i for i, row in enumerate(queries)):
            raise ValueError('Query metadata must match contiguous embedding rows')
    return ids, arrays, queries
