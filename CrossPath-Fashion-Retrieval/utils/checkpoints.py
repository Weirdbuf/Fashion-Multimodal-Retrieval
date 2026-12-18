"""Load the explicitly configured, trusted CrossPath scorer state dictionary."""
import json
from pathlib import Path
import torch
from models.gate import CrossPathGate


def load_gate(directory, device='cpu'):
    root = Path(directory)
    config = json.loads((root / 'gate_config.json').read_text(encoding='utf8'))
    if config['cutoffs'] != [1, 5, 10] or config['num_actions'] != 17 or config['endpoint_count'] != 3:
        raise ValueError('Expected the X-centered FashionGen scoring configuration')
    gate = CrossPathGate(config['embedding_dim'], config['num_actions'], config['hidden_width'], config['endpoint_count'])
    state = torch.load(root / config['checkpoint'], map_location='cpu', weights_only=True)
    gate.load_state_dict(state, strict=True)
    return gate.to(device).eval(), config
