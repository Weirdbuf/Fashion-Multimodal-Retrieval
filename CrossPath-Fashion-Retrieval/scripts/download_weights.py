"""Download private/public GitHub Release weights and verify tracked hashes."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'weights')
    args = parser.parse_args()
    manifest = json.loads((ROOT/'configs/weights_manifest.json').read_text(encoding='utf8'))
    if not shutil.which('gh'):
        raise RuntimeError('Install GitHub CLI and authenticate to access a private repository')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        names = list(manifest['assets']) + ['gate_config.json']
        command = ['gh','release','download',manifest['tag'],'--repo',manifest['repository'],'--dir',temp]
        for name in names:
            command += ['--pattern', name]
        subprocess.run(command, check=True)
        for name in names:
            src, dst = Path(temp)/name, args.output_dir/name
            digest = hashlib.sha256(src.read_bytes()).hexdigest()
            expected = manifest['assets'].get(name, {}).get('sha256', manifest.get('gate_config_sha256'))
            if digest != expected:
                raise ValueError(f'Checksum mismatch: {name}')
            if dst.exists() and hashlib.sha256(dst.read_bytes()).hexdigest() != expected:
                raise FileExistsError(f'Refusing to replace a different local file: {dst}')
        for name in names:
            shutil.copyfile(Path(temp)/name,args.output_dir/name)
    print('Downloaded and verified the scorer checkpoints and selected-model configuration.')


if __name__ == '__main__':
    main()
