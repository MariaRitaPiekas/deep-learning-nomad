"""Download a bounded prefix of the official RECON archive and process real trajectories."""
import argparse, hashlib, json, random, tarfile, time
from pathlib import Path
import requests
import h5py
from PIL import Image
import io, pickle

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://rail.eecs.berkeley.edu/datasets/recon-navigation/recon_dataset.tar.gz'

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--trajectories', type=int, default=24)
    args = p.parse_args()
    raw = ROOT / 'data/raw/recon_release'
    out = ROOT / 'data/processed/recon'
    raw.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    entries = []
    skipped = []
    started = time.time()
    with requests.get(URL, stream=True, timeout=(30, 120), headers={'Accept-Encoding': 'identity'}) as response:
        response.raise_for_status()
        with tarfile.open(fileobj=response.raw, mode='r|gz') as archive:
            for member in archive:
                if not member.isfile() or not member.name.endswith(('.h5', '.hdf5')):
                    continue
                if member.size > 1024**3:
                    raise RuntimeError(f'Unexpected trajectory size: {member.size}')
                name = Path(member.name).name
                target = raw / name
                digest = hashlib.sha256()
                source = archive.extractfile(member)
                with target.open('wb') as dest:
                    while chunk := source.read(1024 * 1024):
                        dest.write(chunk)
                        digest.update(chunk)
                with h5py.File(target, 'r') as h:
                    positions = h['jackal']['position'][:, :2]
                    yaw = h['jackal']['yaw'][()]
                    images = h['images']['rgb_left']
                    if len(images) != len(positions):
                        raise RuntimeError(f'Misaligned trajectory {name}')
                    if len(images) < 40:
                        skipped.append({'file': name, 'frames': len(images), 'reason': 'fewer than 40 frames'})
                        print(f'Skipping short trajectory {name}: {len(images)} frames', flush=True)
                        continue
                    folder = out / target.stem
                    folder.mkdir(exist_ok=True)
                    with (folder / 'traj_data.pkl').open('wb') as f:
                        pickle.dump({'position': positions, 'yaw': yaw}, f)
                    for i, encoded in enumerate(images):
                        with Image.open(io.BytesIO(encoded)) as image:
                            image.convert('RGB').save(folder / f'{i}.jpg')
                    item = {'archive_member': member.name, 'file': name, 'sha256': digest.hexdigest(),
                            'raw_bytes': member.size, 'frames': len(images), 'trajectory': target.stem}
                entries.append(item)
                print(json.dumps(item), flush=True)
                if len(entries) >= args.trajectories:
                    break
    names = sorted(e['trajectory'] for e in entries)
    random.Random(42).shuffle(names)
    n = int(len(names) * 0.8)
    for split, selection in [('train', names[:n]), ('test', names[n:])]:
        folder = ROOT / 'data/splits/recon' / split
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'traj_names.txt').write_text('\n'.join(selection) + '\n')
    manifest = {'url': URL, 'selection': 'first N HDF5 members in official archive order; NOT a random dataset sample',
                'skipped': skipped, 'split_seed': 42, 'trajectories': entries, 'train': names[:n], 'test': names[n:],
                'seconds': time.time()-started}
    (ROOT / 'data/recon_manifest.json').write_text(json.dumps(manifest, indent=2))
    print(f'Finished: {len(entries)} trajectories, {sum(e["frames"] for e in entries)} frames', flush=True)

if __name__ == '__main__':
    main()
