"""Check provenance hashes, all images, odometry, and trajectory split separation."""
import hashlib, json, pickle
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
manifest = json.loads((ROOT/'data/recon_manifest.json').read_text())
assert set(manifest['train']).isdisjoint(manifest['test'])
frames = 0
for entry in manifest['trajectories']:
    raw = ROOT/'data/raw/recon_release'/entry['file']
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == entry['sha256']
    folder = ROOT/'data/processed/recon'/entry['trajectory']
    with (folder/'traj_data.pkl').open('rb') as f:
        odom = pickle.load(f)
    assert odom['position'].shape == (entry['frames'],2)
    assert len(odom['yaw']) == entry['frames']
    assert np.isfinite(odom['position']).all() and np.isfinite(odom['yaw']).all()
    for i in range(entry['frames']):
        with Image.open(folder/f'{i}.jpg') as image:
            image.load()
            assert image.mode == "RGB" and min(image.size) > 0
    frames += entry['frames']
report = {'passed':True,'trajectories':len(manifest['trajectories']),'frames':frames,
    'train_trajectories':len(manifest['train']),'test_trajectories':len(manifest['test']),
    'checks':['raw_sha256','all_images_decode','odometry_lengths_shapes_finite','disjoint_trajectory_split']}
(ROOT/'logs/data-validation.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
