"""Audit installed dependencies and editable source isolation."""
import argparse, importlib, importlib.metadata, json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument('--workspace', required=True, choices=['baseline','experiments'])
a = p.parse_args()
expected = ROOT/'workspaces'/a.workspace/'train'
import vint_train
import diffusion_policy
assert Path(vint_train.__file__).resolve().is_relative_to(expected), vint_train.__file__
assert Path(sys.prefix).resolve() == ROOT/'environments'/a.workspace
modules = ['torch','torchvision','numpy','diffusers','efficientnet_pytorch','einops',
    'vit_pytorch','positional_encodings','warmup_scheduler','wandb','h5py','lmdb','yaml',
    'PIL','matplotlib','cv2','prettytable','tqdm','requests']
for name in modules:
    importlib.import_module(name)
import torch
report = {'workspace':a.workspace,'python':sys.version,'prefix':sys.prefix,
    'vint_train_source':vint_train.__file__,'diffusion_policy_source':list(diffusion_policy.__path__),
    'torch':torch.__version__,'cuda_runtime':torch.version.cuda,
    'gpu':torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    'imports_passed':modules,
    'upstream_source_commit':(ROOT/'environments/source-commit.txt').read_text().strip(),
    'project_commit':subprocess.check_output(['git','-C',str(expected.parent),'rev-parse','HEAD'],text=True).strip(),
    'source_status':subprocess.check_output(['git','-C',str(expected.parent),'status','--porcelain'],text=True),
    'diffusion_policy_commit':subprocess.check_output(['git','-C',str(ROOT/'vendor/diffusion_policy'),'rev-parse','HEAD'],text=True).strip(),
    'versions':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()}}
(ROOT/'logs'/f'environment-{a.workspace}.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
