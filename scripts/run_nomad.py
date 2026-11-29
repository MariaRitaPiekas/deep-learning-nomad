"""Run the original NoMaD training/evaluation loop, with bounded smoke-test mode."""
import argparse, json, os, random, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument('--workspace', choices=['baseline', 'experiments'], required=True)
p.add_argument('--smoke', action='store_true')
p.add_argument('--epochs', type=int, default=1)
args = p.parse_args()
os.environ['WANDB_MODE'] = 'disabled'
os.environ['MPLBACKEND'] = 'Agg'
source = ROOT / 'workspaces' / args.workspace
sys.path.insert(0, str(source / 'train'))
import numpy as np
import torch
import yaml
import wandb
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from vint_train.models.nomad.nomad import NoMaD, DenseNetwork
from vint_train.models.nomad.nomad_vint import NoMaD_ViNT
from vint_train.data.vint_dataset import ViNT_Dataset
from vint_train.training.train_eval_loop import train_eval_loop_nomad
from vint_train.training.train_utils import _compute_losses_nomad


def main():
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this prepared local setup')
    device = torch.device('cuda')
    # Exercise an actual GPU kernel, rather than checking CUDA availability alone.
    gpu_probe = torch.randn(64, 64, device=device)
    assert torch.isfinite(gpu_probe @ gpu_probe).all()
    config = yaml.safe_load((source / 'train/config/nomad.yaml').read_text())
    run_id = time.strftime('%Y%m%d-%H%M%S')
    output = ROOT / 'runs' / args.workspace / (('smoke-' if args.smoke else 'train-') + run_id)
    output.mkdir(parents=True)
    config.update(batch_size=4, num_workers=0, epochs=args.epochs, use_wandb=False, eval_fraction=1.0)
    config['datasets'] = {'recon': {
        'data_folder': str(ROOT / 'data/processed/recon'),
        'train': str(ROOT / 'data/splits/recon/train'),
        'test': str(ROOT / 'data/splits/recon/test'),
        'end_slack': 3, 'goals_per_obs': 1, 'negative_mining': True}}
    config['smoke_test'] = args.smoke
    config['smoke_train_samples'] = 16 if args.smoke else None
    config['smoke_test_samples'] = 8 if args.smoke else None
    (output / 'config.yaml').write_text(yaml.safe_dump(config))
    datasets = {}
    for split in ['train', 'test']:
        datasets[split] = ViNT_Dataset(
            data_folder=config['datasets']['recon']['data_folder'],
            data_split_folder=config['datasets']['recon'][split],
            dataset_name='recon', image_size=config['image_size'], waypoint_spacing=1,
            min_dist_cat=0, max_dist_cat=20, min_action_distance=3, max_action_distance=20,
            negative_mining=True, len_traj_pred=8, learn_angle=False, context_size=3,
            end_slack=3, goals_per_obs=1, normalize=True)
    # Validate every selected image and the odometry before training via validate_data.py.
    loaders = {}
    for split in datasets:
        ds = datasets[split]
        if args.smoke:
            limit = min(len(ds), 16 if split == 'train' else 8)
            indices = np.linspace(0, len(ds)-1, limit, dtype=int).tolist()
            ds = Subset(ds, indices)
        loaders[split] = DataLoader(ds, batch_size=4, shuffle=(split=='train'), num_workers=0)
    vision = NoMaD_ViNT(context_size=3, obs_encoding_size=256,
        mha_num_attention_heads=4, mha_num_attention_layers=4, mha_ff_dim_factor=4)
    model = NoMaD(vision, ConditionalUnet1D(input_dim=2, global_cond_dim=256,
        down_dims=[64,128,256], cond_predict_scale=False), DenseNetwork(256)).to(device)
    scheduler = DDPMScheduler(num_train_timesteps=10, beta_schedule='squaredcos_cap_v2',
        clip_sample=True, prediction_type='epsilon')
    normalization = transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
    def inputs(batch):
        obs, goal = batch[:2]
        obs = torch.cat([normalization(i) for i in torch.split(obs,3,dim=1)],dim=1).to(device)
        return obs, normalization(goal).to(device)
    batch = next(iter(loaders['test']))
    obs, goal = inputs(batch)
    model.eval()
    with torch.no_grad():
        mask = torch.ones(len(obs), device=device, dtype=torch.long)
        a = model('vision_encoder', obs_img=obs, goal_img=goal, input_goal_mask=mask)
        b = model('vision_encoder', obs_img=obs, goal_img=torch.flip(goal,[0]), input_goal_mask=mask)
        mask_error = (a-b).abs().max().item()
        assert torch.allclose(a,b,atol=1e-5), f'Goal masking leaked: {mask_error}'
        assert a.shape == (len(obs),256) and torch.isfinite(a).all()
        zero = torch.zeros_like(mask)
        c = model('vision_encoder', obs_img=obs, goal_img=goal, input_goal_mask=zero)
        assert torch.isfinite(c).all()
        sample = torch.randn(len(obs),8,2,device=device)
        scheduler.set_timesteps(10)
        for t in scheduler.timesteps:
            predicted = model('noise_pred_net', sample=sample, timestep=t, global_cond=c)
            sample = scheduler.step(predicted,t,sample).prev_sample
        assert sample.shape == (len(obs),8,2) and torch.isfinite(sample).all()
    before = model.dist_pred_net.network[0].weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-4)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs)
    wandb.init(mode='disabled')
    started = time.time()
    train_eval_loop_nomad(
        train_model=True,model=model,optimizer=optimizer,lr_scheduler=lr_scheduler,
        noise_scheduler=scheduler,train_loader=loaders['train'],test_dataloaders={'recon_test':loaders['test']},
        transform=normalization,goal_mask_prob=0.5,epochs=args.epochs,device=device,
        project_folder=str(output),print_log_freq=100,wandb_log_freq=0,image_log_freq=0,
        num_images_log=1,alpha=1e-4,use_wandb=False,eval_fraction=1.0,eval_freq=1)
    torch.cuda.synchronize()
    elapsed = time.time()-started
    assert all(torch.isfinite(param).all() for param in model.parameters()), 'Nonfinite weights'
    assert not torch.equal(before,model.dist_pred_net.network[0].weight), 'No optimizer update'
    state = torch.load(output / f'ema_{args.epochs-1}.pth',map_location=device,weights_only=True)
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        metrics = _compute_losses_nomad(model,scheduler,obs,goal,batch[3].to(device),
            batch[2].to(device),device,batch[6].to(device))
    metrics = {k:float(v.item()) for k,v in metrics.items()}
    assert all(np.isfinite(v) for v in metrics.values())
    report = {'workspace':args.workspace,'smoke':args.smoke,'gpu':torch.cuda.get_device_name(),
        'torch':torch.__version__,'cuda':torch.version.cuda,'architecture':torch.cuda.get_arch_list(),
        'parameters':sum(p.numel() for p in model.parameters()),
        'dataset_samples':{k:len(v) for k,v in datasets.items()},
        'run_samples':{k:len(v.dataset) for k,v in loaders.items()},
        'train_steps':len(loaders['train'])*args.epochs,'eval_batches':len(loaders['test']),
        'goal_mask_invariance_max_error':mask_error,'train_eval_seconds':elapsed,
        'peak_gpu_memory_bytes':torch.cuda.max_memory_allocated(),
        'single_test_batch_metrics_after_smoke_NOT_benchmark':metrics,
        'checks':['gpu_kernel','real_data_loader','goal_mask_invariance','10_step_ddpm',
                  'upstream_train','upstream_eval','finite_weights','optimizer_update','ema_checkpoint_reload']}
    (output/'report.json').write_text(json.dumps(report,indent=2))
    (ROOT/'logs'/f'{args.workspace}-latest-report.json').write_text(json.dumps(report,indent=2))
    wandb.finish()
    print(json.dumps(report,indent=2),flush=True)
    print(f'OUTPUT={output}',flush=True)

if __name__=='__main__':
    main()
