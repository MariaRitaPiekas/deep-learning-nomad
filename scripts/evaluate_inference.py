"""Evaluate an existing EMA checkpoint with DDPM/DDIM and K denoising steps."""

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]


class FixedSamples:
    def __init__(self, dataset, seed):
        self.dataset = dataset
        self.seed = seed

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        state = np.random.get_state()
        py_state = random.getstate()
        try:
            np.random.seed((self.seed + index) % 2 ** 32)
            random.seed(self.seed + index)
            return self.dataset[index]
        finally:
            np.random.set_state(state)
            random.setstate(py_state)


def make_dataset(source, split):
    sys.path.insert(0, str(source))
    from vint_train.data.vint_dataset import ViNT_Dataset
    return ViNT_Dataset(
        data_folder=str(ROOT / "data/processed/recon"),
        data_split_folder=str(ROOT / "data/splits/recon" / split),
        dataset_name="recon",
        image_size=[96, 96],
        waypoint_spacing=1,
        min_dist_cat=0,
        max_dist_cat=20,
        min_action_distance=3,
        max_action_distance=20,
        negative_mining=True,
        len_traj_pred=8,
        learn_angle=False,
        context_size=3,
        end_slack=3,
        goals_per_obs=1,
        normalize=True,
    )


def make_model(source, device, vision_norm="group"):
    sys.path.insert(0, str(source))
    from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
    from vint_train.models.nomad.nomad import NoMaD, DenseNetwork
    from vint_train.models.nomad.nomad_vint import NoMaD_ViNT
    experimental = Path(source).resolve() == (ROOT / "workspaces/experiments/train").resolve()
    if not experimental and vision_norm != "group":
        raise ValueError("BatchNorm is only available in the experiments workspace")
    vision = NoMaD_ViNT(
        context_size=3,
        obs_encoding_size=256,
        mha_num_attention_heads=4,
        mha_num_attention_layers=4,
        mha_ff_dim_factor=4,
        **({"vision_norm": vision_norm} if experimental else {}),
    )
    model = NoMaD(
        vision,
        ConditionalUnet1D(
            input_dim=2,
            global_cond_dim=256,
            down_dims=[64, 128, 256],
            cond_predict_scale=False,
        ),
        DenseNetwork(256),
    )
    return model.to(device)


def denoise(model, scheduler, obs_cond, horizon, steps, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    batch = obs_cond.shape[0]
    sample = torch.randn((batch, horizon, 2), device=obs_cond.device)
    scheduler.set_timesteps(steps)
    for timestep in scheduler.timesteps:
        predicted = model(
            "noise_pred_net",
            sample=sample,
            timestep=timestep
            if isinstance(timestep, torch.Tensor)
            else torch.tensor(timestep, device=sample.device),
            global_cond=obs_cond,
        )
        sample = scheduler.step(
            predicted,
            timestep,
            sample,
        ).prev_sample
    return sample


def per_example_metrics(pred_gc, pred_uc, labels, valid, distance_pred, distance_target):
    spacing = 0.25
    gc_error = pred_gc - labels
    uc_error = pred_uc - labels
    result = {
        "action_valid": valid,
        "distance_sq_error_steps2": (distance_pred - distance_target).square(),
    }
    for mode, pred, error in (("gc", pred_gc, gc_error), ("uc", pred_uc, uc_error)):
        result[mode + "_mse_normalized"] = error.square().mean(dim=(1, 2))
        point_distance = torch.linalg.vector_norm(error, dim=-1) * spacing
        result[mode + "_ade_m"] = point_distance.mean(dim=1)
        result[mode + "_fde_m"] = point_distance[:, -1]
        result[mode + "_waypoint_cosine"] = F.cosine_similarity(
            pred, labels, dim=-1
        ).mean(dim=1)
        result[mode + "_trajectory_cosine"] = F.cosine_similarity(
            pred.flatten(1), labels.flatten(1), dim=-1
        )
    return result


def aggregate(rows, metric_names):
    output = []
    for metric in metric_names:
        use_all = metric.startswith("distance_")
        values = [
            row[metric]
            for row in rows
            if use_all or row["action_valid"] == 1
        ]
        if values:
            unit = "m" if metric.endswith("_m") else (
                "steps^2" if metric.startswith("distance_") else "dimensionless"
            )
            output.append({
                "metric": metric,
                "mean": sum(values) / len(values),
                "n": len(values),
                "unit": unit,
                "population": "all examples" if use_all else "action_valid=1",
            })
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="original-seed0")
    parser.add_argument("--workspace", choices=["baseline", "experiments"], default="baseline")
    parser.add_argument("--scheduler", choices=["ddpm", "ddim"], required=True)
    parser.add_argument("--steps", type=int, choices=[5, 10, 20], required=True)
    parser.add_argument("--eval-seed", type=int, default=12345)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    random.seed(args.eval_seed)
    np.random.seed(args.eval_seed)
    torch.manual_seed(args.eval_seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    source = ROOT / "workspaces" / args.workspace / "train"
    run = ROOT / "runs" / args.workspace / args.name
    checkpoint = run / "ema_final.pth"
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"EMA checkpoint not found: {checkpoint}. Train or export a checkpoint first."
        )

    config = json.loads((run / "config.json").read_text())
    training_summary = json.loads((run / "training_summary.json").read_text())

    device = torch.device("cuda")
    model = make_model(source, device, vision_norm=config.get("vision_norm", "group"))
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()

    if args.scheduler == "ddpm":
        scheduler = DDPMScheduler(
            num_train_timesteps=10,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=True,
            prediction_type="epsilon",
        )
    else:
        scheduler = DDIMScheduler(
            num_train_timesteps=10,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=True,
            prediction_type="epsilon",
        )

    dataset = make_dataset(source, "test")
    fixed = FixedSamples(dataset, args.eval_seed)
    loader = DataLoader(
        fixed,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    transform = transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225],
    )
    rows = []
    action_valid_count = 0
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()

    sys.path.insert(0, str(source))
    from vint_train.training.train_utils import get_action, ACTION_STATS

    with torch.no_grad():
        sample_index = 0
        for batch_index, batch in enumerate(tqdm(loader, desc=f"{args.scheduler.upper()} K={args.steps}")):
            obs, goal, actions, distance, _, _, valid = batch
            obs = torch.cat(
                [transform(i) for i in torch.split(obs, 3, dim=1)],
                dim=1,
            ).to(device)
            goal = transform(goal).to(device)
            labels = actions.to(device)
            batch_seed = args.eval_seed + batch_index * 1000003

            gc_cond = model(
                "vision_encoder",
                obs_img=obs,
                goal_img=goal,
                input_goal_mask=torch.zeros(len(obs), device=device, dtype=torch.long),
            )
            uc_cond = model(
                "vision_encoder",
                obs_img=obs,
                goal_img=goal,
                input_goal_mask=torch.ones(len(obs), device=device, dtype=torch.long),
            )

            gc_delta = denoise(model, scheduler, gc_cond, 8, args.steps, batch_seed)
            uc_delta = denoise(model, scheduler, uc_cond, 8, args.steps, batch_seed + 1)

            gc_actions = get_action(gc_delta, ACTION_STATS)
            uc_actions = get_action(uc_delta, ACTION_STATS)

            gc_distance = model(
                "dist_pred_net",
                obsgoal_cond=gc_cond.flatten(start_dim=1),
            ).flatten()
            distance_target = distance.to(device).float()

            metrics = per_example_metrics(
                gc_actions,
                uc_actions,
                labels,
                valid.to(device).long(),
                gc_distance,
                distance_target,
            )
            arrays = {
                key: value.detach().cpu().numpy()
                for key, value in metrics.items()
            }
            for j in range(len(actions)):
                row = {"sample_index": sample_index}
                row.update({
                    key: float(values[j])
                    for key, values in arrays.items()
                })
                if not all(math.isfinite(value) for value in row.values()):
                    raise RuntimeError("Nonfinite inference result")
                rows.append(row)
                action_valid_count += int(valid[j])
                sample_index += 1

    elapsed = time.perf_counter() - started
    torch.cuda.synchronize()

    metric_names = [
        "distance_sq_error_steps2",
        "gc_mse_normalized",
        "gc_ade_m",
        "gc_fde_m",
        "gc_waypoint_cosine",
        "gc_trajectory_cosine",
        "uc_mse_normalized",
        "uc_ade_m",
        "uc_fde_m",
        "uc_waypoint_cosine",
        "uc_trajectory_cosine",
    ]
    metric_rows = aggregate(rows, metric_names)

    output_name = f"inference-{args.scheduler}-K{args.steps}-seed{args.eval_seed}-batch{args.batch_size}"
    out = ROOT / "results" / args.workspace / args.name / output_name
    out.mkdir(parents=True, exist_ok=True)

    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["metric", "mean", "n", "unit", "population"])
        writer.writeheader()
        writer.writerows(metric_rows)

    summary = {
        "run_name": args.name,
        "variant": config.get("variant", args.name),
        "workspace": args.workspace,
        "training_seed": config["seed"],
        "eval_seed": args.eval_seed,
        "eval_batch_size": args.batch_size,
        "inference_method": args.scheduler,
        "denoising_steps": args.steps,
        "checkpoint_sha256": "",
        "test_examples": len(rows),
        "valid_action_examples": action_valid_count,
        "evaluation_seconds": elapsed,
        "training_seconds": training_summary.get("total_training_seconds", ""),
        "peak_gpu_mib": torch.cuda.max_memory_allocated() / 1024 ** 2,
        "sampling": "one stochastic trajectory per mode and example",
        "metrics": metric_rows,
    }
    import hashlib
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    summary["checkpoint_sha256"] = digest
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(json.dumps(summary, indent=2))
    print(f"Inference results: {out}")


if __name__ == "__main__":
    main()
