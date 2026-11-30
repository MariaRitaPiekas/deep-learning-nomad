"""Manual NoMaD training, full-test evaluation, and flat CSV results.

Supports the untouched baseline and controlled visual-normalization variants.
Training calls the authors' train_nomad directly.
Run --help for commands. No computation starts when this module is imported.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "workspaces/baseline/train"
WORKSPACE = "baseline"
VISION_NORM = "group"


def sha256(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_digest():
    digest = hashlib.sha256()
    for path in sorted(SOURCE.rglob("*")):
        if path.suffix in {".py", ".yaml", ".yml"} and not any(
            p.endswith(".egg-info") or p == "__pycache__" for p in path.parts
        ):
            digest.update(str(path.relative_to(SOURCE)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def append_csv(path, row):
    exists = Path(path).exists()
    with Path(path).open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def read_csv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def trim_csv(path, completed_epoch):
    """Discard partial-epoch rows on resume; the checkpoint is authoritative."""
    path = Path(path)
    if not path.exists():
        return
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = [r for r in reader if int(r["epoch"]) <= completed_epoch]
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


class Tee:
    def __init__(self, screen, logfile):
        self.screen, self.logfile = screen, logfile

    def write(self, text):
        self.screen.write(text)
        self.logfile.write(text)
        self.flush()
        return len(text)

    def flush(self):
        self.screen.flush()
        self.logfile.flush()

    def isatty(self):
        return False


class FixedSamples:
    """Freeze stochastic goal sampling per index without changing global RNG."""
    def __init__(self, dataset, seed):
        self.dataset, self.seed = dataset, seed

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        import numpy as np
        state, py_state = np.random.get_state(), random.getstate()
        try:
            np.random.seed((self.seed + index) % 2**32)
            random.seed(self.seed + index)
            return self.dataset[index]
        finally:
            np.random.set_state(state)
            random.setstate(py_state)


class TrainRecorder:
    """Observe the existing local wandb.log calls; never send data to W&B."""
    def __init__(self, folder, epoch, seed, sizes, lr):
        self.folder, self.epoch, self.seed = folder, epoch, seed
        self.sizes, self.lr, self.pending, self.rows = sizes, lr, {}, []

    def log(self, data, *args, **kwargs):
        for key in ("total_loss", "dist_loss", "diffusion_loss"):
            if key in data:
                value = float(data[key])
                if not math.isfinite(value):
                    raise RuntimeError(f"Nonfinite training loss: {key}={value}")
                self.pending[key] = value
        if len(self.pending) == 3:
            batch = len(self.rows)
            row = {"seed": self.seed, "epoch": self.epoch, "batch": batch + 1,
                   "examples": self.sizes[batch], "learning_rate": self.lr, **self.pending}
            append_csv(self.folder / "train_batches.csv", row)
            self.rows.append(row)
            self.pending = {}

    def means(self):
        if len(self.rows) != len(self.sizes):
            raise RuntimeError("The number of logged updates differs from the loader")
        n = sum(self.sizes)
        return {key: sum(row[key] * row["examples"] for row in self.rows) / n
                for key in ("total_loss", "dist_loss", "diffusion_loss")}


def libraries(seed):
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["MPLBACKEND"] = "Agg"
    sys.path.insert(0, str(SOURCE))
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    return np, torch


def make_dataset(split):
    from vint_train.data.vint_dataset import ViNT_Dataset
    return ViNT_Dataset(
        data_folder=str(ROOT / "data/processed/recon"),
        data_split_folder=str(ROOT / "data/splits/recon" / split),
        dataset_name="recon", image_size=[96, 96], waypoint_spacing=1,
        min_dist_cat=0, max_dist_cat=20, min_action_distance=3, max_action_distance=20,
        negative_mining=True, len_traj_pred=8, learn_angle=False, context_size=3,
        end_slack=3, goals_per_obs=1, normalize=True)


def make_model(device):
    from vint_train.models.nomad.nomad import NoMaD, DenseNetwork
    from vint_train.models.nomad.nomad_vint import NoMaD_ViNT
    from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
    return NoMaD(
        NoMaD_ViNT(context_size=3, obs_encoding_size=256,
                   mha_num_attention_heads=4, mha_num_attention_layers=4,
                   mha_ff_dim_factor=4,
                   **({"vision_norm": VISION_NORM} if WORKSPACE == "experiments" else {})),
        ConditionalUnet1D(input_dim=2, global_cond_dim=256,
                          down_dims=[64, 128, 256], cond_predict_scale=False),
        DenseNetwork(256)).to(device)


def normalization_info(model):
    import torch.nn as nn
    result = {}
    for name in ("obs_encoder", "goal_encoder"):
        encoder = getattr(model.vision_encoder, name)
        batch = [m for m in encoder.modules() if isinstance(m, nn.BatchNorm2d)]
        group = [m for m in encoder.modules() if isinstance(m, nn.GroupNorm)]
        if VISION_NORM == "batch" and (not batch or group):
            raise RuntimeError(f"Expected BatchNorm only in {name}; a conversion may still be active")
        if VISION_NORM == "group" and (not group or batch):
            raise RuntimeError(f"Expected GroupNorm only in {name}")
        result[name] = {"batchnorm_layers": len(batch), "groupnorm_layers": len(group),
                        "eps": sorted(set(m.eps for m in batch + group)),
                        "batchnorm_momentum": sorted(set(m.momentum for m in batch)),
                        "track_running_stats": sorted(set(m.track_running_stats for m in batch))}
    return result


def noise_scheduler():
    from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
    scheduler = DDPMScheduler(num_train_timesteps=10,
                             beta_schedule="squaredcos_cap_v2", clip_sample=True,
                             prediction_type="epsilon")
    scheduler.set_timesteps(10)
    return scheduler


def normalizer():
    from torchvision.transforms import Normalize
    return Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def provenance():
    return {"source_sha256": source_digest(),
            "runner_sha256": sha256(Path(__file__)),
            "upstream_commit": (ROOT / "environments/source-commit.txt").read_text().strip(),
            "project_commit": subprocess.check_output(
                ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
            "manifest_sha256": sha256(ROOT / "data/recon_manifest.json"),
            "train_split_sha256": sha256(ROOT / "data/splits/recon/train/traj_names.txt"),
            "test_split_sha256": sha256(ROOT / "data/splits/recon/test/traj_names.txt"),
            "dependencies_sha256": sha256(ROOT / "environments/requirements.lock")}


def training(args):
    np, torch = libraries(args.seed)
    from torch.utils.data import DataLoader
    from diffusers.training_utils import EMAModel
    from warmup_scheduler import GradualWarmupScheduler
    from vint_train.training.train_utils import train_nomad
    import wandb

    dataset = make_dataset("train")
    config = {"run_name": args.name, "seed": args.seed, "epochs": args.epochs,
              "workspace": WORKSPACE, "vision_norm": VISION_NORM,
              "batch_size": args.batch_size, "lr": 1e-4, "optimizer": "AdamW",
              "warmup_scheduler_steps": 4, "scheduler_steps_per_epoch": 2,
              "scheduler": "cosine", "goal_mask_prob": 0.5, "alpha": 1e-4,
              "diffusion_steps": 10, "train_examples": len(dataset),
              "image_size": [96, 96], "context_size": 3, "prediction_horizon": 8,
              "evaluation": "fixed final epoch; test data not used for selection",
              "scope": "partial reproduction: 24 RECON trajectories, from scratch",
              **provenance()}
    if args.dry_run:
        print(json.dumps({"plan": config, "updates_per_epoch": math.ceil(len(dataset) / args.batch_size),
                          "training_started": False}, indent=2))
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. Use --dry-run to inspect the plan without training.")
    folder = ROOT / "runs" / WORKSPACE / args.name
    if folder.exists() and not args.resume:
        raise FileExistsError(f"{folder} already exists. Use --resume or another --name.")
    folder.mkdir(parents=True, exist_ok=True)
    if args.resume and not (folder / "checkpoint_latest.pt").exists():
        raise FileNotFoundError("No completed-epoch checkpoint to resume")
    if args.resume:
        old = json.loads((folder / "config.json").read_text())
        if (folder / "training_summary.json").exists():
            previous = json.loads((folder / "training_summary.json").read_text())
            if previous.get("status") == "completed":
                print(f"Training already completed: {folder}. Proceed to evaluate.")
                return
        for key in config:
            if key != "project_commit" and config[key] != old[key]:
                raise ValueError(f"Resume configuration/provenance changed: {key}")
    device = torch.device("cuda")
    model = make_model(device)
    norm_info = normalization_info(model)
    ema = EMAModel(model=model, power=0.75)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    warmup = GradualWarmupScheduler(optimizer, multiplier=1, total_epoch=4,
                                   after_scheduler=cosine)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, generator=generator)
    diffusion = noise_scheduler()
    start, total_seconds = 1, 0.0
    if args.resume:
        # This file was produced locally by this script and contains RNG state.
        checkpoint = torch.load(folder / "checkpoint_latest.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        ema.averaged_model.load_state_dict(checkpoint["ema"])
        ema.optimization_step = checkpoint["ema_optimization_step"]
        ema.decay = checkpoint["ema_decay"]
        optimizer.load_state_dict(checkpoint["optimizer"])
        warmup.load_state_dict(checkpoint["warmup"])
        cosine.load_state_dict(checkpoint["cosine"])
        random.setstate(checkpoint["python_rng"])
        np.random.set_state(checkpoint["numpy_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        generator.set_state(checkpoint["loader_rng"])
        start = checkpoint["epoch"] + 1
        total_seconds = checkpoint["total_training_seconds"]
        for filename in ("train_batches.csv", "epochs.csv"):
            trim_csv(folder / filename, start - 1)
    else:
        config.update(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                      cuda=torch.version.cuda, parameters=sum(p.numel() for p in model.parameters()),
                      normalization=norm_info,
                      started_at=datetime.now().astimezone().isoformat())
        write_json(folder / "config.json", config)
    wandb.init(mode="disabled")
    original_log = wandb.log
    sizes = [min(args.batch_size, len(dataset) - i) for i in range(0, len(dataset), args.batch_size)]
    try:
        with (folder / "console.log").open("a") as log:
            with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
                for epoch in range(start, args.epochs + 1):
                    lr = optimizer.param_groups[0]["lr"]
                    recorder = TrainRecorder(folder, epoch, args.seed, sizes, lr)
                    wandb.log = recorder.log
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    begun = time.perf_counter()
                    train_nomad(model=model, ema_model=ema, optimizer=optimizer, dataloader=loader,
                                transform=normalizer(), device=device, noise_scheduler=diffusion,
                                goal_mask_prob=0.5, project_folder=str(folder), epoch=epoch - 1,
                                alpha=1e-4, print_log_freq=100, wandb_log_freq=0,
                                image_log_freq=0, num_images_log=1, use_wandb=False)
                    torch.cuda.synchronize()
                    seconds = time.perf_counter() - begun
                    total_seconds += seconds
                    # Preserve the authors' two scheduler advances per epoch.
                    warmup.step()
                    warmup.step()
                    row = {"seed": args.seed, "epoch": epoch, "updates": len(loader),
                           "examples": len(dataset), "learning_rate": lr,
                           "next_learning_rate": optimizer.param_groups[0]["lr"],
                           **recorder.means(), "training_seconds": seconds,
                           "peak_gpu_mib": torch.cuda.max_memory_allocated() / 1024**2}
                    append_csv(folder / "epochs.csv", row)
                    temporary = folder / "checkpoint_latest.pt.tmp"
                    torch.save({"epoch": epoch, "model": model.state_dict(),
                                "ema": ema.averaged_model.state_dict(),
                                "ema_optimization_step": ema.optimization_step, "ema_decay": ema.decay,
                                "optimizer": optimizer.state_dict(),
                                "warmup": {k: v for k, v in warmup.state_dict().items() if k != "after_scheduler"},
                                "cosine": cosine.state_dict(), "python_rng": random.getstate(),
                                "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                                "cuda_rng": torch.cuda.get_rng_state_all(), "loader_rng": generator.get_state(),
                                "total_training_seconds": total_seconds}, temporary)
                    temporary.replace(folder / "checkpoint_latest.pt")
                    print(json.dumps(row), flush=True)
                # Export the final completed epoch, including when resuming an already completed run.
                temp_ema = folder / "ema_final.pth.tmp"
                torch.save(ema.averaged_model.state_dict(), temp_ema)
                temp_ema.replace(folder / "ema_final.pth")
                write_json(folder / "training_summary.json", {
                    "status": "completed", "epochs": args.epochs,
                    "total_updates": len(loader) * args.epochs,
                    "total_training_seconds": total_seconds,
                    "checkpoint_sha256": sha256(folder / "ema_final.pth"),
                    "completed_at": datetime.now().astimezone().isoformat()})
    finally:
        wandb.log = original_log
        wandb.finish()
    print(f"Training complete: {folder}\nNext: evaluate --name {args.name}")


def per_example_metrics(predictions, labels, distance, valid, spacing):
    import torch
    import torch.nn.functional as F
    result = {"action_valid": valid.long(), "distance_target_steps": distance,
              "distance_pred_steps": predictions["gc_distance"].flatten()}
    result["distance_sq_error_steps2"] = (result["distance_pred_steps"] - distance).square()
    for mode in ("gc", "uc"):
        pred = predictions[mode + "_actions"]
        error = pred - labels
        result[mode + "_mse_normalized"] = error.square().mean(dim=(1, 2))
        distances = torch.linalg.vector_norm(error, dim=-1) * spacing
        result[mode + "_ade_m"] = distances.mean(dim=1)
        result[mode + "_fde_m"] = distances[:, -1]
        result[mode + "_waypoint_cosine"] = F.cosine_similarity(pred, labels, dim=-1).mean(dim=1)
        result[mode + "_trajectory_cosine"] = F.cosine_similarity(pred.flatten(1), labels.flatten(1), dim=-1)
    return result


def evaluation(args):
    np, torch = libraries(args.eval_seed)
    from torch.utils.data import DataLoader
    from vint_train.training.train_utils import model_output, get_delta, normalize_data, ACTION_STATS
    from tqdm import tqdm
    folder = ROOT / "runs" / WORKSPACE / args.name
    config = json.loads((folder / "config.json").read_text())
    if config.get("workspace", "baseline") != WORKSPACE or config.get("vision_norm", "group") != VISION_NORM:
        raise ValueError("Use the same --workspace and --vision-norm as in training")
    summary = json.loads((folder / "training_summary.json").read_text())
    if summary["status"] != "completed":
        raise RuntimeError("Finish training before evaluation")
    current = provenance()
    for key in ("source_sha256", "manifest_sha256", "train_split_sha256", "test_split_sha256", "dependencies_sha256"):
        if current[key] != config[key]:
            raise RuntimeError(f"Source/data provenance changed: {key}")
    checkpoint = folder / "ema_final.pth"
    if sha256(checkpoint) != summary["checkpoint_sha256"]:
        raise RuntimeError("Final checkpoint hash differs from training summary")
    output = folder / f"test-seed{args.eval_seed}-batch{args.batch_size}"
    if output.exists():
        if args.retry_incomplete and not (output / "summary.json").exists():
            output.rename(output.with_name(output.name + "-incomplete-" + str(time.time_ns())))
        else:
            raise FileExistsError(f"{output} exists. Use --retry-incomplete only for an interrupted evaluation.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    output.mkdir()
    dataset = make_dataset("test")
    fixed = FixedSamples(dataset, args.eval_seed)
    loader = DataLoader(fixed, batch_size=args.batch_size, shuffle=False, num_workers=0)
    device = torch.device("cuda")
    model = make_model(device)
    normalization_info(model)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()
    diffusion, transform = noise_scheduler(), normalizer()
    # Model construction consumes RNG; reset to the documented evaluation seed.
    torch.manual_seed(args.eval_seed)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    begun = time.perf_counter()
    rows, index = [], 0
    with (output / "examples.csv").open("w", newline="") as ef, (output / "waypoints.csv").open("w", newline="") as wf:
        ew = None
        ww = csv.DictWriter(wf, fieldnames=["sample_index", "trajectory", "observation_frame", "action_valid",
                                           "horizon_step", "true_x_m", "true_y_m", "gc_x_m", "gc_y_m", "uc_x_m", "uc_y_m"])
        ww.writeheader()
        with torch.no_grad():
            for batch in tqdm(loader, desc="Full RECON test"):
                obs, goal, actions, distance, _, _, valid = batch
                obs = torch.cat([transform(i) for i in torch.split(obs, 3, dim=1)], dim=1).to(device)
                goal, labels = transform(goal).to(device), actions.to(device)
                pred = model_output(model, diffusion, obs, goal, 8, 2, 1, device)
                metrics = per_example_metrics(pred, labels, distance.to(device), valid.to(device), 0.25)
                # Identical noisy actions and timesteps for all three goal-mask modes.
                clean = torch.from_numpy(normalize_data(get_delta(actions), ACTION_STATS)).float().to(device)
                noise = torch.randn_like(clean)
                ts = torch.randint(0, 10, (len(actions),), device=device)
                noisy = diffusion.add_noise(clean, noise, ts)
                modes = {"gc": torch.zeros(len(actions), device=device, dtype=torch.long),
                         "uc": torch.ones(len(actions), device=device, dtype=torch.long),
                         "random": (torch.rand(len(actions), device=device) < 0.5).long()}
                for mode, mask in modes.items():
                    cond = model("vision_encoder", obs_img=obs, goal_img=goal, input_goal_mask=mask)
                    estimated = model("noise_pred_net", sample=noisy, timestep=ts, global_cond=cond)
                    metrics[mode + "_noise_mse"] = (estimated - noise).square().mean(dim=(1, 2))
                arrays = {key: value.cpu().numpy() for key, value in metrics.items()}
                points = {mode: pred[mode + "_actions"].cpu().numpy() * 0.25 for mode in ("gc", "uc")}
                truth = actions.numpy() * 0.25
                for j in range(len(actions)):
                    trajectory, frame, _ = dataset.index_to_data[index]
                    row = {"sample_index": index, "trajectory": trajectory, "observation_frame": int(frame),
                           **{key: float(values[j]) for key, values in arrays.items()}}
                    if not all(math.isfinite(v) for v in row.values() if isinstance(v, (int, float))):
                        raise RuntimeError("Nonfinite test result")
                    if ew is None:
                        ew = csv.DictWriter(ef, fieldnames=list(row)); ew.writeheader()
                    ew.writerow(row); rows.append(row)
                    for h in range(8):
                        ww.writerow({"sample_index": index, "trajectory": trajectory,
                                     "observation_frame": int(frame), "action_valid": int(valid[j]),
                                     "horizon_step": h + 1, "true_x_m": float(truth[j,h,0]),
                                     "true_y_m": float(truth[j,h,1]),
                                     **{f"{m}_{axis}_m": float(points[m][j,h,k])
                                        for m in ("gc", "uc") for k,axis in enumerate(("x", "y"))}})
                    index += 1
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - begun
    assert len(rows) == len(dataset), "Evaluation did not cover the whole test set"
    metrics_rows = []
    for metric in arrays:
        if metric in {"action_valid", "distance_target_steps", "distance_pred_steps"}:
            continue
        use_all = metric.endswith("noise_mse") or metric.startswith("distance_")
        values = [row[metric] for row in rows if use_all or row["action_valid"] == 1]
        if not values:
            raise RuntimeError(f"No valid observations for {metric}")
        unit = "m" if metric.endswith("_m") else "steps^2" if metric.startswith("distance_") else "dimensionless"
        metrics_rows.append({"metric": metric, "mean": sum(values) / len(values),
                             "n": len(values), "unit": unit,
                             "population": "all examples" if use_all else "action_valid=1"})
    for row in metrics_rows:
        append_csv(output / "metrics.csv", row)
    result = {"run_name": args.name, "training_seed": config["seed"], "eval_seed": args.eval_seed,
              "workspace": WORKSPACE, "vision_norm": VISION_NORM,
              "eval_batch_size": args.batch_size, "checkpoint_sha256": sha256(checkpoint),
              "test_examples": len(rows), "valid_action_examples": sum(r["action_valid"] == 1 for r in rows),
              "evaluation_seconds": elapsed, "peak_gpu_mib": torch.cuda.max_memory_allocated()/1024**2,
              "sampling": "one stochastic trajectory per mode and example; no best-of-N selection",
              "aggregation": "equal per-example weights; no batch-mean averaging or 0.01 smoothing",
              "waypoint_to_meter_scale": 0.25, "metrics": metrics_rows, **provenance()}
    write_json(output / "summary.json", result)
    print(json.dumps(result, indent=2))
    print(f"CSV results: {output}")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="Train original NoMaD and record every batch/epoch")
    train.add_argument("--name", default="original-seed0")
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--batch-size", type=int, default=16)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--resume", action="store_true")
    train.add_argument("--dry-run", action="store_true", help="Check data and print plan; no model or optimizer is created")
    evaluate = sub.add_parser("evaluate", help="Evaluate the final EMA on every test example")
    evaluate.add_argument("--name", default="original-seed0")
    evaluate.add_argument("--batch-size", type=int, default=16)
    evaluate.add_argument("--eval-seed", type=int, default=12345)
    evaluate.add_argument("--retry-incomplete", action="store_true",
                          help="Archive an interrupted evaluation and retry with the same settings")
    for command in (train, evaluate):
        command.add_argument("--workspace", choices=["baseline", "experiments"], default="baseline")
        command.add_argument("--vision-norm", choices=["group", "batch"], default="group",
                             help="Normalization of both EfficientNet visual encoders only")
    return p


def main():
    global WORKSPACE, VISION_NORM, SOURCE
    p = parser()
    args = p.parse_args()
    WORKSPACE, VISION_NORM = args.workspace, args.vision_norm
    SOURCE = ROOT / "workspaces" / WORKSPACE / "train"
    if WORKSPACE == "baseline" and VISION_NORM != "group":
        p.error("Keep the baseline unchanged; use --workspace experiments for BatchNorm")
    if args.batch_size < 1 or getattr(args, "epochs", 1) < 1:
        p.error("Batch size and epochs must be positive")
    seed = args.seed if args.command == "train" else args.eval_seed
    if not 0 <= seed < 2**32:
        p.error("Seeds must be between 0 and 2**32-1")
    if Path(args.name).name != args.name or args.name in {".", "..", ""}:
        p.error("--name must be a simple folder name, not a path")
    if getattr(args, "resume", False) and getattr(args, "dry_run", False):
        p.error("Use --resume or --dry-run separately")
    if args.command == "train":
        training(args)
    else:
        evaluation(args)


if __name__ == "__main__":
    main()
