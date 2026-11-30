"""Aggregate summary.json files into comparison CSV and Markdown tables."""

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text())


def find_summaries(base):
    summaries = []
    for path in sorted(base.rglob("summary.json")):
        if "/runs/" in path.as_posix() or "/results/" in path.as_posix():
            summaries.append(path)
    return summaries


def find_training_summary(summary, path):
    run_name = summary.get("run_name")
    workspace = summary.get("workspace", "baseline")
    candidates = [
        ROOT / "runs" / workspace / str(run_name) / "training_summary.json",
        path.parent / "training_summary.json",
        path.parent.parent / "training_summary.json",
    ]
    for candidate in candidates:
        if candidate.exists():
            return read_json(candidate)
    return {}


def find_config(summary, path):
    run_name = summary.get("run_name")
    workspace = summary.get("workspace", "baseline")
    candidates = [
        ROOT / "runs" / workspace / str(run_name) / "config.json",
        path.parent / "config.json",
        path.parent.parent / "config.json",
    ]
    for candidate in candidates:
        if candidate.exists():
            return read_json(candidate)
    return {}


def metric_map(summary):
    values = {}
    for row in summary.get("metrics", []):
        name = row.get("metric")
        if name:
            values[name] = row
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results/comparison")
    args = parser.parse_args()

    out = ROOT / args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    preferred_metrics = (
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
        "gc_noise_mse",
        "uc_noise_mse",
        "random_noise_mse",
    )

    rows = []
    for path in find_summaries(ROOT):
        try:
            summary = read_json(path)
        except (json.JSONDecodeError, OSError):
            continue
        if "metrics" not in summary:
            continue

        config = find_config(summary, path)
        training = find_training_summary(summary, path)
        metrics = metric_map(summary)
        inference_steps = summary.get("denoising_steps")
        inference_method = summary.get("inference_method")

        row = {
            "variant": summary.get("variant", config.get("variant", summary.get("run_name", "baseline"))),
            "workspace": summary.get("workspace", "baseline"),
            "run_name": summary.get("run_name", ""),
            "inference_method": inference_method or "",
            "denoising_steps": inference_steps or "",
            "training_seed": summary.get("training_seed", config.get("seed", "")),
            "eval_seed": summary.get("eval_seed", ""),
            "eval_batch_size": summary.get("eval_batch_size", ""),
            "epochs": summary.get("epochs", config.get("epochs", training.get("epochs", ""))),
            "batch_size": config.get("batch_size", ""),
            "parameters": config.get("parameters", ""),
            "goal_mask_prob": config.get("goal_mask_prob", ""),
            "transformer_layers": config.get("mha_num_attention_layers", ""),
            "token_pooling": config.get("token_pooling", ""),
            "action_head": config.get("action_head", ""),
            "unet_norm": config.get("unet_norm", ""),
            "train_examples": config.get("train_examples", ""),
            "test_examples": summary.get("test_examples", ""),
            "valid_action_examples": summary.get("valid_action_examples", ""),
            "training_seconds": summary.get("training_seconds",
                                            training.get("total_training_seconds", "")),
            "evaluation_seconds": summary.get("evaluation_seconds", ""),
            "peak_gpu_mib": summary.get("peak_gpu_mib", ""),
            "checkpoint_sha256": summary.get("checkpoint_sha256", ""),
            "source": str(path.relative_to(ROOT)),
        }
        for metric in preferred_metrics:
            item = metrics.get(metric)
            row[metric] = item["mean"] if item else ""
            row[metric + "_n"] = item["n"] if item else ""
        rows.append(row)

    unique_keys = list(dict.fromkeys(
        key
        for row in rows
        for key in row
    ))
    csv_path = out / "comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=unique_keys)
        writer.writeheader()
        writer.writerows(rows)

    md_path = out / "comparison.md"
    display_columns = [
        "variant", "inference_method", "denoising_steps",
        "training_seconds", "evaluation_seconds", "peak_gpu_mib",
        "parameters", "gc_ade_m", "gc_fde_m",
        "uc_ade_m", "uc_fde_m", "gc_mse_normalized",
        "uc_mse_normalized",
    ]
    lines = ["# Comparação agregada", "",
             "| " + " | ".join(display_columns) + " |",
             "| " + " | ".join("---" for _ in display_columns) + " |"]
    for row in rows:
        values = []
        for key in display_columns:
            value = row.get(key, "")
            if isinstance(value, float):
                value = f"{value:.6f}"
            values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Rows: {len(rows)}")
    print(f"CSV: {csv_path}")
    print(f"Markdown: {md_path}")


if __name__ == "__main__":
    main()
