#!/usr/bin/env python3

import argparse
import csv
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


CANDIDATE_METHODS = ["candidate_mean", "candidate_vote", "candidate_logprob"]
BASELINE_METHODS = ["standard", "zero_latent"]
LEGEND_ORDER = [
    "zero_latent",
    "candidate_mean",
    "candidate_vote",
    "candidate_logprob",
    "standard",
]
DISPLAY_LABELS = {
    "candidate_mean": "Mean",
    "candidate_vote": "Voting",
    "candidate_logprob": "LogProb",
    "standard": "Baseline",
    "zero_latent": "Zero-Noise",
}
COLORS = {
    "candidate_mean": "#0B8F8C",
    "candidate_vote": "#1E90FF",
    "candidate_logprob": "#8B0000",
    "standard": "#000000",
    "zero_latent": "#FF2400",
}


def parse_args():
    default_output_dir = Path(os.environ.get("REINFLOW_LOG_DIR", "log")) / "inference_ablation_plots"
    parser = argparse.ArgumentParser(
        description="Plot PPO ReFlow inference sampling ablation CSVs."
    )
    parser.add_argument(
        "--result-csv",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="CSV to plot. Repeat for multiple environments. LABEL controls the output filename.",
    )
    parser.add_argument(
        "--results-root",
        action="append",
        default=[],
        help="Recursively discover the newest ablation_results_*.csv per label under this directory.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(default_output_dir),
        help=f"Directory for PDF/PNG/CSV outputs. Default: {default_output_dir}",
    )
    parser.add_argument(
        "--output-suffix",
        default="",
        help="Suffix appended before each output extension, for example _midrange.",
    )
    parser.add_argument(
        "--ylim",
        action="append",
        default=[],
        help=(
            "Y-axis override. Use LABEL:ymin:ymax or prefix:env:ymin:ymax "
            "for compatibility with earlier plotting commands."
        ),
    )
    return parser.parse_args()


def empty_dataset():
    return {method: {} for method in CANDIDATE_METHODS + BASELINE_METHODS}


def sanitize_label(label):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(label)).strip("_")


def parse_result_csv_arg(item):
    if "=" not in item:
        path = Path(item)
        label = infer_label_from_path(path)
        return label, path
    label, path = item.split("=", 1)
    return sanitize_label(label), Path(path)


def infer_label_from_path(path):
    stem = path.stem
    if stem.startswith("ablation_results_"):
        stem = stem[len("ablation_results_") :]
    return sanitize_label(stem)


def discover_result_csvs(roots):
    latest_by_label = {}
    for root in roots:
        root_path = Path(root)
        for csv_path in root_path.rglob("ablation_results_*.csv"):
            label = infer_label_from_path(csv_path)
            current = latest_by_label.get(label)
            if current is None or csv_path.stat().st_mtime > current.stat().st_mtime:
                latest_by_label[label] = csv_path
    return sorted(latest_by_label.items())


def parse_float(value, default=0.0):
    if value in (None, ""):
        return default
    return float(value)


def load_ablation_csv(path):
    dataset = empty_dataset()
    with open(path, "r", newline="") as f:
        for row in csv.DictReader(f):
            method = row["method"]
            if method in CANDIDATE_METHODS:
                n = int(row["N"])
                dataset[method][n] = {
                    "reward": float(row["mean_reward"]),
                    "std": parse_float(row.get("std_reward"), 0.0),
                }
            elif method in BASELINE_METHODS:
                dataset[method] = {
                    "reward": float(row["mean_reward"]),
                    "std": parse_float(row.get("std_reward"), 0.0),
                }
    return dataset


def parse_ylim_overrides(raw_overrides):
    overrides = {}
    for item in raw_overrides:
        parts = item.split(":")
        if len(parts) == 3:
            label, ymin, ymax = parts
        elif len(parts) == 4:
            prefix, env, ymin, ymax = parts
            label = f"{prefix}{env}"
        else:
            raise ValueError(
                f"Invalid --ylim '{item}'. Expected LABEL:ymin:ymax or prefix:env:ymin:ymax."
            )
        overrides[sanitize_label(label)] = (float(ymin), float(ymax))
    return overrides


def has_data(dataset):
    for method in CANDIDATE_METHODS:
        if dataset[method]:
            return True
    for method in BASELINE_METHODS:
        if isinstance(dataset[method], dict) and "reward" in dataset[method]:
            return True
    return False


def plot_dataset(label, dataset, output_dir, output_suffix="", ylim=None):
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))
    legend_entries = {}

    for method in CANDIDATE_METHODS:
        if not dataset[method]:
            continue
        x_values = sorted(dataset[method])
        rewards = np.array([dataset[method][n]["reward"] for n in x_values])
        stds = np.array([dataset[method][n]["std"] for n in x_values])
        line, = ax.plot(
            x_values,
            rewards,
            marker="o",
            label=DISPLAY_LABELS[method],
            color=COLORS[method],
            linewidth=3,
        )
        ax.fill_between(
            x_values,
            rewards - stds,
            rewards + stds,
            color=COLORS[method],
            alpha=0.2,
        )
        legend_entries[method] = line

    if "reward" in dataset["standard"]:
        mean_val = dataset["standard"]["reward"]
        std_val = dataset["standard"].get("std", 0.0)
        line = ax.axhline(
            y=mean_val,
            color=COLORS["standard"],
            linestyle="--",
            label=DISPLAY_LABELS["standard"],
            linewidth=2,
        )
        if std_val:
            ax.axhspan(
                mean_val - std_val,
                mean_val + std_val,
                color=COLORS["standard"],
                alpha=0.1,
            )
        legend_entries["standard"] = line

    if "reward" in dataset["zero_latent"]:
        mean_val = dataset["zero_latent"]["reward"]
        std_val = dataset["zero_latent"].get("std", 0.0)
        line = ax.axhline(
            y=mean_val,
            color=COLORS["zero_latent"],
            linestyle="-.",
            label=DISPLAY_LABELS["zero_latent"],
            linewidth=3,
        )
        if std_val:
            ax.axhspan(
                mean_val - std_val,
                mean_val + std_val,
                color=COLORS["zero_latent"],
                alpha=0.18,
            )
        legend_entries["zero_latent"] = line

    handles = [legend_entries[key] for key in LEGEND_ORDER if key in legend_entries]
    labels = [DISPLAY_LABELS[key] for key in LEGEND_ORDER if key in legend_entries]

    ax.set_xscale("linear")
    ax.set_xticks([2, 128, 256, 384, 512, 640, 768, 896, 1024])
    ax.tick_params(axis="both", labelsize=20)
    ax.set_xlabel("Number of Candidates (N)", fontsize=22)
    ax.set_ylabel("Evaluation Reward", fontsize=22)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        frameon=False,
        fontsize=16,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    output_base = output_dir / f"{sanitize_label(label)}_ablation{output_suffix}"
    plt.tight_layout()
    fig.savefig(f"{output_base}.png", bbox_inches="tight")
    fig.savefig(f"{output_base}.pdf", bbox_inches="tight")
    plt.close(fig)
    return output_base


def export_combined_csv(all_data, output_dir, output_suffix=""):
    rows = []
    for label, dataset in all_data.items():
        for method in BASELINE_METHODS:
            if "reward" in dataset[method]:
                rows.append(
                    {
                        "env": label,
                        "method": method,
                        "N": "baseline",
                        "mean_reward": dataset[method]["reward"],
                        "std_reward": dataset[method].get("std", ""),
                    }
                )
        for method in CANDIDATE_METHODS:
            for n in sorted(dataset[method]):
                rows.append(
                    {
                        "env": label,
                        "method": method,
                        "N": n,
                        "mean_reward": dataset[method][n]["reward"],
                        "std_reward": dataset[method][n].get("std", ""),
                    }
                )

    if not rows:
        return None
    output_path = output_dir / f"ablation_results{output_suffix}.csv"
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["env", "method", "N", "mean_reward", "std_reward"]
        )
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    ylim_overrides = parse_ylim_overrides(args.ylim)

    csv_items = [parse_result_csv_arg(item) for item in args.result_csv]
    csv_items.extend(discover_result_csvs(args.results_root))
    if not csv_items:
        raise SystemExit("No CSVs provided. Use --result-csv LABEL=PATH or --results-root PATH.")

    all_data = {}
    for label, path in csv_items:
        if not path.exists():
            raise FileNotFoundError(path)
        dataset = load_ablation_csv(path)
        if not has_data(dataset):
            print(f"Skipping {label}: no ablation rows in {path}")
            continue
        all_data[label] = dataset
        output_base = plot_dataset(
            label,
            dataset,
            output_dir,
            output_suffix=args.output_suffix,
            ylim=ylim_overrides.get(sanitize_label(label)),
        )
        print(f"Saved {output_base}.pdf")

    combined_csv = export_combined_csv(all_data, output_dir, args.output_suffix)
    if combined_csv is not None:
        print(f"Saved {combined_csv}")


if __name__ == "__main__":
    main()
