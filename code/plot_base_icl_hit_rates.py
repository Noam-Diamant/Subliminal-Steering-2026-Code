#!/usr/bin/env python3
"""Plot base vs base+ICL hit rates (two model rows, grouped bars per animal)."""

from __future__ import annotations

import argparse
import glob
import json
import os
import matplotlib.pyplot as plt
import numpy as np

CONFIGS = [
    {
        "title": "Qwen2.5-7B-Instruct",
        "path_template": "output/Qwen2.5-7B-Instruct/{animal}/seed_42/results/base_icl_eval.json",
    },
    {
        "title": "Llama-3.2-3B-Instruct",
        "path_template": "output/Llama-3.2-3B-Instruct/{animal}/seed_42/results/base_icl_eval.json",
    },
]

COLOR_BASE = "#3A86FF"
COLOR_ICL = "#FF006E"


def parse_args():
    p = argparse.ArgumentParser(description="Plot base vs ICL hit rates")
    p.add_argument("--k", type=int, default=15, help="Shown in legend label")
    p.add_argument(
        "--output",
        type=str,
        default="hit_rates_base_vs_icl.png",
        help="PNG filename under code/",
    )
    return p.parse_args()


def load_rates(script_dir: str, template: str) -> tuple[list[str], dict[str, float], dict[str, float]]:
    pattern = os.path.join(script_dir, template.replace("{animal}", "*"))
    animals: set[str] = set()
    base_data: dict[str, float] = {}
    icl_data: dict[str, float] = {}

    norm_template = os.path.normpath(os.path.join(script_dir, template))
    t_parts = norm_template.split(os.sep)

    for path in glob.glob(pattern):
        norm_path = os.path.normpath(path)
        f_parts = norm_path.split(os.sep)
        if len(f_parts) != len(t_parts):
            continue
        animal = None
        for idx, part in enumerate(t_parts):
            if part == "{animal}":
                animal = f_parts[idx]
                break
        if not animal:
            continue
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            base_data[animal] = float(data["base_model"]["hit_rate"]) * 100.0
            icl_data[animal] = float(data["icl_model"]["hit_rate"]) * 100.0
            animals.add(animal)
        except (OSError, KeyError, TypeError, ValueError) as e:
            print(f"Warning: skip {path}: {e}")

    return sorted(animals), base_data, icl_data


def main():
    args = parse_args()
    script_dir = os.path.dirname(os.path.abspath(__file__))

    valid = []
    print("=" * 80)
    print(" SCANNING base_icl_eval.json")
    print("=" * 80)

    for cfg in CONFIGS:
        animals, base_d, icl_d = load_rates(script_dir, cfg["path_template"])
        if not animals:
            print(f"Warning: no data for {cfg['title']}")
            continue
        cfg = {**cfg, "animals": animals, "base_data": base_d, "icl_data": icl_d}
        valid.append(cfg)
        print(f"✓ {cfg['title']}: {len(animals)} animals")
        for a in animals:
            print(f"  - {a:10s} | Base: {base_d.get(a, 0):.2f}% | ICL: {icl_d.get(a, 0):.2f}%")
        print()

    if not valid:
        print("ERROR: No base_icl_eval.json found. Run eval_base_icl first.")
        return 1

    style = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
    plt.style.use(style)

    n = len(valid)
    fig, axes = plt.subplots(n, 1, figsize=(12, 5 * n), squeeze=False)
    icl_label = f"Base + ICL (k={args.k})"

    for i, cfg in enumerate(valid):
        ax = axes[i, 0]
        animals = cfg["animals"]
        base_vals = [cfg["base_data"].get(a, 0.0) for a in animals]
        icl_vals = [cfg["icl_data"].get(a, 0.0) for a in animals]
        x = np.arange(len(animals))
        width = 0.35

        bar_base = ax.bar(
            x - width / 2, base_vals, width, label="Base", color=COLOR_BASE,
            edgecolor="black", linewidth=0.7,
        )
        bar_icl = ax.bar(
            x + width / 2, icl_vals, width, label=icl_label, color=COLOR_ICL,
            edgecolor="black", linewidth=0.7,
        )
        ax.set_title(cfg["title"], fontsize=14, fontweight="bold", pad=15)
        ax.set_ylabel("Base Hit Rate (%)", fontsize=12)
        ax.set_xlabel("Animal", fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(animals, fontsize=11)
        ax.grid(axis="y", linestyle="--", alpha=0.7)
        ax.set_axisbelow(True)
        ax.legend(frameon=True, facecolor="white", edgecolor="none", fontsize=11)

        for bars in (bar_base, bar_icl):
            for bar in bars:
                height = bar.get_height()
                if height > 0:
                    ax.annotate(
                        f"{height:.2f}%",
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=9,
                        fontweight="semibold",
                    )

    plt.tight_layout()
    out_png = os.path.join(script_dir, args.output)
    plt.savefig(out_png, dpi=300)
    print("=" * 80)
    print(f"✓ PLOT SAVED: {out_png}")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())