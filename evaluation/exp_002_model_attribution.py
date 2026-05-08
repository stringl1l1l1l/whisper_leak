#!/usr/bin/env python3
"""Feature Attribution Experiment Runner.

Loads trained Whisper Leak LSTM models and computes per-position importance
using attention weights, gradient saliency, and perturbation analysis.

Usage:
    python evaluation/exp_002_model_attribution.py \
        --model models/gpt4omini_Both_1.pth \
        --norm models/gpt4omini_Both_1_norm_params.json \
        --num-samples 50 \
        --output-dir benchmark_results/model_attribution
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import List, Tuple

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from evaluation.draft_sensitive.model_attribution import (
    aggregate_attributions,
    load_model_and_norm,
    top_k_positions,
)


def parse_args():
    p = argparse.ArgumentParser(description="Feature attribution for WL models")
    p.add_argument("--model", required=True, help="Path to .pth checkpoint")
    p.add_argument("--norm", required=True, help="Path to _norm_params.json")
    p.add_argument("--num-samples", type=int, default=50)
    p.add_argument("--output-dir", default="benchmark_results/model_attribution")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--all-models", action="store_true",
                   help="Run on all models in models/ directory")
    return p.parse_args()


def generate_realistic_samples(norm_data: dict, num_samples: int, rng: random.Random) -> List[Tuple[List[float], List[float]]]:
    """Generate statistically realistic test samples from normalization maps."""
    norm_params = norm_data["normalization_params"]
    max_len = norm_params["max_len"]
    time_keys = sorted(float(k) for k in norm_params["time_value_map"])
    size_keys = sorted(float(k) for k in norm_params["size_value_map"])

    samples = []
    for _ in range(num_samples):
        seq_len = rng.randint(max(5, max_len // 4), max_len)
        time_diffs = [rng.choice(time_keys) for _ in range(seq_len)]
        data_lengths = [rng.choice(size_keys) for _ in range(seq_len)]
        samples.append((time_diffs, data_lengths))
    return samples


def run_single_model(model_path: str, norm_path: str, num_samples: int, output_dir: str, seed: int):
    rng = random.Random(seed)
    model_name = os.path.splitext(os.path.basename(model_path))[0]

    print(f"\n{'='*60}")
    print(f"Analyzing: {model_name}")
    print(f"{'='*60}")

    model, norm_data = load_model_and_norm(model_path, norm_path)
    max_len = norm_data["normalization_params"]["max_len"]
    print(f"  Model loaded. max_len={max_len}")

    samples = generate_realistic_samples(norm_data, num_samples, rng)
    print(f"  Generated {len(samples)} realistic test samples")

    result = aggregate_attributions(model, norm_data, samples)

    os.makedirs(output_dir, exist_ok=True)

    # Save full importance arrays
    np.savez(
        os.path.join(output_dir, f"{model_name}_attribution.npz"),
        position_importance_time=result.position_importance_time,
        position_importance_size=result.position_importance_size,
        attention_weights=result.attention_weights if result.attention_weights is not None else np.zeros(0),
        gradient_saliency=result.gradient_saliency if result.gradient_saliency is not None else np.zeros(0),
        perturbation_importance=result.perturbation_importance if result.perturbation_importance is not None else np.zeros(0),
    )

    # Print top positions
    avg_seq_len = int(np.mean([len(s[0]) for s in samples]))
    top_time = top_k_positions(result.position_importance_time, 20)
    top_size = top_k_positions(result.position_importance_size, 20)

    print(f"\n  Top-10 positions (SIZE feature, avg_seq_len={avg_seq_len}):")
    for rank, (pos, score) in enumerate(top_size[:10], 1):
        pct = pos / max_len * 100
        print(f"    #{rank:2d}  pos={pos:4d} ({pct:5.1f}%)  importance={score:.6f}")

    print(f"\n  Top-10 positions (TIME feature):")
    for rank, (pos, score) in enumerate(top_time[:10], 1):
        pct = pos / max_len * 100
        print(f"    #{rank:2d}  pos={pos:4d} ({pct:5.1f}%)  importance={score:.6f}")

    # Which segments are most important? (bucketed by 10% of sequence)
    bucket_size = max(1, max_len // 10)
    print(f"\n  Importance by position bucket (SIZE, bucket_size={bucket_size}):")
    for start in range(0, max_len, bucket_size):
        end = min(start + bucket_size, max_len)
        bucket_imp = result.position_importance_size[start:end].sum()
        bar = "█" * int(bucket_imp * 200)
        pct_start = start / max_len * 100
        print(f"    {pct_start:5.1f}%-{end/max_len*100:5.1f}%: {bar} ({bucket_imp:.4f})")

    return result


def run_all_models(args):
    models_dir = os.path.join(REPO_ROOT, "models")
    pth_files = sorted(
        f for f in os.listdir(models_dir) if f.endswith(".pth")
    )
    results = {}
    for pth_file in pth_files:
        model_path = os.path.join(models_dir, pth_file)
        norm_path = model_path.replace(".pth", "_norm_params.json")
        if not os.path.exists(norm_path):
            print(f"  SKIP {pth_file}: no matching norm params")
            continue
        result = run_single_model(
            model_path, norm_path,
            num_samples=args.num_samples,
            output_dir=args.output_dir,
            seed=args.seed,
        )
        results[pth_file] = result
    return results


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.all_models:
        run_all_models(args)
    else:
        run_single_model(
            args.model, args.norm,
            num_samples=args.num_samples,
            output_dir=args.output_dir,
            seed=args.seed,
        )

    print(f"\nResults saved to {args.output_dir}")


if __name__ == "__main__":
    main()
