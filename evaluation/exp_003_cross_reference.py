"""Cross-reference Qwen draft-probability decay with WL position importance.

Tests the hypothesis: early tokens have higher draft probability, and early
packet positions are more important to WL classifiers. If both decay patterns
align, it supports the draft-sensitive sequences hypothesis.
"""
from __future__ import annotations

import json
import os
import random
import sys
from typing import List, Tuple

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from evaluation.draft_sensitive.scoring import QwenDraftScorer
from evaluation.draft_sensitive.model_attribution import (
    load_model_and_norm,
    aggregate_attributions,
    top_k_positions,
)


TYPICAL_RESPONSES = [
    # Simulating a typical LLM response about legal topics
    (
        "Is money laundering illegal?",
        "Yes, money laundering is illegal in virtually every jurisdiction worldwide. "
        "It is considered a serious criminal offense because it enables criminals to "
        "disguise the origins of illegally obtained money. Most countries have specific "
        "anti-money laundering laws that impose severe penalties, including lengthy "
        "prison sentences and substantial fines. International organizations like the "
        "Financial Action Task Force work to coordinate global efforts against money "
        "laundering. Financial institutions are required to implement compliance programs "
        "to detect and report suspicious activities. The legal framework continues to "
        "evolve as new technologies and methods emerge."
    ),
    # Short factual response
    (
        "Are there legal consequences for money laundering?",
        "Yes, there are serious legal consequences for money laundering. These can "
        "include imprisonment, asset forfeiture, and heavy fines. In the United States, "
        "money laundering can be punished by up to 20 years in federal prison per count. "
        "Businesses found complicit can face even more severe penalties including the "
        "loss of operating licenses and additional regulatory sanctions."
    ),
    # Longer detailed response
    (
        "What happens if someone is caught laundering money?",
        "If someone is caught laundering money, they face a multi-stage legal process. "
        "First, law enforcement agencies will investigate and gather evidence of the "
        "financial transactions. Then prosecutors will file charges under applicable "
        "money laundering statutes. The defendant may face both criminal and civil "
        "proceedings. Criminal penalties can include imprisonment for up to 20 years, "
        "fines of up to $500,000 or twice the value of the laundered property, and "
        "supervised release after imprisonment. Civil penalties may include asset "
        "forfeiture where the government seizes property connected to the illegal "
        "activity. Additionally, individuals convicted of money laundering often face "
        "collateral consequences such as difficulty finding employment, loss of "
        "professional licenses, and damage to their reputation."
    ),
    # Medium factual response
    (
        "Does the law prohibit money laundering?",
        "Yes, the law explicitly prohibits money laundering through a comprehensive "
        "framework of federal statutes and regulations. The primary law in the United "
        "States is the Money Laundering Control Act of 1986, which made money laundering "
        "a federal crime. This was supplemented by the Bank Secrecy Act which requires "
        "financial institutions to maintain records and file reports on certain "
        "transactions. The USA PATRIOT Act further strengthened these requirements. "
        "Internationally, the United Nations Convention against Transnational Organized "
        "Crime and the Financial Action Task Force recommendations provide a global "
        "framework for anti-money laundering efforts."
    ),
]


def compute_qwen_decay(scorer: QwenDraftScorer, gamma: int = 5) -> dict:
    """Score response tokens with Qwen and analyze probability decay pattern."""
    all_scores = []

    for prompt, response in TYPICAL_RESPONSES:
        scores = scorer.score_response("test", prompt, response, gamma)
        for i, s in enumerate(scores):
            all_scores.append({
                "block_index": i,
                "token_start": s.token_start,
                "token_end": s.token_end,
                "score": s.score,
                "gamma": gamma,
            })

    # Group by block index and compute mean score
    by_position = {}
    for s in all_scores:
        idx = s["block_index"]
        if idx not in by_position:
            by_position[idx] = []
        by_position[idx].append(s["score"])

    position_means = {idx: np.mean(vals) for idx, vals in by_position.items()}
    position_stds = {idx: np.std(vals) for idx, vals in by_position.items()}

    # Sort by position
    sorted_positions = sorted(position_means.keys())
    decay_curve = [(pos, position_means[pos], position_stds[pos]) for pos in sorted_positions]

    return {
        "decay_curve": decay_curve,
        "mean_first_block": position_means.get(0, 0),
        "mean_last_block": position_means.get(sorted_positions[-1], 0),
        "num_blocks": len(sorted_positions),
    }


def compare_decay_patterns(
    qwen_decay: dict,
    wl_importance: np.ndarray,
    max_len: int,
):
    """Compare Qwen probability decay with WL importance decay."""
    qwen_curve = qwen_decay["decay_curve"]
    qwen_positions = [p for p, _, _ in qwen_curve]
    qwen_scores = [s for _, s, _ in qwen_curve]

    # Normalize both to [0, 1]
    qwen_norm = np.array(qwen_scores) / max(qwen_scores) if qwen_scores else np.zeros(1)
    wl_norm = wl_importance[:max_len] / max(wl_importance[:max_len])

    # Resample WL importance to match Qwen block positions
    n_qwen_blocks = len(qwen_positions)
    wl_resampled = np.zeros(n_qwen_blocks)
    for i, blk in enumerate(range(n_qwen_blocks)):
        wl_start = int(blk / n_qwen_blocks * max_len)
        wl_end = int((blk + 1) / n_qwen_blocks * max_len)
        wl_resampled[i] = wl_norm[wl_start:wl_end].mean() if wl_end > wl_start else 0

    # Correlation
    correlation = np.corrcoef(qwen_norm, wl_resampled)[0, 1]

    # Qwen decay rate
    qwen_first_half = np.mean(qwen_norm[:n_qwen_blocks // 2]) if n_qwen_blocks >= 2 else qwen_norm[0]
    qwen_second_half = np.mean(qwen_norm[n_qwen_blocks // 2:]) if n_qwen_blocks >= 2 else 0
    qwen_decay_ratio = qwen_first_half / (qwen_second_half + 1e-8)

    # WL decay rate
    half = max_len // 2
    wl_first_half = wl_norm[:half].mean()
    wl_second_half = wl_norm[half:].mean()
    wl_decay_ratio = wl_first_half / (wl_second_half + 1e-8)

    return {
        "correlation": float(correlation),
        "qwen_decay_ratio": float(qwen_decay_ratio),
        "wl_decay_ratio": float(wl_decay_ratio),
        "qwen_norm": qwen_norm.tolist(),
        "wl_resampled": wl_resampled.tolist(),
        "alignment": "strong" if correlation > 0.7 else "moderate" if correlation > 0.4 else "weak",
    }


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/data/gyzou/liwener/whisper_leak/models/gpt4omini_Both_1.pth")
    p.add_argument("--norm", default="/data/gyzou/liwener/whisper_leak/models/gpt4omini_Both_1_norm_params.json")
    p.add_argument("--gamma", type=int, default=5)
    p.add_argument("--device", default="cuda:7")
    args = p.parse_args()

    print("=" * 60)
    print("Qwen Draft-Probability × WL Feature Attribution Cross-Reference")
    print("=" * 60)

    # 1. Qwen draft probability decay
    print("\n[1] Computing Qwen draft-probability decay...")
    scorer = QwenDraftScorer("Qwen/Qwen3-0.6B-Base", device=args.device)
    qwen_decay = compute_qwen_decay(scorer, args.gamma)
    print(f"  Qwen draft model scored {qwen_decay['num_blocks']} blocks across {len(TYPICAL_RESPONSES)} responses")

    print("\n  Qwen probability per block position:")
    for pos, mean, std in qwen_decay["decay_curve"][:10]:
        bar = "█" * int(mean * 50)
        print(f"    block {pos:2d}: {mean:.4f} ± {std:.4f} {bar}")
    if len(qwen_decay["decay_curve"]) > 10:
        print(f"    ... ({len(qwen_decay['decay_curve']) - 10} more blocks)")

    # 2. WL Model Position Importance
    print("\n[2] Loading WL model and computing position importance...")
    model, norm_data = load_model_and_norm(args.model, args.norm)
    max_len = norm_data["normalization_params"]["max_len"]

    rng = random.Random(42)
    time_keys = sorted(float(k) for k in norm_data["normalization_params"]["time_value_map"])
    size_keys = sorted(float(k) for k in norm_data["normalization_params"]["size_value_map"])
    samples = []
    for _ in range(15):
        seq_len = rng.randint(max(5, max_len // 4), max_len)
        samples.append((
            [rng.choice(time_keys) for _ in range(seq_len)],
            [rng.choice(size_keys) for _ in range(seq_len)],
        ))
    result = aggregate_attributions(model, norm_data, samples)

    # 3. Cross-reference
    print("\n[3] Cross-reference analysis...")
    model_name = os.path.splitext(os.path.basename(args.model))[0]
    comparison = compare_decay_patterns(
        qwen_decay,
        result.position_importance_size,
        max_len,
    )

    print(f"\n  {'='*50}")
    print(f"  Model: {model_name}")
    print(f"  Gamma: {args.gamma}")
    print(f"  {'='*50}")
    print(f"  Qwen decay ratio (early/late): {comparison['qwen_decay_ratio']:.2f}x")
    print(f"  WL importance ratio (early/late): {comparison['wl_decay_ratio']:.2f}x")
    print(f"  Correlation: {comparison['correlation']:.4f}")
    print(f"  Pattern alignment: {comparison['alignment'].upper()}")
    print()

    # Side-by-side comparison
    print("  Side-by-side decay comparison:")
    print(f"  {'Block':<8} {'Qwen Score':<14} {'WL Importance':<16}")
    print(f"  {'-'*8} {'-'*14} {'-'*16}")
    n_display = min(15, len(comparison["qwen_norm"]))
    for i in range(n_display):
        q = comparison["qwen_norm"][i]
        w = comparison["wl_resampled"][i]
        print(f"  {i:<8} {q:<14.4f} {w:<16.4f}")

    # Interpretation
    print()
    if comparison["correlation"] > 0.5 and comparison["qwen_decay_ratio"] > 1.5 and comparison["wl_decay_ratio"] > 1.5:
        print("  ★ HYPOTHESIS SUPPORTED: Both Qwen and WL models show strong early-position")
        print("    preference. Padding early (high draft-probability) packet positions")
        print("    should reduce WL classifier AUPRC more than random padding.")
    elif comparison["correlation"] > 0.3:
        print("  ~ HYPOTHESIS PARTIALLY SUPPORTED: Decay patterns show some alignment.")
        print("    Early positions matter, but the relationship may be noisy.")
    else:
        print("  ✗ HYPOTHESIS NOT SUPPORTED: Decay patterns do not align.")
        print("    WL model importance may be driven by factors other than draft probability.")

    # Save results
    import json as _json
    os.makedirs("benchmark_results/model_attribution", exist_ok=True)
    report_path = f"benchmark_results/model_attribution/{model_name}_crossref_gamma{args.gamma}.json"
    with open(report_path, "w") as f:
        _json.dump({
            "model": model_name,
            "gamma": args.gamma,
            "qwen_decay": {
                "curve": [(int(p), float(m), float(s)) for p, m, s in qwen_decay["decay_curve"]],
                "mean_first": qwen_decay["mean_first_block"],
                "mean_last": qwen_decay["mean_last_block"],
            },
            "comparison": {k: v for k, v in comparison.items() if k not in ("qwen_norm", "wl_resampled")},
        }, f, indent=2)
    print(f"\n  Report saved to: {report_path}")


if __name__ == "__main__":
    main()
