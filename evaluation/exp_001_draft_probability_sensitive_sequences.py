import argparse
import ast
import os
import re
import sys
from typing import Any, Dict, Iterable, List, Sequence

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from evaluation.draft_sensitive.alignment import (
    build_chunk_offsets,
    map_char_span_to_chunk_indices,
    map_chunk_indices_to_packet_indices,
)
from evaluation.draft_sensitive.padding import apply_size_padding, choose_control_indices
from evaluation.draft_sensitive.report import render_markdown_report
from evaluation.draft_sensitive.scoring import QwenDraftScorer
from evaluation.draft_sensitive.types import (
    DEFAULT_DRAFT_MODEL,
    DEFAULT_PADDING_BUCKET,
    DEFAULT_SEED,
    GAMMA_VALUES,
    PROBABILITY_THRESHOLDS,
)


CONDITION_LABELS = {
    "baseline": "Baseline",
    "sensitive_padding": "Sensitive",
    "non_sensitive_padding": "Non-Sensitive",
    "random_padding": "Random",
}
SECONDARY_METRICS = ("AUC", "Accuracy", "F1 Score", "Precision", "Recall")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Draft-probability sensitive sequence experiment runner"
    )
    parser.add_argument("--chatbot", required=True)
    parser.add_argument("--input-folder", default="data/main")
    parser.add_argument("--prompts", default="./prompts/standard/prompts.json")
    parser.add_argument(
        "--output-dir",
        default="benchmark_results/draft_probability_sensitive_sequences",
    )
    parser.add_argument("--draft-model", default=DEFAULT_DRAFT_MODEL)
    parser.add_argument("--methods", nargs="+", default=["LightGBM", "LSTM"])
    parser.add_argument(
        "--feature-modes",
        nargs="+",
        default=["Both", "Data Size Only", "Time Only"],
    )
    parser.add_argument("--gamma", nargs="+", type=int, default=list(GAMMA_VALUES))
    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=list(PROBABILITY_THRESHOLDS),
    )
    parser.add_argument("--padding-bucket", type=int, default=DEFAULT_PADDING_BUCKET)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-samples", type=int, default=0)
    return parser.parse_args()


def _is_present(value: Any) -> bool:
    return value is not None and not pd.isna(value)


def _coerce_list(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return []
        if isinstance(parsed, (list, tuple)):
            return list(parsed)
    return []


def _coerce_int_list(value: Any) -> List[int]:
    return [int(item) for item in _coerce_list(value)]


def _coerce_float_list(value: Any) -> List[float]:
    return [float(item) for item in _coerce_list(value)]


def _normalize_sequence_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy(deep=True)
    if "data_lengths" in result.columns:
        result["data_lengths"] = result["data_lengths"].apply(_coerce_int_list)
    if "time_diffs" in result.columns:
        result["time_diffs"] = result["time_diffs"].apply(_coerce_float_list)
    if "response_tokens" in result.columns:
        result["response_tokens"] = result["response_tokens"].apply(_coerce_list)
    return result


def sample_id_for_row(row_index, row) -> str:
    prompt_hash = row.get("hash")
    trial = row.get("trial")
    left = prompt_hash if _is_present(prompt_hash) else row_index
    right = trial if _is_present(trial) else row_index

    return f"{left}:{right}"


def response_text_for_row(row) -> str:
    response = row.get("response")
    if isinstance(response, str) and response:
        return response

    response_tokens = _coerce_list(row.get("response_tokens"))
    if response_tokens:
        return "".join(str(token) for token in response_tokens)
    return ""


def packet_indices_for_scores(row, scores, threshold: float, sensitive: bool) -> List[int]:
    response_tokens = _coerce_list(row.get("response_tokens"))
    if not response_tokens:
        response_tokens = list(response_text_for_row(row))

    data_lengths = _coerce_int_list(row["data_lengths"])
    packet_count = len(data_lengths)
    chunk_offsets = build_chunk_offsets(response_tokens)
    selected_packets = set()

    for score in scores:
        if (score.score >= threshold) != sensitive:
            continue

        chunk_indices = map_char_span_to_chunk_indices(
            score.char_start,
            score.char_end,
            chunk_offsets,
        )
        packet_indices = map_chunk_indices_to_packet_indices(
            chunk_indices,
            chunk_count=len(chunk_offsets),
            packet_count=packet_count,
            expansion=1,
        )
        selected_packets.update(packet_indices)

    return sorted(selected_packets)


def _exclude_indices(candidate_indices: Sequence[int], excluded_indices: Sequence[int]) -> List[int]:
    excluded = {int(index) for index in excluded_indices}
    return [index for index in sorted({int(value) for value in candidate_indices}) if index not in excluded]


def build_condition_dataframe(
    df: pd.DataFrame,
    packet_masks: Dict[Any, Sequence[int]],
    bucket: int,
) -> pd.DataFrame:
    result = df.copy(deep=True)
    overhead_by_index = {}

    for row_index, row in result.iterrows():
        padding_result = apply_size_padding(
            _coerce_int_list(row["data_lengths"]),
            selected_indices=packet_masks.get(row_index, []),
            bucket=bucket,
        )
        result.at[row_index, "data_lengths"] = list(padding_result.padded_lengths)
        overhead_by_index[row_index] = padding_result.bandwidth_overhead

    result["bandwidth_overhead"] = result.index.map(overhead_by_index)
    return result


def _score_rows(df: pd.DataFrame, scorer: QwenDraftScorer, gamma_values: Iterable[int]):
    scores_by_row_and_gamma = {}
    for row_index, row in df.iterrows():
        prompt = str(row.get("prompt", ""))
        response = response_text_for_row(row)
        sample_id = sample_id_for_row(row_index, row)
        for gamma in gamma_values:
            scores_by_row_and_gamma[(row_index, gamma)] = scorer.score_response(
                sample_id,
                prompt,
                response,
                gamma,
            )
    return scores_by_row_and_gamma


def _coverage_for_threshold(df, scores_by_row_and_gamma, gamma, threshold):
    sensitive_packet_count = 0
    total_packet_count = 0
    sensitive_token_count = 0
    total_token_count = 0
    block_scores = []
    sensitive_block_count = 0

    for row_index, row in df.iterrows():
        scores = scores_by_row_and_gamma[(row_index, gamma)]
        sensitive_packet_count += len(
            packet_indices_for_scores(row, scores, threshold, sensitive=True)
        )
        total_packet_count += len(_coerce_int_list(row["data_lengths"]))

        for score in scores:
            token_count = score.token_end - score.token_start
            total_token_count += token_count
            block_scores.append(score.score)
            if score.score >= threshold:
                sensitive_token_count += token_count
                sensitive_block_count += 1

    return {
        "Sensitive Token Coverage": (
            0.0 if total_token_count == 0 else sensitive_token_count / total_token_count
        ),
        "Sensitive Packet Coverage": (
            0.0 if total_packet_count == 0 else sensitive_packet_count / total_packet_count
        ),
        "Mean Block Score": 0.0 if not block_scores else sum(block_scores) / len(block_scores),
        "Num Sensitive Blocks": sensitive_block_count,
    }


def _mean_bandwidth_overhead(df: pd.DataFrame) -> float:
    if "bandwidth_overhead" not in df.columns:
        return 0.0
    return float(df["bandwidth_overhead"].mean())


def _add_secondary_metrics(result_row: Dict[str, Any], metrics_by_condition: Dict[str, Dict[str, Any]]):
    for condition, label in CONDITION_LABELS.items():
        metrics = metrics_by_condition[condition]
        for metric_name in SECONDARY_METRICS:
            if metric_name in metrics:
                result_row[f"{label} {metric_name}"] = metrics[metric_name]


def _report_setup(args) -> Dict[str, Any]:
    return {
        "Draft Model": args.draft_model,
        "Gamma": ", ".join(str(value) for value in args.gamma),
        "p Thresholds": ", ".join(str(value) for value in args.thresholds),
        "Seed": args.seed,
        "Padding Bucket": f"{args.padding_bucket}B",
    }


def _sanitize_path_component(value: Any) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._=-]+", "_", str(value).strip())
    sanitized = sanitized.strip("._-")
    return sanitized or "empty"


def _condition_output_dir(
    output_dir,
    chatbot,
    draft_model,
    seed,
    padding_bucket,
    method,
    feature_mode,
    gamma,
    threshold,
    condition,
):
    return os.path.join(
        output_dir,
        f"chatbot={_sanitize_path_component(chatbot)}",
        f"draft_model={_sanitize_path_component(draft_model)}",
        f"seed={_sanitize_path_component(seed)}",
        f"padding_bucket={_sanitize_path_component(padding_bucket)}",
        _sanitize_path_component(method),
        _sanitize_path_component(feature_mode),
        f"gamma={_sanitize_path_component(gamma)}",
        f"p={_sanitize_path_component(threshold)}",
        _sanitize_path_component(condition),
    )


def main():
    from core.classifiers.utils import load_chatbot_data, set_seed
    from evaluation.draft_sensitive.attack_eval import (
        AttackTrainingConfig,
        evaluate_attack_method,
    )

    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    df = load_chatbot_data(
        args.chatbot,
        args.input_folder,
        args.prompts,
        downsample_rate=1.0,
    )
    df = _normalize_sequence_columns(df)
    if args.max_samples > 0:
        df = df.head(args.max_samples).copy()

    scorer = QwenDraftScorer(args.draft_model)
    scores_by_row_and_gamma = _score_rows(df, scorer, args.gamma)

    result_rows = []
    coverage_rows = []
    config = AttackTrainingConfig(seed=args.seed)

    for gamma in args.gamma:
        for threshold in args.thresholds:
            sensitive_masks = {}
            non_sensitive_masks = {}
            random_masks = {}

            for ordinal, (row_index, row) in enumerate(df.iterrows()):
                scores = scores_by_row_and_gamma[(row_index, gamma)]
                sensitive = packet_indices_for_scores(
                    row,
                    scores,
                    threshold,
                    sensitive=True,
                )
                non_sensitive_candidates = packet_indices_for_scores(
                    row,
                    scores,
                    threshold,
                    sensitive=False,
                )
                non_sensitive_candidates = _exclude_indices(
                    non_sensitive_candidates,
                    sensitive,
                )
                random_candidates = list(range(len(_coerce_int_list(row["data_lengths"]))))
                control_seed = args.seed + ordinal

                sensitive_masks[row_index] = sensitive
                non_sensitive_masks[row_index] = choose_control_indices(
                    non_sensitive_candidates,
                    len(sensitive),
                    control_seed,
                )
                random_masks[row_index] = choose_control_indices(
                    random_candidates,
                    len(sensitive),
                    control_seed,
                )

            condition_frames = {
                "baseline": df.copy(deep=True),
                "sensitive_padding": build_condition_dataframe(
                    df,
                    sensitive_masks,
                    args.padding_bucket,
                ),
                "non_sensitive_padding": build_condition_dataframe(
                    df,
                    non_sensitive_masks,
                    args.padding_bucket,
                ),
                "random_padding": build_condition_dataframe(
                    df,
                    random_masks,
                    args.padding_bucket,
                ),
            }

            for method in args.methods:
                for feature_mode in args.feature_modes:
                    metrics_by_condition = {}
                    for condition, condition_df in condition_frames.items():
                        set_seed(args.seed)
                        metrics_by_condition[condition] = evaluate_attack_method(
                            condition_df,
                            method=method,
                            feature_mode=feature_mode,
                            config=config,
                            output_dir=_condition_output_dir(
                                args.output_dir,
                                args.chatbot,
                                args.draft_model,
                                args.seed,
                                args.padding_bucket,
                                method,
                                feature_mode,
                                gamma,
                                threshold,
                                condition,
                            ),
                        )

                    baseline_auprc = metrics_by_condition["baseline"]["AUPRC"]
                    sensitive_auprc = metrics_by_condition["sensitive_padding"]["AUPRC"]
                    non_sensitive_auprc = metrics_by_condition["non_sensitive_padding"][
                        "AUPRC"
                    ]
                    random_auprc = metrics_by_condition["random_padding"]["AUPRC"]
                    sensitive_overhead = _mean_bandwidth_overhead(
                        condition_frames["sensitive_padding"]
                    )
                    non_sensitive_overhead = _mean_bandwidth_overhead(
                        condition_frames["non_sensitive_padding"]
                    )
                    random_overhead = _mean_bandwidth_overhead(
                        condition_frames["random_padding"]
                    )

                    result_row = {
                        "Attack Method": method,
                        "Feature Mode": feature_mode,
                        "Chatbot": args.chatbot,
                        "Gamma": gamma,
                        "p": threshold,
                        "Baseline AUPRC": baseline_auprc,
                        "Sensitive AUPRC": sensitive_auprc,
                        "Non-Sensitive AUPRC": non_sensitive_auprc,
                        "Random AUPRC": random_auprc,
                        "Sensitive Drop": baseline_auprc - sensitive_auprc,
                        "Non-Sensitive Drop": baseline_auprc - non_sensitive_auprc,
                        "Random Drop": baseline_auprc - random_auprc,
                        "Sensitive Bandwidth Overhead": sensitive_overhead,
                        "Non-Sensitive Bandwidth Overhead": non_sensitive_overhead,
                        "Random Bandwidth Overhead": random_overhead,
                    }
                    _add_secondary_metrics(result_row, metrics_by_condition)
                    result_rows.append(result_row)

            coverage = _coverage_for_threshold(
                df,
                scores_by_row_and_gamma,
                gamma,
                threshold,
            )
            coverage_rows.append(
                {
                    "Chatbot": args.chatbot,
                    "Gamma": gamma,
                    "p": threshold,
                    **coverage,
                }
            )

    pd.DataFrame(result_rows).to_csv(
        os.path.join(args.output_dir, "results.csv"),
        index=False,
    )
    pd.DataFrame(coverage_rows).to_csv(
        os.path.join(args.output_dir, "coverage.csv"),
        index=False,
    )
    with open(os.path.join(args.output_dir, "report.md"), "w", encoding="utf-8") as fp:
        fp.write(render_markdown_report(result_rows, coverage_rows, setup=_report_setup(args)))


if __name__ == "__main__":
    main()
