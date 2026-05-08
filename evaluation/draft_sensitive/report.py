from typing import Any, Iterable, Mapping, Optional, Sequence

from evaluation.draft_sensitive.types import (
    DEFAULT_DRAFT_MODEL,
    DEFAULT_PADDING_BUCKET,
    DEFAULT_SEED,
    GAMMA_VALUES,
    PROBABILITY_THRESHOLDS,
)


MAIN_COLUMNS = [
    "Attack Method",
    "Feature Mode",
    "Chatbot",
    "Gamma",
    "p",
    "Baseline AUPRC",
    "Sensitive AUPRC",
    "Non-Sensitive AUPRC",
    "Random AUPRC",
    "Sensitive Drop",
    "Non-Sensitive Drop",
    "Random Drop",
    "Sensitive Bandwidth Overhead",
    "Non-Sensitive Bandwidth Overhead",
    "Random Bandwidth Overhead",
]

SECONDARY_COLUMNS = [
    "Attack Method",
    "Feature Mode",
    "Chatbot",
    "Gamma",
    "p",
    "Baseline AUC",
    "Sensitive AUC",
    "Non-Sensitive AUC",
    "Random AUC",
    "Baseline Accuracy",
    "Sensitive Accuracy",
    "Non-Sensitive Accuracy",
    "Random Accuracy",
    "Baseline F1 Score",
    "Sensitive F1 Score",
    "Non-Sensitive F1 Score",
    "Random F1 Score",
    "Baseline Precision",
    "Sensitive Precision",
    "Non-Sensitive Precision",
    "Random Precision",
    "Baseline Recall",
    "Sensitive Recall",
    "Non-Sensitive Recall",
    "Random Recall",
]

COVERAGE_COLUMNS = [
    "Chatbot",
    "Gamma",
    "p",
    "Sensitive Token Coverage",
    "Sensitive Packet Coverage",
    "Mean Block Score",
    "Num Sensitive Blocks",
]


def _format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _render_table(columns: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> str:
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]

    for row in rows:
        values = [_format_value(row.get(column)) for column in columns]
        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)


def render_markdown_report(
    rows: Sequence[Mapping[str, Any]],
    coverage_rows: Sequence[Mapping[str, Any]],
    setup: Optional[Mapping[str, Any]] = None,
) -> str:
    setup = setup or {}
    setup_rows = [
        {"Setting": "Draft Model", "Value": setup.get("Draft Model", DEFAULT_DRAFT_MODEL)},
        {
            "Setting": "Gamma",
            "Value": setup.get("Gamma", ", ".join(str(value) for value in GAMMA_VALUES)),
        },
        {
            "Setting": "p Thresholds",
            "Value": setup.get(
                "p Thresholds",
                ", ".join(str(value) for value in PROBABILITY_THRESHOLDS),
            ),
        },
        {"Setting": "Seed", "Value": setup.get("Seed", DEFAULT_SEED)},
        {
            "Setting": "Padding Bucket",
            "Value": setup.get("Padding Bucket", f"{DEFAULT_PADDING_BUCKET}B"),
        },
        {"Setting": "Perturbation", "Value": "Size padding only"},
        {"Setting": "Timing Modified", "Value": "No"},
        {"Setting": "Primary Metric", "Value": "AUPRC"},
    ]

    methods_rows = [
        {"Coverage": "Attack Methods", "Values": _join_unique(rows, "Attack Method")},
        {"Coverage": "Feature Modes", "Values": _join_unique(rows, "Feature Mode")},
        {"Coverage": "Chatbots / Datasets", "Values": _join_unique(rows, "Chatbot")},
    ]

    return "\n\n".join(
        [
            "# Draft-Probability Sensitive Sequence Experiment Report",
            "## Experiment Setup\n\n" + _render_table(["Setting", "Value"], setup_rows),
            "## Methods Covered\n\n" + _render_table(["Coverage", "Values"], methods_rows),
            "## Main Results By Method\n\n" + _render_table(MAIN_COLUMNS, rows),
            "## Secondary Attack Metrics\n\n" + _render_table(SECONDARY_COLUMNS, rows),
            "## Sensitive Region Coverage\n\n" + _render_table(COVERAGE_COLUMNS, coverage_rows),
            (
                "## Interpretation\n\n"
                "Sensitive padding supports the hypothesis when it reduces AUPRC more than "
                "random and non-sensitive padding across multiple WL attack methods and "
                "feature modes under comparable bandwidth overhead."
            ),
        ]
    )


def _join_unique(rows: Iterable[Mapping[str, Any]], key: str) -> str:
    seen = []
    for row in rows:
        value = row.get(key)
        if value is None:
            continue
        formatted = _format_value(value)
        if formatted and formatted not in seen:
            seen.append(formatted)
    return ", ".join(seen)
