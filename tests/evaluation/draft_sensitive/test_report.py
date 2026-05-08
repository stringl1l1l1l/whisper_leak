import unittest

from evaluation.draft_sensitive.report import render_markdown_report


class ReportTest(unittest.TestCase):
    def test_renders_setup_and_main_results(self):
        rows = [
            {
                "Attack Method": "LightGBM",
                "Feature Mode": "Both",
                "Chatbot": "gpt4omini",
                "Gamma": 5,
                "p": 0.7,
                "Baseline AUPRC": 0.81234,
                "Sensitive AUPRC": 0.51234,
                "Non-Sensitive AUPRC": 0.70234,
                "Random AUPRC": 0.74234,
                "Sensitive Drop": 0.3,
                "Non-Sensitive Drop": 0.11,
                "Random Drop": 0.07,
                "Sensitive Bandwidth Overhead": 0.04321,
                "Non-Sensitive Bandwidth Overhead": 0.01234,
                "Random Bandwidth Overhead": 0.02345,
            }
        ]

        report = render_markdown_report(rows=rows, coverage_rows=[])

        self.assertIn("# Draft-Probability Sensitive Sequence Experiment Report", report)
        self.assertIn("| Attack Method | Feature Mode | Chatbot | Gamma | p |", report)
        self.assertIn("| LightGBM | Both | gpt4omini | 5 | 0.7000 |", report)
        self.assertIn("Qwen/Qwen3-0.6B-Base", report)
        self.assertIn("| Seed | 42 |", report)
        self.assertIn("Sensitive Bandwidth Overhead", report)

    def test_renders_sensitive_region_coverage_rows(self):
        coverage_rows = [
            {
                "Chatbot": "claude3haiku",
                "Gamma": 6,
                "p": 0.9,
                "Sensitive Token Coverage": 0.45678,
                "Sensitive Packet Coverage": 0.56789,
                "Mean Block Score": 0.67891,
                "Num Sensitive Blocks": 12,
            }
        ]

        report = render_markdown_report(rows=[], coverage_rows=coverage_rows)

        self.assertIn("## Sensitive Region Coverage", report)
        self.assertIn("| Chatbot | Gamma | p | Sensitive Token Coverage |", report)
        self.assertIn("| claude3haiku | 6 | 0.9000 | 0.4568 | 0.5679 | 0.6789 | 12 |", report)

    def test_renders_multiple_methods_and_feature_modes(self):
        rows = [
            {
                "Attack Method": "LightGBM",
                "Feature Mode": "Both",
                "Chatbot": "gpt4omini",
                "Gamma": 5,
                "p": 0.7,
                "Baseline AUPRC": 0.81,
                "Sensitive AUPRC": 0.51,
            },
            {
                "Attack Method": "kNN",
                "Feature Mode": "Data Size Only",
                "Chatbot": "claude3haiku",
                "Gamma": 6,
                "p": 0.9,
                "Baseline AUPRC": 0.72,
                "Sensitive AUPRC": 0.62,
            },
        ]

        report = render_markdown_report(rows=rows, coverage_rows=[])

        self.assertIn("| LightGBM | Both | gpt4omini | 5 | 0.7000 |", report)
        self.assertIn("| kNN | Data Size Only | claude3haiku | 6 | 0.9000 |", report)
        self.assertIn("| Attack Methods | LightGBM, kNN |", report)
        self.assertIn("| Feature Modes | Both, Data Size Only |", report)

    def test_missing_optional_cells_render_empty(self):
        rows = [
            {
                "Attack Method": "kNN",
                "Feature Mode": "Data Size Only",
                "Chatbot": "gpt4omini",
                "Gamma": 8,
                "p": 0.5,
                "Baseline AUPRC": None,
            }
        ]

        report = render_markdown_report(rows=rows, coverage_rows=[])

        self.assertIn("| kNN | Data Size Only | gpt4omini | 8 | 0.5000 |  |", report)

    def test_renders_actual_setup_and_secondary_metrics(self):
        rows = [
            {
                "Attack Method": "LSTM",
                "Feature Mode": "Time Only",
                "Chatbot": "gpt4omini",
                "Gamma": 8,
                "p": 0.9,
                "Baseline AUPRC": 0.8,
                "Sensitive AUPRC": 0.7,
                "Baseline AUC": 0.81,
                "Sensitive AUC": 0.71,
                "Baseline Accuracy": 0.82,
                "Sensitive Accuracy": 0.72,
            }
        ]

        report = render_markdown_report(
            rows=rows,
            coverage_rows=[],
            setup={
                "Draft Model": "local/qwen",
                "Gamma": "8",
                "p Thresholds": "0.9",
                "Seed": 7,
                "Padding Bucket": "64B",
            },
        )

        self.assertIn("| Draft Model | local/qwen |", report)
        self.assertIn("| Gamma | 8 |", report)
        self.assertIn("| p Thresholds | 0.9 |", report)
        self.assertIn("| Seed | 7 |", report)
        self.assertIn("| Padding Bucket | 64B |", report)
        self.assertIn("## Secondary Attack Metrics", report)
        self.assertIn("| LSTM | Time Only | gpt4omini | 8 | 0.9000 | 0.8100 | 0.7100 |", report)


if __name__ == "__main__":
    unittest.main()
