import unittest

import pandas as pd

from evaluation.exp_001_draft_probability_sensitive_sequences import (
    _exclude_indices,
    _mean_bandwidth_overhead,
    build_condition_dataframe,
)


class RunnerHelpersTest(unittest.TestCase):
    def test_exclude_indices_removes_sensitive_packets_from_controls(self):
        candidates = [0, 1, 2, 2, 3]
        sensitive = [1, 3]

        self.assertEqual(_exclude_indices(candidates, sensitive), [0, 2])

    def test_condition_dataframe_keeps_padded_lengths_as_lists(self):
        df = pd.DataFrame(
            {
                "prompt": ["p"],
                "target": [1],
                "time_diffs": [[0.1, 0.2]],
                "data_lengths": [[1, 129]],
            }
        )

        result = build_condition_dataframe(df, {0: [0, 1]}, bucket=128)

        self.assertEqual(result["data_lengths"].iloc[0], [128, 256])
        self.assertIsInstance(result["data_lengths"].iloc[0], list)
        self.assertAlmostEqual(_mean_bandwidth_overhead(result), (384 - 130) / 130)


if __name__ == "__main__":
    unittest.main()
