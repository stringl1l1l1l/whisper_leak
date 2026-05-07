import unittest

import pandas as pd

from evaluation.draft_sensitive.feature_modes import apply_feature_mode


class FeatureModeTest(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame(
            {
                "prompt": ["a"],
                "target": [1],
                "time_diffs": [[0.1, 0.2, 0.3]],
                "data_lengths": [[10, 20, 30]],
            }
        )

    def test_both_preserves_time_and_size(self):
        result = apply_feature_mode(self.df, "Both")

        self.assertEqual(result["time_diffs"].iloc[0], [0.1, 0.2, 0.3])
        self.assertEqual(result["data_lengths"].iloc[0], [10, 20, 30])

    def test_both_copies_time_and_size_sequences(self):
        result = apply_feature_mode(self.df, "Both")

        result.at[0, "time_diffs"].append(0.4)
        result.at[0, "data_lengths"].append(40)

        self.assertEqual(self.df["time_diffs"].iloc[0], [0.1, 0.2, 0.3])
        self.assertEqual(self.df["data_lengths"].iloc[0], [10, 20, 30])

    def test_data_size_only_zeros_time(self):
        result = apply_feature_mode(self.df, "Data Size Only")

        self.assertEqual(result["time_diffs"].iloc[0], [0.0, 0.0, 0.0])
        self.assertEqual(result["data_lengths"].iloc[0], [10, 20, 30])

    def test_time_only_zeros_size(self):
        result = apply_feature_mode(self.df, "Time Only")

        self.assertEqual(result["time_diffs"].iloc[0], [0.1, 0.2, 0.3])
        self.assertEqual(result["data_lengths"].iloc[0], [0, 0, 0])

    def test_unknown_feature_mode_raises(self):
        with self.assertRaisesRegex(ValueError, "unsupported feature mode"):
            apply_feature_mode(self.df, "Size And Magic")


if __name__ == "__main__":
    unittest.main()
