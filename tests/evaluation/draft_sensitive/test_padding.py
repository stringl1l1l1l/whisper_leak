import unittest

from evaluation.draft_sensitive.padding import (
    apply_size_padding,
    choose_control_indices,
    pad_to_bucket,
)


class PaddingTest(unittest.TestCase):
    def test_pad_to_bucket_only_increases_size(self):
        self.assertEqual(pad_to_bucket(1, 128), 128)
        self.assertEqual(pad_to_bucket(128, 128), 128)
        self.assertEqual(pad_to_bucket(129, 128), 256)

    def test_apply_size_padding_returns_overhead(self):
        result = apply_size_padding([1, 128, 129], selected_indices=[0, 2], bucket=128)

        self.assertEqual(result.original_lengths, (1, 128, 129))
        self.assertEqual(result.padded_lengths, (128, 128, 256))
        self.assertEqual(result.padded_indices, (0, 2))
        self.assertAlmostEqual(
            result.bandwidth_overhead,
            (128 - 1 + 256 - 129) / (1 + 128 + 129),
        )

    def test_choose_control_indices_is_deterministic(self):
        chosen_once = choose_control_indices(candidate_indices=[0, 1, 2, 3, 4], count=3, seed=42)
        chosen_twice = choose_control_indices(candidate_indices=[0, 1, 2, 3, 4], count=3, seed=42)

        self.assertEqual(chosen_once, chosen_twice)
        self.assertEqual(len(chosen_once), 3)

    def test_choose_control_indices_uses_all_when_candidates_are_sparse(self):
        chosen = choose_control_indices(candidate_indices=[2], count=3, seed=42)

        self.assertEqual(chosen, [2])


if __name__ == "__main__":
    unittest.main()
