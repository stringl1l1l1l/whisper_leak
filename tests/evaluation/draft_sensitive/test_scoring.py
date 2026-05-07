import math
import unittest

from evaluation.draft_sensitive.scoring import (
    block_geometric_mean,
    build_threshold_mask,
    make_blocks,
)


class ScoringHelpersTest(unittest.TestCase):
    def test_block_geometric_mean_uses_log_average(self):
        probs = [0.81, 0.64, 0.25, 0.49]

        score = block_geometric_mean(probs)

        expected = math.exp(sum(math.log(p) for p in probs) / len(probs))
        self.assertAlmostEqual(score, expected, places=12)

    def test_make_blocks_uses_non_overlapping_gamma_blocks(self):
        blocks = make_blocks(token_count=13, gamma=5)

        self.assertEqual(
            blocks,
            [(0, 5), (5, 10), (10, 13)],
        )

    def test_build_threshold_mask_marks_scores_at_or_above_threshold(self):
        scores = [0.49, 0.50, 0.70, 0.89, 0.90]

        mask = build_threshold_mask(scores, threshold=0.70)

        self.assertEqual(mask, [False, False, True, True, True])

    def test_invalid_gamma_raises(self):
        with self.assertRaisesRegex(ValueError, "gamma must be positive"):
            make_blocks(token_count=10, gamma=0)

    def test_empty_probability_list_raises(self):
        with self.assertRaisesRegex(ValueError, "probabilities must not be empty"):
            block_geometric_mean([])


if __name__ == "__main__":
    unittest.main()
