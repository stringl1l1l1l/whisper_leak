import math
import unittest

import torch

from evaluation.draft_sensitive.scoring import (
    QwenDraftScorer,
    block_geometric_mean,
    build_threshold_mask,
    make_blocks,
)
from evaluation.draft_sensitive.scoring import score_response_from_token_probabilities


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


class ResponseScoringTest(unittest.TestCase):
    def test_score_response_from_token_probabilities_keeps_offsets(self):
        token_probabilities = [0.81, 0.64, 0.25]
        offsets = [(0, 1), (1, 2), (2, 3)]

        scores = score_response_from_token_probabilities(
            sample_id="sample-1",
            gamma=2,
            token_probabilities=token_probabilities,
            response_offsets=offsets,
        )

        self.assertEqual(len(scores), 2)
        self.assertEqual(scores[0].token_start, 0)
        self.assertEqual(scores[0].token_end, 2)
        self.assertEqual(scores[0].char_start, 0)
        self.assertEqual(scores[0].char_end, 2)
        self.assertAlmostEqual(scores[0].score, math.sqrt(0.81 * 0.64), places=12)
        self.assertEqual(scores[1].token_start, 2)
        self.assertEqual(scores[1].token_end, 3)
        self.assertEqual(scores[1].char_start, 2)
        self.assertEqual(scores[1].char_end, 3)
        self.assertEqual(scores[1].token_probabilities, (0.25,))


class DummyDraftModel:
    def __init__(self):
        self.input_lengths = []

    def __call__(self, input_tensor):
        self.input_lengths.append(input_tensor.shape[-1])
        sequence_length = input_tensor.shape[-1]
        position_weights = torch.arange(sequence_length, dtype=torch.float).view(1, sequence_length, 1)
        token_ids = torch.arange(10, dtype=torch.float).view(1, 1, 10)
        logits = position_weights * token_ids
        return type("DummyOutput", (), {"logits": logits})()


class QwenDraftScorerTest(unittest.TestCase):
    def test_teacher_forced_probabilities_bound_context_window(self):
        scorer = object.__new__(QwenDraftScorer)
        scorer.device = "cpu"
        scorer.max_context_tokens = 3
        scorer.model = DummyDraftModel()

        probabilities = scorer._teacher_forced_response_probabilities(
            prompt_ids=[1, 2, 3],
            response_ids=[4, 5, 6],
        )

        self.assertEqual(len(probabilities), 3)
        self.assertTrue(scorer.model.input_lengths)
        self.assertLessEqual(max(scorer.model.input_lengths), scorer.max_context_tokens)
        expected_distribution = torch.softmax(torch.arange(10, dtype=torch.float), dim=-1)
        expected_probabilities = [float(expected_distribution[token_id]) for token_id in (4, 5, 6)]
        for actual, expected in zip(probabilities, expected_probabilities):
            self.assertAlmostEqual(actual, expected, places=12)

    def test_teacher_forced_probabilities_reject_too_small_context_window(self):
        scorer = object.__new__(QwenDraftScorer)
        scorer.device = "cpu"
        scorer.max_context_tokens = 1
        scorer.model = DummyDraftModel()

        with self.assertRaisesRegex(ValueError, "max_context_tokens must be at least 2"):
            scorer._teacher_forced_response_probabilities(
                prompt_ids=[1],
                response_ids=[2],
            )

    def test_teacher_forced_probabilities_reject_empty_prompt_ids(self):
        scorer = object.__new__(QwenDraftScorer)
        scorer.device = "cpu"
        scorer.max_context_tokens = 3
        scorer.model = DummyDraftModel()

        with self.assertRaisesRegex(ValueError, "prompt_ids must not be empty"):
            scorer._teacher_forced_response_probabilities(
                prompt_ids=[],
                response_ids=[2],
            )


if __name__ == "__main__":
    unittest.main()
