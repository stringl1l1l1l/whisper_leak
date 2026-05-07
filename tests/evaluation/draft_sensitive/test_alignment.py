import unittest

from evaluation.draft_sensitive.alignment import (
    build_chunk_offsets,
    map_char_span_to_chunk_indices,
    map_chunk_indices_to_packet_indices,
)


class AlignmentTest(unittest.TestCase):
    def test_build_chunk_offsets_uses_cumulative_response_token_lengths(self):
        offsets = build_chunk_offsets(["Hello", " world", "!"])

        self.assertEqual(offsets, [(0, 5), (5, 11), (11, 12)])

    def test_char_span_maps_to_overlapping_chunks(self):
        chunk_offsets = [(0, 5), (5, 11), (11, 12)]

        indices = map_char_span_to_chunk_indices(4, 12, chunk_offsets)

        self.assertEqual(indices, [0, 1, 2])

    def test_direct_chunk_to_packet_mapping_when_lengths_match(self):
        packet_indices = map_chunk_indices_to_packet_indices(
            chunk_indices=[1, 2],
            chunk_count=3,
            packet_count=3,
            expansion=1,
        )

        self.assertEqual(packet_indices, [0, 1, 2])

    def test_proportional_mapping_when_lengths_do_not_match(self):
        packet_indices = map_chunk_indices_to_packet_indices(
            chunk_indices=[2, 3],
            chunk_count=4,
            packet_count=8,
            expansion=0,
        )

        self.assertEqual(packet_indices, [4, 5, 6, 7])

    def test_negative_expansion_is_rejected_before_empty_selection_return(self):
        with self.assertRaisesRegex(ValueError, "expansion must be non-negative"):
            map_chunk_indices_to_packet_indices([], 1, 1, -1)

    def test_negative_chunk_index_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "chunk index out of range"):
            map_chunk_indices_to_packet_indices([-1], 3, 3, expansion=1)

    def test_chunk_index_equal_to_chunk_count_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "chunk index out of range"):
            map_chunk_indices_to_packet_indices([3], 3, 3, expansion=1)


if __name__ == "__main__":
    unittest.main()
