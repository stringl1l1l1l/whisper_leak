import math
from typing import Iterable, List, Sequence, Tuple


def build_chunk_offsets(response_tokens: Sequence[str]) -> List[Tuple[int, int]]:
    offsets: List[Tuple[int, int]] = []
    cursor = 0
    for token in response_tokens:
        token_text = str(token)
        next_cursor = cursor + len(token_text)
        offsets.append((cursor, next_cursor))
        cursor = next_cursor
    return offsets


def spans_overlap(start_a: int, end_a: int, start_b: int, end_b: int) -> bool:
    return start_a < end_b and start_b < end_a


def map_char_span_to_chunk_indices(
    char_start: int,
    char_end: int,
    chunk_offsets: Sequence[Tuple[int, int]],
) -> List[int]:
    if char_end < char_start:
        raise ValueError("char_end must be greater than or equal to char_start")
    if char_start == char_end:
        char_end += 1

    return [
        index
        for index, (chunk_start, chunk_end) in enumerate(chunk_offsets)
        if spans_overlap(char_start, char_end, chunk_start, chunk_end)
    ]


def map_chunk_indices_to_packet_indices(
    chunk_indices: Iterable[int],
    chunk_count: int,
    packet_count: int,
    expansion: int = 1,
) -> List[int]:
    selected_chunks = sorted(set(int(index) for index in chunk_indices))
    if expansion < 0:
        raise ValueError("expansion must be non-negative")
    if not selected_chunks or packet_count <= 0 or chunk_count <= 0:
        return []
    if any(index < 0 or index >= chunk_count for index in selected_chunks):
        raise ValueError("chunk index out of range")

    packet_indices = set()
    if chunk_count == packet_count:
        for chunk_index in selected_chunks:
            packet_indices.add(chunk_index)
    else:
        for chunk_index in selected_chunks:
            start = math.floor((chunk_index / chunk_count) * packet_count)
            end = math.ceil(((chunk_index + 1) / chunk_count) * packet_count)
            for packet_index in range(start, max(start + 1, end)):
                packet_indices.add(packet_index)

    expanded = set()
    for packet_index in packet_indices:
        for candidate in range(packet_index - expansion, packet_index + expansion + 1):
            if 0 <= candidate < packet_count:
                expanded.add(candidate)

    return sorted(expanded)
