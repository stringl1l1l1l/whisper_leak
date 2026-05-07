import math
import random
from typing import Iterable, List, Sequence

from evaluation.draft_sensitive.types import PaddingResult


def pad_to_bucket(size: int, bucket: int) -> int:
    if bucket <= 0:
        raise ValueError("bucket must be positive")
    if size < 0:
        raise ValueError("size must be non-negative")
    if size == 0:
        return 0
    return int(math.ceil(size / bucket) * bucket)


def apply_size_padding(
    data_lengths: Sequence[int],
    selected_indices: Iterable[int],
    bucket: int,
) -> PaddingResult:
    original_lengths = [int(value) for value in data_lengths]
    padded_lengths = list(original_lengths)
    valid_indices = sorted({int(index) for index in selected_indices if 0 <= int(index) < len(padded_lengths)})

    for index in valid_indices:
        padded_lengths[index] = pad_to_bucket(padded_lengths[index], bucket)

    original_total = sum(original_lengths)
    padded_total = sum(padded_lengths)
    overhead = 0.0 if original_total <= 0 else (padded_total - original_total) / original_total

    return PaddingResult(
        original_lengths=tuple(original_lengths),
        padded_lengths=tuple(padded_lengths),
        padded_indices=tuple(valid_indices),
        bandwidth_overhead=overhead,
    )


def choose_control_indices(candidate_indices: Sequence[int], count: int, seed: int) -> List[int]:
    unique_candidates = sorted({int(index) for index in candidate_indices})
    if count <= 0 or not unique_candidates:
        return []
    if len(unique_candidates) <= count:
        return unique_candidates

    rng = random.Random(seed)
    return sorted(rng.sample(unique_candidates, count))
