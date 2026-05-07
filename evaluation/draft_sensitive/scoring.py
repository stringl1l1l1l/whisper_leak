import math
from typing import Iterable, List, Sequence, Tuple


def make_blocks(token_count: int, gamma: int) -> List[Tuple[int, int]]:
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    if token_count < 0:
        raise ValueError("token_count must be non-negative")
    return [(start, min(start + gamma, token_count)) for start in range(0, token_count, gamma)]


def block_geometric_mean(probabilities: Sequence[float]) -> float:
    if not probabilities:
        raise ValueError("probabilities must not be empty")

    log_sum = 0.0
    for probability in probabilities:
        if probability <= 0.0 or probability > 1.0:
            raise ValueError(f"probability must be in (0, 1], got {probability}")
        log_sum += math.log(probability)

    return math.exp(log_sum / len(probabilities))


def build_threshold_mask(scores: Iterable[float], threshold: float) -> List[bool]:
    if threshold < 0.0 or threshold > 1.0:
        raise ValueError("threshold must be between 0 and 1")
    return [score >= threshold for score in scores]
