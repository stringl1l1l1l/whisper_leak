from dataclasses import dataclass
from typing import List, Sequence, Tuple


GAMMA_VALUES = (5, 6, 7, 8)
PROBABILITY_THRESHOLDS = (0.5, 0.7, 0.9)
DEFAULT_DRAFT_MODEL = "Qwen/Qwen3-0.6B-Base"
DEFAULT_PADDING_BUCKET = 128
DEFAULT_SEED = 42


@dataclass(frozen=True)
class TokenBlockScore:
    sample_id: str
    gamma: int
    token_start: int
    token_end: int
    char_start: int
    char_end: int
    score: float
    token_probabilities: Tuple[float, ...]


@dataclass(frozen=True)
class PacketMask:
    sample_id: str
    gamma: int
    threshold: float
    condition: str
    packet_indices: Tuple[int, ...]


@dataclass(frozen=True)
class PaddingResult:
    original_lengths: List[int]
    padded_lengths: List[int]
    padded_indices: Tuple[int, ...]
    bandwidth_overhead: float
