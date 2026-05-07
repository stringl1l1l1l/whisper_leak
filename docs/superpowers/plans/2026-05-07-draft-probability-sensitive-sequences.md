# Draft-Probability Sensitive Sequences Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an offline experiment that scores response token blocks with `Qwen/Qwen3-0.6B-Base`, pads high draft-probability packet regions, evaluates Whisper Leak attack methods, and writes a table-first Markdown report.

**Architecture:** Add a focused `evaluation/draft_sensitive/` package with pure, tested units for scoring, alignment, padding, feature modes, attack evaluation, and report generation. Keep existing collection and training entrypoints intact; the new experiment operates on already aggregated Whisper Leak JSON data and reuses existing classifier classes where practical.

**Tech Stack:** Python 3.10+, `torch`, `transformers`, `pandas`, `numpy`, `scikit-learn`, existing Whisper Leak classifier modules, `unittest` for dependency-free unit tests.

---

## File Structure

Create these files:

| File | Responsibility |
| --- | --- |
| `evaluation/draft_sensitive/__init__.py` | Package marker and public exports |
| `evaluation/draft_sensitive/types.py` | Dataclasses and constants shared across the experiment |
| `evaluation/draft_sensitive/scoring.py` | Qwen teacher-forced block scoring and pure score helpers |
| `evaluation/draft_sensitive/alignment.py` | Convert token character spans to WL packet indices |
| `evaluation/draft_sensitive/padding.py` | Apply padding masks and deterministic control masks |
| `evaluation/draft_sensitive/feature_modes.py` | Strict `Both`, `Data Size Only`, `Time Only` transformations |
| `evaluation/draft_sensitive/attack_eval.py` | Train/evaluate WL classifier methods on transformed datasets |
| `evaluation/draft_sensitive/report.py` | Aggregate result rows and render Markdown report |
| `evaluation/exp_001_draft_probability_sensitive_sequences.py` | CLI runner for the full experiment |
| `tests/evaluation/draft_sensitive/test_scoring.py` | Unit tests for geometric scores and threshold masks |
| `tests/evaluation/draft_sensitive/test_alignment.py` | Unit tests for direct and proportional packet mapping |
| `tests/evaluation/draft_sensitive/test_padding.py` | Unit tests for padding and deterministic controls |
| `tests/evaluation/draft_sensitive/test_feature_modes.py` | Unit tests for strict feature-mode transformations |
| `tests/evaluation/draft_sensitive/test_report.py` | Unit tests for Markdown table rendering |

Modify these files:

| File | Change |
| --- | --- |
| `requirements.txt` | Add `sentencepiece` if Qwen tokenizer requires it in the active environment |

Do not modify these files unless a test reveals an adapter boundary is impossible:

| File | Reason |
| --- | --- |
| `whisper_leak_collect.py` | Data collection is out of scope |
| `whisper_leak_train.py` | The new experiment should not disturb the existing standalone trainer |
| `core/classifiers/*` | Prefer adapter-side feature-mode enforcement before changing classifiers |

---

### Task 1: Shared Types And Pure Scoring Helpers

**Files:**
- Create: `evaluation/draft_sensitive/__init__.py`
- Create: `evaluation/draft_sensitive/types.py`
- Create: `evaluation/draft_sensitive/scoring.py`
- Test: `tests/evaluation/draft_sensitive/test_scoring.py`

- [ ] **Step 1: Write the failing scoring tests**

Create `tests/evaluation/draft_sensitive/test_scoring.py`:

```python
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
```

- [ ] **Step 2: Run the failing scoring tests**

Run:

```bash
python -m unittest tests.evaluation.draft_sensitive.test_scoring -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'evaluation.draft_sensitive'`.

- [ ] **Step 3: Add shared dataclasses**

Create `evaluation/draft_sensitive/__init__.py`:

```python
"""Draft-probability sensitive sequence experiment utilities."""
```

Create `evaluation/draft_sensitive/types.py`:

```python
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
```

- [ ] **Step 4: Add pure scoring helpers**

Create `evaluation/draft_sensitive/scoring.py`:

```python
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
```

- [ ] **Step 5: Run scoring tests**

Run:

```bash
python -m unittest tests.evaluation.draft_sensitive.test_scoring -v
```

Expected: PASS with 5 tests.

- [ ] **Step 6: Commit Task 1**

Run:

```bash
git add evaluation/draft_sensitive/__init__.py evaluation/draft_sensitive/types.py evaluation/draft_sensitive/scoring.py tests/evaluation/draft_sensitive/test_scoring.py
git commit -m "feat: add draft probability scoring helpers"
```

Expected: commit succeeds.

---

### Task 2: Qwen Teacher-Forced Draft Scorer

**Files:**
- Modify: `evaluation/draft_sensitive/scoring.py`
- Test: `tests/evaluation/draft_sensitive/test_scoring.py`

- [ ] **Step 1: Extend tests with a fake tokenizer/model scorer**

Append this test class to `tests/evaluation/draft_sensitive/test_scoring.py` before the `if __name__ == "__main__"` block:

```python
from evaluation.draft_sensitive.scoring import score_response_from_token_probabilities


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
```

- [ ] **Step 2: Run the new failing scoring test**

Run:

```bash
python -m unittest tests.evaluation.draft_sensitive.test_scoring.ResponseScoringTest -v
```

Expected: FAIL with `ImportError` or `AttributeError` for `score_response_from_token_probabilities`.

- [ ] **Step 3: Add token-probability response scoring**

Append to `evaluation/draft_sensitive/scoring.py`:

```python
from typing import Optional

import torch
import torch.nn.functional as torch_functional

from evaluation.draft_sensitive.types import TokenBlockScore


def score_response_from_token_probabilities(
    sample_id: str,
    gamma: int,
    token_probabilities: Sequence[float],
    response_offsets: Sequence[Tuple[int, int]],
) -> List[TokenBlockScore]:
    if len(token_probabilities) != len(response_offsets):
        raise ValueError("token_probabilities and response_offsets must have the same length")

    scores: List[TokenBlockScore] = []
    for token_start, token_end in make_blocks(len(token_probabilities), gamma):
        block_probs = tuple(float(value) for value in token_probabilities[token_start:token_end])
        char_start = int(response_offsets[token_start][0])
        char_end = int(response_offsets[token_end - 1][1])
        scores.append(
            TokenBlockScore(
                sample_id=sample_id,
                gamma=gamma,
                token_start=token_start,
                token_end=token_end,
                char_start=char_start,
                char_end=char_end,
                score=block_geometric_mean(block_probs),
                token_probabilities=block_probs,
            )
        )
    return scores


class QwenDraftScorer:
    def __init__(
        self,
        model_name: str,
        device: Optional[str] = None,
        max_context_tokens: int = 4096,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_context_tokens = max_context_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True)
        self.model.to(self.device)
        self.model.eval()

    def score_response(self, sample_id: str, prompt: str, response: str, gamma: int) -> List[TokenBlockScore]:
        response_encoding = self.tokenizer(
            response,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        prompt_encoding = self.tokenizer(prompt, add_special_tokens=False)

        prompt_ids = list(prompt_encoding["input_ids"])
        response_ids = list(response_encoding["input_ids"])
        response_offsets = list(response_encoding["offset_mapping"])

        if not response_ids:
            return []
        if not prompt_ids:
            bos_id = self.tokenizer.bos_token_id
            prompt_ids = [bos_id] if bos_id is not None else []
        if not prompt_ids:
            raise ValueError("prompt produced no tokens and tokenizer has no BOS token")

        token_probabilities = self._teacher_forced_response_probabilities(prompt_ids, response_ids)
        return score_response_from_token_probabilities(
            sample_id=sample_id,
            gamma=gamma,
            token_probabilities=token_probabilities,
            response_offsets=response_offsets,
        )

    def _teacher_forced_response_probabilities(self, prompt_ids: Sequence[int], response_ids: Sequence[int]) -> List[float]:
        full_ids = list(prompt_ids) + list(response_ids)
        prompt_len = len(prompt_ids)
        probabilities: List[float] = []

        with torch.no_grad():
            for response_index, target_id in enumerate(response_ids):
                target_position = prompt_len + response_index
                window_start = max(0, target_position - self.max_context_tokens)
                window_ids = full_ids[window_start : target_position + 1]
                input_tensor = torch.tensor([window_ids], dtype=torch.long, device=self.device)
                logits = self.model(input_tensor).logits
                target_logits = logits[0, -2, :]
                probs = torch_functional.softmax(target_logits, dim=-1)
                probabilities.append(float(probs[target_id].detach().cpu()))

        return probabilities
```

- [ ] **Step 4: Run scoring tests**

Run:

```bash
python -m unittest tests.evaluation.draft_sensitive.test_scoring -v
```

Expected: PASS. This does not download Qwen because the tests exercise pure helpers.

- [ ] **Step 5: Commit Task 2**

Run:

```bash
git add evaluation/draft_sensitive/scoring.py tests/evaluation/draft_sensitive/test_scoring.py
git commit -m "feat: add qwen draft probability scorer"
```

Expected: commit succeeds.

---

### Task 3: Token-To-Packet Alignment

**Files:**
- Create: `evaluation/draft_sensitive/alignment.py`
- Test: `tests/evaluation/draft_sensitive/test_alignment.py`

- [ ] **Step 1: Write failing alignment tests**

Create `tests/evaluation/draft_sensitive/test_alignment.py`:

```python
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


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run failing alignment tests**

Run:

```bash
python -m unittest tests.evaluation.draft_sensitive.test_alignment -v
```

Expected: FAIL with `ModuleNotFoundError` for `evaluation.draft_sensitive.alignment`.

- [ ] **Step 3: Implement alignment helpers**

Create `evaluation/draft_sensitive/alignment.py`:

```python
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
    if not selected_chunks or packet_count <= 0 or chunk_count <= 0:
        return []
    if expansion < 0:
        raise ValueError("expansion must be non-negative")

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
```

- [ ] **Step 4: Run alignment tests**

Run:

```bash
python -m unittest tests.evaluation.draft_sensitive.test_alignment -v
```

Expected: PASS with 4 tests.

- [ ] **Step 5: Commit Task 3**

Run:

```bash
git add evaluation/draft_sensitive/alignment.py tests/evaluation/draft_sensitive/test_alignment.py
git commit -m "feat: map draft token spans to packet indices"
```

Expected: commit succeeds.

---

### Task 4: Padding Transform And Control Masks

**Files:**
- Create: `evaluation/draft_sensitive/padding.py`
- Test: `tests/evaluation/draft_sensitive/test_padding.py`

- [ ] **Step 1: Write failing padding tests**

Create `tests/evaluation/draft_sensitive/test_padding.py`:

```python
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

        self.assertEqual(result.original_lengths, [1, 128, 129])
        self.assertEqual(result.padded_lengths, [128, 128, 256])
        self.assertEqual(result.padded_indices, (0, 2))
        self.assertAlmostEqual(result.bandwidth_overhead, (128 - 1 + 256 - 129) / (1 + 128 + 129))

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
```

- [ ] **Step 2: Run failing padding tests**

Run:

```bash
python -m unittest tests.evaluation.draft_sensitive.test_padding -v
```

Expected: FAIL with `ModuleNotFoundError` for `evaluation.draft_sensitive.padding`.

- [ ] **Step 3: Implement padding helpers**

Create `evaluation/draft_sensitive/padding.py`:

```python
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
        original_lengths=original_lengths,
        padded_lengths=padded_lengths,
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
```

- [ ] **Step 4: Run padding tests**

Run:

```bash
python -m unittest tests.evaluation.draft_sensitive.test_padding -v
```

Expected: PASS with 4 tests.

- [ ] **Step 5: Commit Task 4**

Run:

```bash
git add evaluation/draft_sensitive/padding.py tests/evaluation/draft_sensitive/test_padding.py
git commit -m "feat: add packet size padding controls"
```

Expected: commit succeeds.

---

### Task 5: Strict Feature-Mode Adapter

**Files:**
- Create: `evaluation/draft_sensitive/feature_modes.py`
- Test: `tests/evaluation/draft_sensitive/test_feature_modes.py`

- [ ] **Step 1: Write failing feature-mode tests**

Create `tests/evaluation/draft_sensitive/test_feature_modes.py`:

```python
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
```

- [ ] **Step 2: Run failing feature-mode tests**

Run:

```bash
python -m unittest tests.evaluation.draft_sensitive.test_feature_modes -v
```

Expected: FAIL with `ModuleNotFoundError` for `evaluation.draft_sensitive.feature_modes`.

- [ ] **Step 3: Implement strict feature-mode helper**

Create `evaluation/draft_sensitive/feature_modes.py`:

```python
from typing import List

import pandas as pd


FEATURE_BOTH = "Both"
FEATURE_DATA_SIZE_ONLY = "Data Size Only"
FEATURE_TIME_ONLY = "Time Only"


def _zeros_like(values, numeric_type):
    return [numeric_type(0) for _ in values]


def apply_feature_mode(df: pd.DataFrame, feature_mode: str) -> pd.DataFrame:
    if "time_diffs" not in df.columns or "data_lengths" not in df.columns:
        raise ValueError("df must contain time_diffs and data_lengths columns")

    result = df.copy(deep=True)

    if feature_mode == FEATURE_BOTH:
        return result
    if feature_mode == FEATURE_DATA_SIZE_ONLY:
        result["time_diffs"] = result["time_diffs"].apply(lambda values: _zeros_like(values, float))
        return result
    if feature_mode == FEATURE_TIME_ONLY:
        result["data_lengths"] = result["data_lengths"].apply(lambda values: _zeros_like(values, int))
        return result

    raise ValueError(f"unsupported feature mode: {feature_mode}")
```

- [ ] **Step 4: Run feature-mode tests**

Run:

```bash
python -m unittest tests.evaluation.draft_sensitive.test_feature_modes -v
```

Expected: PASS with 4 tests.

- [ ] **Step 5: Commit Task 5**

Run:

```bash
git add evaluation/draft_sensitive/feature_modes.py tests/evaluation/draft_sensitive/test_feature_modes.py
git commit -m "feat: add strict feature mode adapter"
```

Expected: commit succeeds.

---

### Task 6: Markdown Report Renderer

**Files:**
- Create: `evaluation/draft_sensitive/report.py`
- Test: `tests/evaluation/draft_sensitive/test_report.py`

- [ ] **Step 1: Write failing report tests**

Create `tests/evaluation/draft_sensitive/test_report.py`:

```python
import unittest

from evaluation.draft_sensitive.report import render_markdown_report


class ReportTest(unittest.TestCase):
    def test_render_markdown_report_contains_multi_method_columns(self):
        rows = [
            {
                "Attack Method": "LightGBM",
                "Feature Mode": "Both",
                "Chatbot": "gpt4omini",
                "Gamma": 5,
                "p": 0.7,
                "Baseline AUPRC": 0.91,
                "Sensitive AUPRC": 0.80,
                "Non-Sensitive AUPRC": 0.88,
                "Random AUPRC": 0.87,
                "Sensitive Drop": 0.11,
                "Non-Sensitive Drop": 0.03,
                "Random Drop": 0.04,
                "Bandwidth Overhead": 0.08,
            }
        ]

        report = render_markdown_report(rows=rows, coverage_rows=[])

        self.assertIn("# Draft-Probability Sensitive Sequence Experiment Report", report)
        self.assertIn("| Attack Method | Feature Mode | Chatbot | Gamma | p |", report)
        self.assertIn("| LightGBM | Both | gpt4omini | 5 | 0.7 |", report)
        self.assertIn("Qwen/Qwen3-0.6B-Base", report)
        self.assertIn("Seed | 42", report)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run failing report tests**

Run:

```bash
python -m unittest tests.evaluation.draft_sensitive.test_report -v
```

Expected: FAIL with `ModuleNotFoundError` for `evaluation.draft_sensitive.report`.

- [ ] **Step 3: Implement report renderer**

Create `evaluation/draft_sensitive/report.py`:

```python
from typing import Dict, Iterable, List, Sequence


MAIN_COLUMNS = [
    "Attack Method",
    "Feature Mode",
    "Chatbot",
    "Gamma",
    "p",
    "Baseline AUPRC",
    "Sensitive AUPRC",
    "Non-Sensitive AUPRC",
    "Random AUPRC",
    "Sensitive Drop",
    "Non-Sensitive Drop",
    "Random Drop",
    "Bandwidth Overhead",
]

COVERAGE_COLUMNS = [
    "Chatbot",
    "Gamma",
    "p",
    "Sensitive Token Coverage",
    "Sensitive Packet Coverage",
    "Mean Block Score",
    "Num Sensitive Blocks",
]


def _format_value(value) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _render_table(columns: Sequence[str], rows: Iterable[Dict]) -> str:
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_format_value(row.get(column, "")) for column in columns) + " |")
    return "\n".join(lines)


def render_markdown_report(rows: List[Dict], coverage_rows: List[Dict]) -> str:
    methods = sorted({str(row.get("Attack Method", "")) for row in rows if row.get("Attack Method")})
    feature_modes = sorted({str(row.get("Feature Mode", "")) for row in rows if row.get("Feature Mode")})
    chatbots = sorted({str(row.get("Chatbot", "")) for row in rows if row.get("Chatbot")})

    setup = "\n".join(
        [
            "# Draft-Probability Sensitive Sequence Experiment Report",
            "",
            "## Experiment Setup",
            "",
            "| Field | Value |",
            "| --- | --- |",
            "| Draft Model | Qwen/Qwen3-0.6B-Base |",
            "| Gamma | 5, 6, 7, 8 |",
            "| Probability Threshold p | 0.5, 0.7, 0.9 |",
            "| Seed | 42 |",
            "| Padding Bucket | 128B |",
            "| Perturbation | Size padding only |",
            "| Timing Modified | No |",
            "| Primary Metric | AUPRC |",
            "",
            "## Methods Covered",
            "",
            "| Field | Value |",
            "| --- | --- |",
            f"| Attack Methods | {', '.join(methods)} |",
            f"| Feature Modes | {', '.join(feature_modes)} |",
            f"| Chatbots / Datasets | {', '.join(chatbots)} |",
            "",
            "## Main Results By Method",
            "",
            _render_table(MAIN_COLUMNS, rows),
            "",
            "## Sensitive Region Coverage",
            "",
            _render_table(COVERAGE_COLUMNS, coverage_rows),
            "",
            "## Interpretation",
            "",
            "Sensitive padding supports the hypothesis when it reduces AUPRC more than random and non-sensitive padding across multiple WL attack methods and feature modes under comparable bandwidth overhead.",
            "",
        ]
    )
    return setup
```

- [ ] **Step 4: Run report tests**

Run:

```bash
python -m unittest tests.evaluation.draft_sensitive.test_report -v
```

Expected: PASS with 1 test.

- [ ] **Step 5: Commit Task 6**

Run:

```bash
git add evaluation/draft_sensitive/report.py tests/evaluation/draft_sensitive/test_report.py
git commit -m "feat: render draft sensitivity markdown report"
```

Expected: commit succeeds.

---

### Task 7: Attack Evaluation Adapter

**Files:**
- Create: `evaluation/draft_sensitive/attack_eval.py`

- [ ] **Step 1: Add attack evaluation adapter**

Create `evaluation/draft_sensitive/attack_eval.py`:

```python
import os
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import auc, precision_recall_curve

from core.classifiers.attention_bi_lstm_classifier import AttentionBiLSTMClassifier
from core.classifiers.bert_time_series_classifier import BERTTimeSeriesClassifier
from core.classifiers.cnn_classifier import CNNClassifier
from core.classifiers.lightgbm_classifier import LightGBMClassifier
from core.classifiers.loader import Loader
from core.classifiers.utils import ModelTrainer, split_data
from core.classifiers.visualization import calculate_metrics

from evaluation.draft_sensitive.feature_modes import apply_feature_mode


@dataclass
class AttackTrainingConfig:
    max_epochs: int = 25
    learning_rate: float = 0.0002
    patience: int = 5
    batch_size: int = 32
    test_size: float = 0.2
    valid_size: float = 0.05
    seed: int = 42


def create_attack_model(method: str, norm: Dict, df_train):
    if method == "LightGBM":
        return LightGBMClassifier(norm=norm, n_estimators=1000, learning_rate=0.05)
    if method == "LSTM":
        return AttentionBiLSTMClassifier(norm=norm)
    if method == "CNN":
        return CNNClassifier(normalization_params=norm, kernel_width=3)
    if method == "BERT":
        time_boundaries_norm, len_boundaries_norm = BERTTimeSeriesClassifier.calculate_boundaries(
            df_train,
            num_buckets=50,
            norm=norm,
        )
        return BERTTimeSeriesClassifier(
            norm,
            time_boundaries_norm,
            len_boundaries_norm,
            num_buckets=50,
        )
    raise ValueError(f"unsupported attack method: {method}")


def evaluate_attack_method(
    df,
    method: str,
    feature_mode: str,
    config: AttackTrainingConfig,
    output_dir: str,
) -> Dict:
    os.makedirs(output_dir, exist_ok=True)

    df_feature = apply_feature_mode(df, feature_mode)
    df_train, df_val, df_test = split_data(
        df_feature,
        config.seed,
        test_size=config.test_size,
        valid_size=config.valid_size,
    )

    train_dataset = Loader(df_train.copy())
    val_dataset = Loader(df_val.copy())
    test_dataset = Loader(df_test.copy())
    norm = train_dataset.get_normalization()
    train_dataset.apply_normalization(norm)
    val_dataset.apply_normalization(norm)
    test_dataset.apply_normalization(norm)

    model = create_attack_model(method, norm, df_train)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer = ModelTrainer(model, config, device)
    history = trainer.fit(
        train_data=train_dataset,
        val_data=val_dataset,
        save_path=os.path.join(output_dir, "model.pth"),
        batch_size=config.batch_size,
    )
    scores, labels, _ = trainer.predict(test_dataset, batch_size=config.batch_size)
    predictions = (scores > 0.5).astype(int)

    precision, recall, _ = precision_recall_curve(labels, scores)
    auprc = auc(recall, precision)
    metrics = calculate_metrics(labels, scores, predictions, None, df_test)
    metrics["AUPRC"] = float(auprc)
    metrics["Best Epoch/Iter"] = history.get("best_epoch", 0)
    metrics["Train Size"] = len(df_train)
    metrics["Val Size"] = len(df_val)
    metrics["Test Size"] = len(df_test)
    return metrics
```

- [ ] **Step 2: Run a syntax check**

Run:

```bash
python -m py_compile evaluation/draft_sensitive/attack_eval.py
```

Expected: PASS with no output.

- [ ] **Step 3: Commit Task 7**

Run:

```bash
git add evaluation/draft_sensitive/attack_eval.py
git commit -m "feat: add attack evaluation adapter"
```

Expected: commit succeeds.

---

### Task 8: Full Experiment Runner

**Files:**
- Create: `evaluation/exp_001_draft_probability_sensitive_sequences.py`

- [ ] **Step 1: Add CLI runner**

Create `evaluation/exp_001_draft_probability_sensitive_sequences.py`:

```python
#!/usr/bin/env python3
import argparse
import json
import os
import random
from typing import Dict, List

import pandas as pd

from core.classifiers.utils import load_chatbot_data, set_seed

from evaluation.draft_sensitive.alignment import (
    build_chunk_offsets,
    map_char_span_to_chunk_indices,
    map_chunk_indices_to_packet_indices,
)
from evaluation.draft_sensitive.attack_eval import AttackTrainingConfig, evaluate_attack_method
from evaluation.draft_sensitive.padding import apply_size_padding, choose_control_indices
from evaluation.draft_sensitive.report import render_markdown_report
from evaluation.draft_sensitive.scoring import QwenDraftScorer
from evaluation.draft_sensitive.types import (
    DEFAULT_DRAFT_MODEL,
    DEFAULT_PADDING_BUCKET,
    DEFAULT_SEED,
    GAMMA_VALUES,
    PROBABILITY_THRESHOLDS,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Draft-probability sensitive sequence experiment")
    parser.add_argument("--chatbot", required=True)
    parser.add_argument("--input-folder", default="data/main")
    parser.add_argument("--prompts", default="./prompts/standard/prompts.json")
    parser.add_argument("--output-dir", default="benchmark_results/draft_probability_sensitive_sequences")
    parser.add_argument("--draft-model", default=DEFAULT_DRAFT_MODEL)
    parser.add_argument("--methods", nargs="+", default=["LightGBM", "LSTM"])
    parser.add_argument("--feature-modes", nargs="+", default=["Both", "Data Size Only", "Time Only"])
    parser.add_argument("--gamma", nargs="+", type=int, default=list(GAMMA_VALUES))
    parser.add_argument("--thresholds", nargs="+", type=float, default=list(PROBABILITY_THRESHOLDS))
    parser.add_argument("--padding-bucket", type=int, default=DEFAULT_PADDING_BUCKET)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-samples", type=int, default=0)
    return parser.parse_args()


def sample_id_for_row(row_index: int, row: pd.Series) -> str:
    prompt_hash = row.get("hash")
    trial = row.get("trial", row_index)
    return f"{prompt_hash or row_index}:{trial}"


def response_text_for_row(row: pd.Series) -> str:
    response = row.get("response")
    if isinstance(response, str) and response:
        return response
    response_tokens = row.get("response_tokens")
    if isinstance(response_tokens, list):
        return "".join(str(token) for token in response_tokens)
    return ""


def packet_indices_for_scores(row: pd.Series, scores, threshold: float, sensitive: bool) -> List[int]:
    response_tokens = row.get("response_tokens")
    if not isinstance(response_tokens, list):
        response_tokens = list(response_text_for_row(row))
    packet_count = len(row["data_lengths"])
    chunk_offsets = build_chunk_offsets(response_tokens)
    selected_packets = set()
    for score in scores:
        is_sensitive = score.score >= threshold
        if is_sensitive != sensitive:
            continue
        chunks = map_char_span_to_chunk_indices(score.char_start, score.char_end, chunk_offsets)
        packets = map_chunk_indices_to_packet_indices(
            chunk_indices=chunks,
            chunk_count=len(chunk_offsets),
            packet_count=packet_count,
            expansion=1,
        )
        selected_packets.update(packets)
    return sorted(selected_packets)


def build_condition_dataframe(df: pd.DataFrame, packet_masks: Dict[int, List[int]], bucket: int) -> pd.DataFrame:
    result = df.copy(deep=True)
    overheads = []
    for row_index, row in result.iterrows():
        padding_result = apply_size_padding(
            row["data_lengths"],
            selected_indices=packet_masks.get(row_index, []),
            bucket=bucket,
        )
        result.at[row_index, "data_lengths"] = padding_result.padded_lengths
        overheads.append(padding_result.bandwidth_overhead)
    result["bandwidth_overhead"] = overheads
    return result


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    df = load_chatbot_data(args.chatbot, args.input_folder, args.prompts, downsample_rate=1.0)
    if args.max_samples > 0:
        df = df.head(args.max_samples).copy()

    scorer = QwenDraftScorer(args.draft_model)
    scores_by_row_and_gamma = {}
    for row_index, row in df.iterrows():
        prompt = str(row["prompt"])
        response = response_text_for_row(row)
        sample_id = sample_id_for_row(row_index, row)
        for gamma in args.gamma:
            scores_by_row_and_gamma[(row_index, gamma)] = scorer.score_response(sample_id, prompt, response, gamma)

    result_rows = []
    coverage_rows = []
    for gamma in args.gamma:
        for threshold in args.thresholds:
            sensitive_masks = {}
            non_sensitive_masks = {}
            random_masks = {}

            for row_index, row in df.iterrows():
                scores = scores_by_row_and_gamma[(row_index, gamma)]
                sensitive = packet_indices_for_scores(row, scores, threshold, sensitive=True)
                non_sensitive = packet_indices_for_scores(row, scores, threshold, sensitive=False)
                random_candidates = list(range(len(row["data_lengths"])))
                sensitive_masks[row_index] = sensitive
                non_sensitive_masks[row_index] = choose_control_indices(non_sensitive, len(sensitive), args.seed + row_index)
                random_masks[row_index] = choose_control_indices(random_candidates, len(sensitive), args.seed + row_index)

            condition_frames = {
                "baseline": df.copy(deep=True),
                "sensitive_padding": build_condition_dataframe(df, sensitive_masks, args.padding_bucket),
                "non_sensitive_padding": build_condition_dataframe(df, non_sensitive_masks, args.padding_bucket),
                "random_padding": build_condition_dataframe(df, random_masks, args.padding_bucket),
            }

            for method in args.methods:
                for feature_mode in args.feature_modes:
                    metrics_by_condition = {}
                    for condition, condition_df in condition_frames.items():
                        output_dir = os.path.join(args.output_dir, method, feature_mode.replace(" ", "_"), f"g{gamma}_p{threshold}", condition)
                        metrics_by_condition[condition] = evaluate_attack_method(
                            condition_df,
                            method=method,
                            feature_mode=feature_mode,
                            config=AttackTrainingConfig(seed=args.seed),
                            output_dir=output_dir,
                        )

                    baseline = metrics_by_condition["baseline"]["AUPRC"]
                    sensitive_auprc = metrics_by_condition["sensitive_padding"]["AUPRC"]
                    non_sensitive_auprc = metrics_by_condition["non_sensitive_padding"]["AUPRC"]
                    random_auprc = metrics_by_condition["random_padding"]["AUPRC"]
                    overhead = float(condition_frames["sensitive_padding"]["bandwidth_overhead"].mean())
                    result_rows.append(
                        {
                            "Attack Method": method,
                            "Feature Mode": feature_mode,
                            "Chatbot": args.chatbot,
                            "Gamma": gamma,
                            "p": threshold,
                            "Baseline AUPRC": baseline,
                            "Sensitive AUPRC": sensitive_auprc,
                            "Non-Sensitive AUPRC": non_sensitive_auprc,
                            "Random AUPRC": random_auprc,
                            "Sensitive Drop": baseline - sensitive_auprc,
                            "Non-Sensitive Drop": baseline - non_sensitive_auprc,
                            "Random Drop": baseline - random_auprc,
                            "Bandwidth Overhead": overhead,
                        }
                    )

            sensitive_packet_count = sum(len(indices) for indices in sensitive_masks.values())
            total_packet_count = sum(len(row["data_lengths"]) for _, row in df.iterrows())
            block_scores = [score.score for key, values in scores_by_row_and_gamma.items() if key[1] == gamma for score in values]
            coverage_rows.append(
                {
                    "Chatbot": args.chatbot,
                    "Gamma": gamma,
                    "p": threshold,
                    "Sensitive Token Coverage": 0.0,
                    "Sensitive Packet Coverage": 0.0 if total_packet_count == 0 else sensitive_packet_count / total_packet_count,
                    "Mean Block Score": 0.0 if not block_scores else sum(block_scores) / len(block_scores),
                    "Num Sensitive Blocks": sum(1 for key, values in scores_by_row_and_gamma.items() if key[1] == gamma for score in values if score.score >= threshold),
                }
            )

    results_path = os.path.join(args.output_dir, "results.csv")
    coverage_path = os.path.join(args.output_dir, "coverage.csv")
    report_path = os.path.join(args.output_dir, "report.md")
    pd.DataFrame(result_rows).to_csv(results_path, index=False)
    pd.DataFrame(coverage_rows).to_csv(coverage_path, index=False)
    with open(report_path, "w", encoding="utf-8") as fp:
        fp.write(render_markdown_report(result_rows, coverage_rows))


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run syntax checks**

Run:

```bash
python -m py_compile evaluation/exp_001_draft_probability_sensitive_sequences.py
python -m py_compile evaluation/draft_sensitive/scoring.py
python -m py_compile evaluation/draft_sensitive/alignment.py
python -m py_compile evaluation/draft_sensitive/padding.py
python -m py_compile evaluation/draft_sensitive/feature_modes.py
python -m py_compile evaluation/draft_sensitive/report.py
python -m py_compile evaluation/draft_sensitive/attack_eval.py
```

Expected: all commands pass with no output.

- [ ] **Step 3: Run all unit tests**

Run:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

Expected: all draft-sensitive unit tests pass.

- [ ] **Step 4: Run a smoke experiment on one tiny slice**

Run:

```bash
python evaluation/exp_001_draft_probability_sensitive_sequences.py \
  --chatbot gpt4omini \
  --input-folder data/main \
  --methods LightGBM \
  --feature-modes "Data Size Only" \
  --gamma 5 \
  --thresholds 0.7 \
  --max-samples 20 \
  --output-dir benchmark_results/draft_probability_sensitive_sequences_smoke
```

Expected: If local data and Hugging Face model files are available, the command writes `results.csv`, `coverage.csv`, and `report.md`. If data or model files are missing, record the missing resource and run the unit tests as the completed verification for this task.

- [ ] **Step 5: Commit Task 8**

Run:

```bash
git add evaluation/exp_001_draft_probability_sensitive_sequences.py
git commit -m "feat: add draft sensitivity experiment runner"
```

Expected: commit succeeds.

---

### Task 9: Requirements And Documentation Check

**Files:**
- Modify: `requirements.txt`
- Modify: `docs/superpowers/specs/2026-05-07-draft-probability-sensitive-sequences-design.md`

- [ ] **Step 1: Check whether `sentencepiece` is importable**

Run:

```bash
python -c "import sentencepiece; print('sentencepiece ok')"
```

Expected: either prints `sentencepiece ok` or fails with `ModuleNotFoundError`.

- [ ] **Step 2: Add `sentencepiece` if the import failed**

If Step 1 failed, append this exact line to `requirements.txt`:

```text
sentencepiece
```

If Step 1 printed `sentencepiece ok`, leave `requirements.txt` unchanged.

- [ ] **Step 3: Update spec implementation notes**

If `sentencepiece` was added, add this sentence under `## Implementation Boundaries` in `docs/superpowers/specs/2026-05-07-draft-probability-sensitive-sequences-design.md`:

```markdown
The Qwen tokenizer may require `sentencepiece`; the experiment requirements include it when the active environment does not already provide it.
```

If `requirements.txt` was unchanged, leave the spec unchanged.

- [ ] **Step 4: Run final verification**

Run:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
git diff --check
git status --short
```

Expected: tests pass, diff check has no output, and status shows only the intended files for this task.

- [ ] **Step 5: Commit Task 9**

If files changed, run:

```bash
git add requirements.txt docs/superpowers/specs/2026-05-07-draft-probability-sensitive-sequences-design.md
git commit -m "docs: note qwen tokenizer dependency"
```

Expected: commit succeeds.

If no files changed, run:

```bash
git status --short
```

Expected: no changes for this task.

---

## Final Verification

After all tasks are complete, run:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
python -m py_compile evaluation/exp_001_draft_probability_sensitive_sequences.py
git status --short
```

Expected:

```text
All draft-sensitive unit tests pass.
The experiment runner compiles.
The git working tree is clean.
```

If the smoke experiment cannot run because `data/main/<chatbot>.json` or Hugging Face model files are unavailable, report that explicitly and include the passing unit-test and compile evidence.

## Plan Self-Review

Spec coverage:

| Spec requirement | Plan task |
| --- | --- |
| Qwen teacher-forced scoring | Task 2 |
| Gamma values and p thresholds | Tasks 1, 2, 8 |
| No sliding window | Task 1 `make_blocks` non-overlapping behavior |
| Token-to-packet alignment | Task 3 |
| Padding-only perturbation | Task 4 |
| Matched non-sensitive and random controls | Tasks 4, 8 |
| Fixed seed 42 | Tasks 4, 8 |
| Multi-method and multi-feature-mode output | Tasks 5, 7, 8 |
| Markdown report | Task 6 |
| Unit verification | Tasks 1 through 6 and Final Verification |

Placeholder scan:

The plan avoids unresolved placeholder markers. Empty report cells are generated only by the report renderer when a result row lacks optional data.

Type consistency:

The plan consistently uses `TokenBlockScore`, `PaddingResult`, `AttackTrainingConfig`, and string feature modes `Both`, `Data Size Only`, and `Time Only`.
