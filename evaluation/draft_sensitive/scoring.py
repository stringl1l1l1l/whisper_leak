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

        if max_context_tokens < 2:
            raise ValueError("max_context_tokens must be at least 2")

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
        if self.max_context_tokens < 2:
            raise ValueError("max_context_tokens must be at least 2")
        if not prompt_ids:
            raise ValueError("prompt_ids must not be empty")

        full_ids = list(prompt_ids) + list(response_ids)
        prompt_len = len(prompt_ids)
        probabilities: List[float] = []

        with torch.no_grad():
            for response_index, target_id in enumerate(response_ids):
                target_position = prompt_len + response_index
                window_start = max(0, target_position - self.max_context_tokens + 1)
                window_ids = full_ids[window_start : target_position + 1]
                input_tensor = torch.tensor([window_ids], dtype=torch.long, device=self.device)
                logits = self.model(input_tensor).logits
                prediction_position = len(window_ids) - 2
                target_logits = logits[0, prediction_position, :]
                probs = torch_functional.softmax(target_logits, dim=-1)
                probabilities.append(float(probs[target_id].detach().cpu()))

        return probabilities
