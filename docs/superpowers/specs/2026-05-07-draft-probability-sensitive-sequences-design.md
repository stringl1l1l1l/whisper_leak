# Draft-Probability Sensitive Sequences Design

Date: 2026-05-07
Project: Whisper Leak
Status: Draft for user review

## Goal

This experiment tests whether Whisper Leak classifiers rely more heavily on traffic regions that correspond to high draft-probability response token sequences.

The defense motivation is to find a low-overhead shaping target. Instead of padding all streaming traffic, we want to identify token regions whose corresponding packet-size features are especially useful to the attacker, then test whether padding only those regions reduces attack performance more than comparable control padding.

## Core Hypothesis

Response token blocks that a small draft model assigns high probability to are more likely to produce predictable streaming traffic patterns. These traffic regions are expected to be more useful to Whisper Leak classifiers than equally sized low-probability or random regions.

The experiment supports this hypothesis if padding high draft-probability regions reduces attack AUPRC more than padding low draft-probability or random regions under comparable bandwidth overhead.

## Fixed Decisions

| Field | Value |
| --- | --- |
| Draft model | `Qwen/Qwen3-0.6B-Base` |
| Draft scoring mode | Teacher-forced probability of the actual response tokens |
| Gamma values | `5, 6, 7, 8` |
| Probability thresholds | `0.5, 0.7, 0.9` |
| Random seed | `42` |
| Perturbation | Packet-size padding only |
| Initial padding bucket | `128B` |
| Timing changes | None |
| Primary attack metric | AUPRC |
| Secondary attack metrics | Accuracy, F1, precision, recall, specificity |

## Non-Goals

This design does not attempt to eliminate all side channels. It also does not label sensitive tokens by hand as assistant phrases, discourse markers, formatting tokens, or domain templates. Those categories may be used later for interpretation, but the primary label source is the draft model probability score.

This design does not use sliding windows. It uses non-overlapping speculative-decoding-style blocks controlled by `gamma`.

## Draft Probability Score

For a response block beginning at response token position `i` with length `gamma`, compute:

```text
score(i, gamma) = exp((1 / gamma) * sum_j log P_draft(y_{i+j} | prompt, y_<i+j))
```

where `y_{i+j}` is the actual target response token under the Qwen tokenizer.

This is the geometric mean of the draft model probabilities assigned to the actual next tokens. It is used instead of the joint probability because the raw product shrinks quickly as `gamma` grows and would make thresholds hard to compare across `gamma=5..8`.

For each `(gamma, p)` pair:

| Condition | Rule |
| --- | --- |
| Sensitive block | `score >= p` |
| Non-sensitive block | `score < p` |

The probability thresholds are `p in {0.5, 0.7, 0.9}`.

## Data Flow

1. Load Whisper Leak aggregated JSON samples. Each sample should provide at least `prompt`, `response`, `response_tokens`, `data_lengths`, `time_diffs`, and a label derived from the prompts file.
2. Reconstruct the response text from `response` or `response_tokens`.
3. Tokenize the response with `Qwen/Qwen3-0.6B-Base`.
4. For each `gamma in {5, 6, 7, 8}`, split the response into non-overlapping token blocks of length `gamma`.
5. Score each block with teacher forcing.
6. For each `p in {0.5, 0.7, 0.9}`, build sensitive and non-sensitive token masks.
7. Map token masks back to response character offsets, then to Whisper Leak streaming chunks and packet indices.
8. Create padded datasets for the experimental conditions.
9. Train and evaluate Whisper Leak attack methods on baseline and padded datasets.
10. Write raw CSV/JSON results and a table-first Markdown report.

## Token To Packet Mapping

The scoring step operates in Qwen token space, while Whisper Leak traffic data is stored as packet-size and timing sequences.

Mapping strategy:

1. Use Qwen tokenizer offset mappings to convert each sensitive or non-sensitive token block into a response character span.
2. Use cumulative character offsets from `response_tokens` to map response character spans to streaming chunk spans.
3. Map chunk spans to `data_lengths` packet indices.

Two cases must be supported:

| Case | Mapping |
| --- | --- |
| `len(response_tokens) == len(data_lengths)` | Map chunk index directly to packet index |
| Length mismatch | Use monotonic character-progress mapping to packet index |

For length mismatch, expand mapped packet ranges by `+/-1` packet to absorb tokenizer, streaming chunk, and TLS coalescing mismatch. Expansion must stay within sequence bounds.

## Padding Perturbation

Only selected `data_lengths` entries are modified. `time_diffs` are kept unchanged.

For selected packet size `size`, with bucket `128`:

```text
size_padded = ceil(size / 128) * 128
```

Padding never decreases packet size.

Bandwidth overhead is:

```text
bandwidth_overhead = (sum(padded_data_lengths) - sum(original_data_lengths)) / sum(original_data_lengths)
```

Latency overhead is not part of the first experiment because timing is not changed.

## Experimental Conditions

For each `(gamma, p)` pair, generate four conditions:

| Condition | Description |
| --- | --- |
| `baseline` | Original traffic sequences |
| `sensitive_padding` | Pad packets mapped from high draft-probability blocks |
| `non_sensitive_padding` | Pad the same number of packets selected from low draft-probability blocks |
| `random_padding` | Pad the same number of packets selected uniformly at random |

The `non_sensitive_padding` and `random_padding` controls must match `sensitive_padding` by packet count per sample when possible. If a sample does not contain enough non-sensitive packets, use all available non-sensitive packets and record the realized packet count.

Random selection uses fixed seed `42`.

## Whisper Leak Attack Dimensions

The report and result files must include the Whisper Leak attack dimensions rather than assuming a single method.

| Dimension | Values |
| --- | --- |
| Attack method | Existing WL models such as `LightGBM`, `LSTM`, `BERT`, `CNN` where available |
| Feature mode | `Both`, `Data Size Only`, `Time Only` |
| Chatbot / dataset | Values from the selected WL input data |
| Trial / seed | Fixed first-pass seed `42` |

Feature mode behavior should be explicit:

| Feature mode | Expected model input |
| --- | --- |
| `Both` | Use `data_lengths` and `time_diffs` |
| `Data Size Only` | Use packet sizes only or zero out timing features |
| `Time Only` | Use timing only or zero out size features |

Because this experiment changes only `data_lengths`, `Time Only` is an important sanity check. Sensitive padding should have little or no effect in a strict timing-only attack. If it does, the implementation should be inspected for feature leakage or an incorrectly enforced feature mode.

## Metrics

Primary attack metric:

| Metric | Use |
| --- | --- |
| AUPRC | Main measure of attack performance under class imbalance |

Secondary attack metrics:

| Metric | Use |
| --- | --- |
| Accuracy | General classification performance |
| F1 | Precision/recall balance |
| Precision | Positive prediction purity |
| Recall | Positive class detection |
| Specificity | Negative class rejection |

Defense and coverage metrics:

| Metric | Definition |
| --- | --- |
| AUPRC drop | `baseline_auprc - perturbed_auprc` |
| Bandwidth overhead | Added bytes divided by original bytes |
| Token coverage | Sensitive tokens divided by response tokens |
| Packet coverage | Padded packets divided by original packets |
| Mean block score | Mean draft-probability score across scored blocks |
| Sensitive block count | Number of blocks with `score >= p` |
| Drop per bandwidth | `AUPRC drop / bandwidth overhead`, reported only when overhead is positive |

`Drop per bandwidth` is a ranking helper, not the primary success criterion.

## Success Criteria

The hypothesis is supported when all of the following hold for multiple `(gamma, p)` configurations and WL attack methods:

1. `sensitive_padding` has a larger AUPRC drop than `random_padding`.
2. `sensitive_padding` has a larger AUPRC drop than `non_sensitive_padding`.
3. The comparison holds at similar realized bandwidth overhead.
4. Size-sensitive feature modes (`Both`, `Data Size Only`) show a stronger effect than strict `Time Only`.

The hypothesis is weakened if random or non-sensitive padding performs similarly to sensitive padding under matched overhead.

## Outputs

The experiment should produce:

| Output | Description |
| --- | --- |
| Raw block scores | Per-sample, per-block scores for each `gamma` |
| Packet masks | Per-sample sensitive, non-sensitive, and random packet masks |
| Padded datasets | Baseline and padded data variants |
| Result CSV/JSON | Machine-readable metrics by method, feature mode, chatbot, gamma, p, and condition |
| Markdown report | Table-first experiment summary |

## Markdown Report Template

The generated report should be table-first, with brief text used only for setup, interpretation, and notes.

```markdown
# Draft-Probability Sensitive Sequence Experiment Report

## Experiment Setup

| Field | Value |
| --- | --- |
| Draft Model | Qwen/Qwen3-0.6B-Base |
| Gamma | 5, 6, 7, 8 |
| Probability Threshold p | 0.5, 0.7, 0.9 |
| Seed | 42 |
| Padding Bucket | 128B |
| Perturbation | Size padding only |
| Timing Modified | No |
| Primary Metric | AUPRC |

## Methods Covered

| Attack Method | Feature Modes | Chatbots / Datasets | Trials |
| --- | --- | --- | --- |
| LightGBM | Both / Data Size Only / Time Only |  |  |
| LSTM | Both / Data Size Only / Time Only |  |  |
| BERT | Both / Data Size Only / Time Only |  |  |
| CNN | Both / Data Size Only / Time Only |  |  |

## Main Results By Method

| Attack Method | Feature Mode | Chatbot | Gamma | p | Baseline AUPRC | Sensitive AUPRC | Non-Sensitive AUPRC | Random AUPRC | Sensitive Drop | Non-Sensitive Drop | Random Drop | Bandwidth Overhead |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
|  |  |  |  |  |  |  |  |  |  |  |  |  |

## Best Config Per Method

| Attack Method | Feature Mode | Chatbot | Best Gamma | Best p | Sensitive Drop | Random Drop | Non-Sensitive Drop | Bandwidth Overhead | Drop / Bandwidth |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
|  |  |  |  |  |  |  |  |  |  |

## Cross-Method Consistency

| Gamma | p | Methods Where Sensitive > Random | Methods Where Sensitive > Non-Sensitive | Mean Sensitive Drop | Mean Random Drop | Mean Bandwidth Overhead |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 0.5 |  |  |  |  |  |
| 5 | 0.7 |  |  |  |  |  |
| 5 | 0.9 |  |  |  |  |  |
| 6 | 0.5 |  |  |  |  |  |
| 6 | 0.7 |  |  |  |  |  |
| 6 | 0.9 |  |  |  |  |  |
| 7 | 0.5 |  |  |  |  |  |
| 7 | 0.7 |  |  |  |  |  |
| 7 | 0.9 |  |  |  |  |  |
| 8 | 0.5 |  |  |  |  |  |
| 8 | 0.7 |  |  |  |  |  |
| 8 | 0.9 |  |  |  |  |  |

## Sensitive Region Coverage

| Chatbot | Gamma | p | Sensitive Token Coverage | Sensitive Packet Coverage | Mean Block Score | Num Sensitive Blocks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
|  |  |  |  |  |  |  |

## Secondary Metrics

| Attack Method | Feature Mode | Chatbot | Gamma | p | Condition | Accuracy | F1 | Precision | Recall | Specificity |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
|  |  |  |  |  |  |  |  |  |  |  |

## Interpretation

Sensitive padding supports the hypothesis if it reduces AUPRC more than random and non-sensitive padding across multiple WL attack methods and feature modes under comparable bandwidth overhead.

## Notes

| Issue | Impact | Action |
| --- | --- | --- |
|  |  |  |
```

## Risks And Checks

| Risk | Check |
| --- | --- |
| Feature mode is not enforced by some classifiers | Add a feature-mode sanity check and inspect Time Only results |
| Token-to-packet mapping is noisy | Report mapping coverage and use bounded `+/-1` packet expansion |
| High `p=0.9` yields too few sensitive blocks | Report coverage and treat sparse configurations as low-coverage results |
| Random padding has a different realized budget | Match packet count per sample and report realized overhead |
| Qwen token offsets do not align cleanly to WL response tokens | Use character spans as the shared alignment layer |

## Implementation Boundaries

The Qwen tokenizer may require `sentencepiece`; the experiment requirements include it when the active environment does not already provide it.

The implementation should be split into small units:

| Unit | Responsibility |
| --- | --- |
| Draft scorer | Compute Qwen teacher-forced block scores |
| Mask builder | Convert scores into sensitive and non-sensitive token masks |
| Alignment mapper | Convert token masks to packet masks |
| Padding transform | Apply packet-size padding to selected packet indices |
| Benchmark adapter | Run existing WL classifiers across methods and feature modes |
| Report writer | Generate CSV/JSON outputs and the Markdown report |

These units should avoid changing the existing data collection path. The experiment should operate on already collected aggregated JSON data.
