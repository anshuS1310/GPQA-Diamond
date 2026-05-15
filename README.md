# GPQA Diamond

**Environment ID:** `gpqa_diamond`  
**Short description:** A graduate-level, Google-proof benchmark consisting of very difficult multiple-choice questions in biology, physics, and chemistry, written and validated by PhD-level experts.

---

## Overview

GPQA Diamond is the highest-quality subset of the GPQA benchmark. It contains graduate-level science questions designed to be difficult even for skilled non-experts with internet access.

Each question:
* Was written by a domain expert (PhD-level).
* Was validated by two additional experts.
* Was failed by the majority of highly-skilled non-expert validators (who had 30+ minutes and Google access).

The environment evaluates models on their ability to reason through complex scientific problems and select the correct answer among four options.

**Tags:** `gpqa`, `science`, `expert-level`, `benchmark`, `evaluation`, `physics`, `chemistry`, `biology`

---

## Datasets

**Primary dataset:** `Idavidrein/gpqa` (HuggingFace)  
**Subset used:** `gpqa_diamond`  

**Source links:**
* Dataset: [https://huggingface.co/datasets/Idavidrein/gpqa](https://huggingface.co/datasets/Idavidrein/gpqa)
* Paper: [GPQA: A Graduate-Level Google-Proof Q&A Benchmark](https://arxiv.org/abs/2311.12022)

**Split sizes:**
* Diamond: 198 questions (stored in the `train` split on HuggingFace).

---

## Dependencies

This environment depends on:
- `verifiers`
- `datasets`

Installed automatically via `uv run vf-install gpqa_diamond`.

---

## Task

**Type:** single-turn  
**Parser:** `verifiers.utils.data_utils.extract_boxed_answer`  
**Rubric overview:** 
* **Primary Reward:** 1.0 if the model's chosen letter (A, B, C, or D) matches the deterministically shuffled correct answer.
* **Informational Metrics:** Domain and Difficulty are tracked but do not affect the score.

---

## Quickstart

Run evaluation on all GPQA-Diamond questions:
```bash
uv run vf-eval -s gpqa_diamond -m openai/gpt-4o -s

```bash
uv run vf-eval gpqa_diamond -m openai/gpt-4o -b https://api.pinference.ai/api/v1 -k PRIME_API_KEY -s
```

Run on a small subset (5 questions):

```bash
uv run vf-eval gpqa_diamond -m openai/gpt-4o -b https://api.pinference.ai/api/v1 -k PRIME_API_KEY -n 5 -s
```

Using another model:

```bash
uv run vf-eval gpqa_diamond -m openai/o1-mini -b https://api.pinference.ai/api/v1 -k PRIME_API_KEY -n 5 -s
```

Run using a specific dataset split:

```bash
uv run vf-eval gpqa_diamond -m openai/gpt-4o -b https://api.pinference.ai/api/v1 -k PRIME_API_KEY -a '{"split": "train"}' -s
```

---

## Notes

* Choices are shuffled per question to avoid positional bias.
* Correct answer letter is derived after shuffling.
* Questions come exclusively from the expert-validated GPQA Diamond subset.
* Evaluation is based on letter matching (not answer text matching).

## Environment Arguments

| Arg   | Type | Default   | Description                                                |
| ----- | ---- | --------- | ---------------------------------------------------------- |
| split | str  | `"train"` | Which dataset split to load (HF stores Diamond in `train`) |

---

## Metrics

| Metric     | Meaning                                                      |
| ---------- | ------------------------------------------------------------ |
| reward     | Binary: 1.0 if the model selects the expert-validated answer |
| domain     | Metadata: High-level field (Physics, Chemistry, Biology)     |
| difficulty | Metadata: Writer’s difficulty estimate                       |

---