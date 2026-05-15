import os
import random
from typing import Any

import verifiers as vf
from datasets import load_dataset
from verifiers.utils.data_utils import extract_boxed_answer

DATASET_PATH = "Idavidrein/gpqa"
DATASET_SUBSET = "gpqa_diamond"
DATASET_SPLIT = "train"

def format_gpqa_item(row: dict[str, Any]) -> dict[str, Any]:
    """
    Custom processor for GPQA rows.
    Logic:
    1. Extract the 1 correct and 3 incorrect strings.
    2. Shuffle them to ensure the benchmark is robust against positional bias.
    3. Determine the correct Letter (A, B, C, or D).
    """
    question_text = row["Question"]

    # Bundle answers with their labels to track them through a shuffle
    choices = [
        {"text": row["Correct Answer"], "is_correct": True},
        {"text": row["Incorrect Answer 1"], "is_correct": False},
        {"text": row["Incorrect Answer 2"], "is_correct": False},
        {"text": row["Incorrect Answer 3"], "is_correct": False},
    ]

    # Shuffle to ensure 'A' isn't always the correct answer
    rng = random.Random(question_text.strip())
    rng.shuffle(choices)


    # Map back to A, B, C, D
    letters = ["A", "B", "C", "D"]
    formatted_options = []
    answer_letter = ""

    for idx, choice in enumerate(choices):
        letter = letters[idx]
        formatted_options.append(f"{letter}) {choice['text']}")
        if choice["is_correct"]:
            answer_letter = letter

    # Build the prompt following the reasoning-heavy style of GPQA
    prompt = (
        "Answer the following multiple choice question from a domain expert. "
        "Provide a detailed step-by-step reasoning process. "
        "The last line of your response must be in the format 'The answer is \\boxed{LETTER}' "
        "where LETTER is one of A, B, C, D.\n\n"
        f"Question: {question_text}\n\n"
        + "\n".join(formatted_options)
    )

    return {
        "question": prompt,
        "answer": answer_letter,
        "metadata": {
            "domain": row.get("High-level domain", "unknown"),
            "difficulty": row.get("Writer's Difficulty Estimate", "unknown"),
        }
    }

def load_environment(split: str = DATASET_SPLIT) -> vf.Environment:
    """
    Entrypoint for the GPQA Diamond benchmark.

    Args:
        split: The dataset split to load. Default is 'train' as the
               Diamond subset is typically evaluated as a single split.
    """
    # Load dataset from HuggingFace
    dataset = load_dataset(DATASET_PATH, name=DATASET_SUBSET, split=split)

    # Process the dataset into the standard question/answer format
    eval_dataset = dataset.map(format_gpqa_item, remove_columns=dataset.column_names)
    parser = vf.Parser(extract_fn=extract_boxed_answer)

    def gpqa_reward_func(completion: str, answer: str, **kwargs) -> float:
        """Checks if the parsed letter matches the ground truth."""
        model_choice = parser.parse_answer(completion) or ""
        # Normalize to handle whitespace or casing
        return 1.0 if model_choice.strip().upper() == str(answer).upper() else 0.0

    rubric = vf.Rubric(
        parser=parser,
        funcs=[gpqa_reward_func],
        weights=[1.0]
    )
    system_prompt =("You are a professional PhD-level scientist. "
        "You are answering graduate-level questions in physics, chemistry, and biology. "
        "Answer complex questions accurately.")
    return vf.SingleTurnEnv(
        eval_dataset=eval_dataset,
        system_prompt=system_prompt,
        parser=parser,
        rubric=rubric,
    )