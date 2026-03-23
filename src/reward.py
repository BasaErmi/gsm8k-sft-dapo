"""Reward functions for GRPO training on GSM8K."""

import re
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.utils import extract_final_answer_qwen3


def gsm8k_reward(completions: list[list[dict]], ground_truth: list[float], **kwargs) -> list[float]:
    """GSM8K reward function for GRPOTrainer.

    Binary reward: 1.0 if correct, 0.0 otherwise.
    Answer extracted via three-level fallback (####, \\boxed{}, last number).

    Args:
        completions: List of completion message lists from the model.
                     Each element is [{"role": "assistant", "content": "..."}]
        ground_truth: List of ground truth numeric answers.

    Returns:
        List of float rewards.
    """
    rewards = []
    for completion, gt in zip(completions, ground_truth):
        # Extract text content from completion
        if isinstance(completion, list):
            text = completion[0]["content"] if completion else ""
        elif isinstance(completion, dict):
            text = completion.get("content", "")
        else:
            text = str(completion)

        pred, fmt = extract_final_answer_qwen3(text)

        if pred is not None and abs(pred - gt) < 1e-3:
            rewards.append(1.0)
        else:
            rewards.append(0.0)

    return rewards
