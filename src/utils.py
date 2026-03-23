"""Utility functions for answer extraction and metric computation."""

import re


def extract_answer(text: str) -> float | None:
    """Extract the final numeric answer after #### from GSM8K format text.

    Args:
        text: GSM8K answer string, e.g. "Step-by-step solution\\n#### 42"

    Returns:
        Extracted number as float, or None if no match found.
    """
    match = re.search(r"####\s*(-?[\d,]+\.?\d*)", text)
    if match:
        return float(match.group(1).replace(",", ""))
    return None


def extract_number_from_boxed(text: str) -> float | None:
    r"""Extract number from \boxed{...}, handling extra text like \text{...}.

    Handles cases like:
        \boxed{45}
        \boxed{45} \text{ miles}
        \boxed{1,234}
        \boxed{-3.5}

    Returns:
        Extracted number as float, or None if no match found.
    """
    match = re.search(r"\\boxed\{(-?[\d,]+\.?\d*)", text)
    if match:
        return float(match.group(1).replace(",", ""))
    return None


def extract_last_number(text: str) -> float | None:
    """Extract the last number from text as a final fallback.

    Finds all numbers (including negative, decimals, with commas/dollar signs)
    and returns the last one. This follows lm-eval-harness convention.

    Args:
        text: Model response string.

    Returns:
        Last number as float, or None if no number found.
    """
    # Match numbers, stripping optional $ prefix
    matches = re.findall(r"-?\$?[\d,]+\.?\d*", text)
    if matches:
        num_str = matches[-1].replace(",", "").replace("$", "")
        try:
            return float(num_str)
        except ValueError:
            return None
    return None


def extract_final_answer_qwen3(response: str) -> tuple[float | None, str]:
    """Extract answer from Qwen3 response with cascading fallback.

    Priority: #### > \\boxed{} > last number in text.
    Also returns the format used, for tracking format compliance.

    Args:
        response: Full model response string.

    Returns:
        Tuple of (extracted number or None, format string: "####" | "boxed" | "last_num" | "none").
    """
    # Strip thinking block if present
    if "</think>" in response:
        response = response.split("</think>")[-1]

    # Try #### first (preferred format)
    result = extract_answer(response)
    if result is not None:
        return result, "####"

    # Fallback to \boxed{}
    result = extract_number_from_boxed(response)
    if result is not None:
        return result, "boxed"

    # Final fallback: last number in text
    result = extract_last_number(response)
    if result is not None:
        return result, "last_num"

    return None, "none"


def compute_metrics(
    predictions: list[float | None],
    ground_truths: list[float | None],
    formats: list[str] | None = None,
) -> dict:
    """Compute accuracy and format compliance metrics.

    Args:
        predictions: List of predicted numbers (None for failed extractions).
        ground_truths: List of ground truth numbers.
        formats: List of format strings ("####", "boxed", "none") from extraction.

    Returns:
        Dict with accuracy, format_compliance, and format breakdown.
    """
    if not predictions:
        return {"accuracy": 0.0, "format_compliance": 0.0}

    total = len(predictions)
    correct = sum(
        1 for pred, gt in zip(predictions, ground_truths)
        if pred is not None and gt is not None and abs(pred - gt) < 1e-3
    )

    result = {
        "accuracy": correct / total,
        "extracted": sum(1 for p in predictions if p is not None) / total,
    }

    if formats:
        from collections import Counter
        fmt_counts = Counter(formats)
        result["format_breakdown"] = {
            "####": fmt_counts.get("####", 0) / total,
            "boxed": fmt_counts.get("boxed", 0) / total,
            "last_num": fmt_counts.get("last_num", 0) / total,
            "none": fmt_counts.get("none", 0) / total,
        }

    return result
