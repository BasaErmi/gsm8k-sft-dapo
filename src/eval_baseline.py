"""Baseline evaluation: Zero-shot CoT and Self-Consistency (SC@5) on GSM8K test set.

Features:
    - Checkpoint/resume: saves progress every N examples, resumes from last checkpoint
    - Full output logging: saves every model response for later analysis
    - Format tracking: records which answer format the model used (####, boxed, last_num, none)

Usage:
    # Run zero-shot CoT on full test set
    python src/eval_baseline.py --method cot

    # Run self-consistency (SC@5)
    python src/eval_baseline.py --method sc --n_samples 5

    # Resume from checkpoint
    python src/eval_baseline.py --method cot --resume

    # Run on first 50 examples only (for debugging)
    python src/eval_baseline.py --method cot --limit 50
"""

import argparse
import json
import os
import sys
import time
from collections import Counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.utils import extract_answer, extract_final_answer_qwen3, compute_metrics

# ---------- Paths ----------
PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "Qwen3-4B")
TEST_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "sft_test.jsonl")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "baseline")

CHECKPOINT_INTERVAL = 50  # save checkpoint every N examples

SYSTEM_PROMPT = (
    "You are a helpful math tutor. "
    "Solve the problem step by step and provide the final answer after ####."
)


def load_test_data(path: str, limit: int | None = None) -> list[dict]:
    """Load test data from JSONL file."""
    with open(path) as f:
        data = [json.loads(line) for line in f]
    if limit:
        data = data[:limit]
    return data


def load_checkpoint(checkpoint_path: str) -> list[dict]:
    """Load checkpoint if exists, return list of completed results."""
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path) as f:
            return json.load(f)
    return []


def save_checkpoint(results: list[dict], checkpoint_path: str):
    """Save current results as checkpoint."""
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    with open(checkpoint_path, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def generate_response(
    model, tokenizer, question: str,
    temperature: float = 0.7, top_p: float = 0.8, top_k: int = 20,
) -> str:
    """Generate a single response with thinking mode disabled."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            do_sample=True,
        )
    response = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True
    )
    return response


def eval_zero_shot_cot(
    model, tokenizer, test_data: list[dict],
    results: list[dict], checkpoint_path: str,
) -> list[dict]:
    """Evaluate using zero-shot CoT (single generation per question)."""
    start_idx = len(results)
    total = len(test_data)
    print(f"Zero-shot CoT: starting from example {start_idx}/{total}")

    for i in range(start_idx, total):
        example = test_data[i]
        question = example["messages"][1]["content"]
        gt_text = example["messages"][2]["content"]
        gt = extract_answer(gt_text)

        t0 = time.time()
        response = generate_response(model, tokenizer, question)
        elapsed = time.time() - t0

        pred, fmt = extract_final_answer_qwen3(response)
        is_correct = pred is not None and gt is not None and abs(pred - gt) < 1e-3

        results.append({
            "idx": i,
            "question": question,
            "ground_truth": gt,
            "prediction": pred,
            "format": fmt,
            "correct": is_correct,
            "response": response,
            "time_s": round(elapsed, 2),
        })

        # Progress
        running_correct = sum(1 for r in results if r["correct"])
        running_acc = running_correct / len(results) * 100
        status = "✓" if is_correct else "✗"
        print(
            f"  [{i+1}/{total}] {status}  pred={pred}  gt={gt}  fmt={fmt}  "
            f"running_acc={running_acc:.1f}%  ({elapsed:.1f}s)"
        )

        # Checkpoint
        if (i + 1) % CHECKPOINT_INTERVAL == 0:
            save_checkpoint(results, checkpoint_path)
            print(f"  ** Checkpoint saved at {i+1}/{total} **")

    return results


def eval_self_consistency(
    model, tokenizer, test_data: list[dict],
    results: list[dict], checkpoint_path: str,
    n_samples: int = 5,
) -> list[dict]:
    """Evaluate using self-consistency (majority voting over n_samples)."""
    start_idx = len(results)
    total = len(test_data)
    print(f"Self-Consistency (SC@{n_samples}): starting from example {start_idx}/{total}")

    for i in range(start_idx, total):
        example = test_data[i]
        question = example["messages"][1]["content"]
        gt_text = example["messages"][2]["content"]
        gt = extract_answer(gt_text)

        t0 = time.time()

        # Generate n_samples responses
        sample_answers = []
        sample_responses = []
        sample_formats = []
        for s in range(n_samples):
            response = generate_response(
                model, tokenizer, question,
                temperature=0.7, top_p=0.9, top_k=20,
            )
            pred, fmt = extract_final_answer_qwen3(response)
            sample_responses.append(response)
            sample_formats.append(fmt)
            if pred is not None:
                sample_answers.append(pred)

        # Majority voting
        if sample_answers:
            counter = Counter(sample_answers)
            voted_answer = counter.most_common(1)[0][0]
            vote_count = counter.most_common(1)[0][1]
        else:
            voted_answer = None
            vote_count = 0

        elapsed = time.time() - t0
        is_correct = voted_answer is not None and gt is not None and abs(voted_answer - gt) < 1e-3

        results.append({
            "idx": i,
            "question": question,
            "ground_truth": gt,
            "prediction": voted_answer,
            "vote_count": vote_count,
            "n_extracted": len(sample_answers),
            "all_answers": sample_answers,
            "all_formats": sample_formats,
            "correct": is_correct,
            "responses": sample_responses,
            "time_s": round(elapsed, 2),
        })

        # Progress
        running_correct = sum(1 for r in results if r["correct"])
        running_acc = running_correct / len(results) * 100
        status = "✓" if is_correct else "✗"
        print(
            f"  [{i+1}/{total}] {status}  voted={voted_answer}  gt={gt}  "
            f"votes={vote_count}/{n_samples}  "
            f"running_acc={running_acc:.1f}%  ({elapsed:.1f}s)"
        )

        # Checkpoint
        if (i + 1) % CHECKPOINT_INTERVAL == 0:
            save_checkpoint(results, checkpoint_path)
            print(f"  ** Checkpoint saved at {i+1}/{total} **")

    return results


def summarize_results(results: list[dict], method: str) -> dict:
    """Compute and print summary metrics."""
    preds = [r["prediction"] for r in results]
    gts = [r["ground_truth"] for r in results]

    if method == "cot":
        fmts = [r["format"] for r in results]
    else:
        # For SC, use the most common format across all samples
        fmts = []
        for r in results:
            fmt_counter = Counter(r["all_formats"])
            fmts.append(fmt_counter.most_common(1)[0][0])

    metrics = compute_metrics(preds, gts, fmts)
    total_time = sum(r["time_s"] for r in results)

    # Summary
    print("\n" + "=" * 60)
    print(f"  Method: {method.upper()}")
    print(f"  Total examples: {len(results)}")
    print(f"  Accuracy: {metrics['accuracy']*100:.2f}%")
    print(f"  Extraction rate: {metrics['extracted']*100:.1f}%")
    if "format_breakdown" in metrics:
        print(f"  Format breakdown:")
        for fmt, pct in metrics["format_breakdown"].items():
            print(f"    {fmt:10s}: {pct*100:.1f}%")
    print(f"  Total time: {total_time:.0f}s ({total_time/60:.1f}min)")
    print(f"  Avg time per example: {total_time/len(results):.2f}s")
    print(f"  Peak VRAM: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    print("=" * 60)

    metrics["total_time_s"] = round(total_time, 1)
    metrics["avg_time_s"] = round(total_time / len(results), 2)
    metrics["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    metrics["n_examples"] = len(results)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="GSM8K Baseline Evaluation")
    parser.add_argument("--method", choices=["cot", "sc"], default="cot",
                        help="Evaluation method: cot (zero-shot CoT) or sc (self-consistency)")
    parser.add_argument("--n_samples", type=int, default=5,
                        help="Number of samples for self-consistency (default: 5)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only evaluate first N examples (for debugging)")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Path to model (default: ./models/Qwen3-4B)")
    parser.add_argument("--model_name", type=str, default=None,
                        help="Short model name for output files (e.g., 4B, 1.7B, 0.6B)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from last checkpoint")
    args = parser.parse_args()

    # Model path
    model_path = args.model_path or MODEL_PATH
    # Derive short name from path if not specified (e.g., "Qwen3-4B" -> "4B")
    if args.model_name:
        model_name = args.model_name
    else:
        dirname = os.path.basename(model_path.rstrip("/"))
        model_name = dirname.replace("Qwen3-", "") if "Qwen3-" in dirname else dirname

    # Paths
    suffix = f"_{args.limit}" if args.limit else ""
    if args.method == "sc":
        tag = f"{model_name}_sc{args.n_samples}{suffix}"
    else:
        tag = f"{model_name}_cot{suffix}"

    results_dir = os.path.join(RESULTS_DIR, model_name)
    checkpoint_path = os.path.join(results_dir, f"{tag}_checkpoint.json")
    output_path = os.path.join(results_dir, f"{tag}_results.json")
    metrics_path = os.path.join(results_dir, f"{tag}_metrics.json")

    # Load checkpoint or start fresh
    if args.resume:
        results = load_checkpoint(checkpoint_path)
        print(f"Resumed from checkpoint: {len(results)} examples completed")
    else:
        results = []

    # Load data
    test_data = load_test_data(TEST_DATA_PATH, limit=args.limit)
    print(f"Test data: {len(test_data)} examples")
    print(f"Model: {model_name} ({model_path})")

    # Load model (supports both full models and LoRA checkpoints)
    print(f"Loading model...")
    # Check if this is a LoRA checkpoint (has adapter_config.json)
    adapter_config_path = os.path.join(model_path, "adapter_config.json")
    if os.path.exists(adapter_config_path):
        # LoRA checkpoint: load base model + adapter
        from peft import PeftModel
        with open(adapter_config_path) as f:
            adapter_cfg = json.load(f)
        base_model_path = adapter_cfg.get("base_model_name_or_path", "")
        print(f"  LoRA checkpoint detected. Base model: {base_model_path}")
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_path, dtype=torch.bfloat16, device_map="auto"
        )
        model = PeftModel.from_pretrained(base_model, model_path)
        model = model.merge_and_unload()
        print(f"  LoRA adapter merged.")
    else:
        # Full model
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map="auto"
        )
    print(f"Model loaded. VRAM: {torch.cuda.max_memory_allocated()/1e9:.2f} GB\n")

    # Run evaluation
    if args.method == "cot":
        results = eval_zero_shot_cot(model, tokenizer, test_data, results, checkpoint_path)
    elif args.method == "sc":
        results = eval_self_consistency(
            model, tokenizer, test_data, results, checkpoint_path,
            n_samples=args.n_samples,
        )

    # Save final results
    save_checkpoint(results, output_path)
    print(f"\nFull results saved to {output_path}")

    # Summary
    metrics = summarize_results(results, args.method)
    metrics["model"] = model_name
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {metrics_path}")

    # Clean up checkpoint (evaluation complete)
    if os.path.exists(checkpoint_path) and len(results) == len(test_data):
        os.remove(checkpoint_path)
        print("Checkpoint removed (evaluation complete)")


if __name__ == "__main__":
    main()
