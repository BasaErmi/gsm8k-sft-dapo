"""MATH benchmark evaluation for Qwen3 models.

Evaluates on MATH test set (stratified 1k or full 5k) with \boxed{} answer extraction.
Supports checkpoint/resume, reports accuracy by difficulty level.

Usage:
    # Baseline on stratified 1k
    python src/eval_math.py

    # Full 5k eval
    python src/eval_math.py --full

    # Custom model (e.g., LoRA checkpoint)
    python src/eval_math.py --model_path ./results/sft/final

    # Resume from checkpoint
    python src/eval_math.py --resume

    # Quick test on 20 examples
    python src/eval_math.py --limit 20
"""

import argparse
import json
import os
import re
import sys
import time
from collections import Counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ---------- Paths ----------
PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
DEFAULT_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "Qwen3-4B")
EVAL_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "processed_numina", "math_eval.jsonl")
EVAL_FULL_PATH = os.path.join(PROJECT_ROOT, "data", "processed_numina", "math_eval_full.jsonl")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "math_baseline")

CHECKPOINT_INTERVAL = 50

SYSTEM_PROMPT = (
    "You are a helpful math tutor. "
    "Please reason step by step, and put your final answer within \\boxed{}."
)


# ---------- Answer extraction & comparison ----------

def extract_boxed(text: str) -> str | None:
    """Extract content inside the last \\boxed{} from text, handling nested braces."""
    # Strip thinking block if present
    if "</think>" in text:
        text = text.split("</think>")[-1]

    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None

    start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1

    if depth == 0:
        return text[start:i - 1].strip()
    return None


def normalize_answer(ans: str) -> str:
    """Normalize a math answer string for comparison."""
    s = ans.strip()
    # Remove \text{...} wrappers
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    # Remove \mathrm{...} wrappers
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    # Remove \left and \right
    s = s.replace("\\left", "").replace("\\right", "")
    # Remove \, spacing
    s = s.replace("\\,", "")
    # Remove dollar signs
    s = s.replace("$", "")
    # Normalize whitespace
    s = re.sub(r"\s+", " ", s).strip()
    return s


def try_parse_number(s: str) -> float | None:
    """Try to parse a string as a number."""
    s = s.strip().replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def answers_match(pred: str, gt: str) -> bool:
    """Compare two answer strings. Try numeric first, then normalized string."""
    # Numeric comparison
    pred_num = try_parse_number(pred)
    gt_num = try_parse_number(gt)
    if pred_num is not None and gt_num is not None:
        return abs(pred_num - gt_num) < 1e-6

    # Normalized string comparison
    return normalize_answer(pred) == normalize_answer(gt)


# ---------- Data loading ----------

def load_eval_data(path: str, limit: int | None = None) -> list[dict]:
    with open(path) as f:
        data = [json.loads(line) for line in f]
    if limit:
        data = data[:limit]
    return data


# ---------- Checkpoint ----------

def load_checkpoint(path: str) -> list[dict]:
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return []


def save_checkpoint(results: list[dict], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


# ---------- Generation ----------

def generate_response(
    model, tokenizer, problem: str,
    temperature: float = 0.7, top_p: float = 0.8, top_k: int = 20,
    max_new_tokens: int = 2048,
) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": problem},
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
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            do_sample=True,
        )
    return tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True
    )


# ---------- Evaluation ----------

def evaluate(
    model, tokenizer, eval_data: list[dict],
    results: list[dict], checkpoint_path: str,
) -> list[dict]:
    start_idx = len(results)
    total = len(eval_data)
    print(f"Starting from example {start_idx}/{total}")

    for i in range(start_idx, total):
        ex = eval_data[i]
        problem = ex["problem"]
        gt = ex["ground_truth"]
        level = ex.get("level", "")
        subject = ex.get("type", "")

        t0 = time.time()
        response = generate_response(model, tokenizer, problem)
        elapsed = time.time() - t0

        pred = extract_boxed(response)
        correct = pred is not None and gt is not None and answers_match(pred, gt)

        results.append({
            "idx": i,
            "problem": problem[:100] + "..." if len(problem) > 100 else problem,
            "level": level,
            "type": subject,
            "ground_truth": gt,
            "prediction": pred,
            "correct": correct,
            "response": response,
            "time_s": round(elapsed, 2),
        })

        # Progress
        running_correct = sum(1 for r in results if r["correct"])
        running_acc = running_correct / len(results) * 100
        status = "O" if correct else "X"
        pred_short = (pred[:30] + "...") if pred and len(pred) > 30 else pred
        gt_short = (gt[:30] + "...") if gt and len(gt) > 30 else gt
        print(
            f"  [{i+1}/{total}] {status}  {level}  pred={pred_short}  gt={gt_short}  "
            f"acc={running_acc:.1f}%  ({elapsed:.1f}s)"
        )

        if (i + 1) % CHECKPOINT_INTERVAL == 0:
            save_checkpoint(results, checkpoint_path)
            print(f"  ** Checkpoint saved at {i+1}/{total} **")

    return results


def summarize_results(results: list[dict]) -> dict:
    """Compute summary: overall accuracy + accuracy by level."""
    total = len(results)
    correct = sum(1 for r in results if r["correct"])
    extracted = sum(1 for r in results if r["prediction"] is not None)
    total_time = sum(r["time_s"] for r in results)

    # By level
    by_level = {}
    for r in results:
        level = r["level"]
        by_level.setdefault(level, {"correct": 0, "total": 0})
        by_level[level]["total"] += 1
        if r["correct"]:
            by_level[level]["correct"] += 1

    # By subject
    by_subject = {}
    for r in results:
        subject = r["type"]
        by_subject.setdefault(subject, {"correct": 0, "total": 0})
        by_subject[subject]["total"] += 1
        if r["correct"]:
            by_subject[subject]["correct"] += 1

    # Print
    print("\n" + "=" * 60)
    print(f"  MATH Evaluation Results")
    print("=" * 60)
    print(f"  Overall accuracy: {correct}/{total} = {correct/total*100:.2f}%")
    print(f"  Extraction rate:  {extracted}/{total} = {extracted/total*100:.1f}%")
    print(f"  Total time: {total_time:.0f}s ({total_time/60:.1f}min)")
    print(f"  Avg time/example: {total_time/total:.2f}s")
    print(f"  Peak VRAM: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")

    print(f"\n  Accuracy by Level:")
    for level in sorted(by_level.keys()):
        d = by_level[level]
        acc = d["correct"] / d["total"] * 100 if d["total"] > 0 else 0
        print(f"    {level}: {d['correct']}/{d['total']} = {acc:.1f}%")

    print(f"\n  Accuracy by Subject:")
    for subject in sorted(by_subject.keys()):
        d = by_subject[subject]
        acc = d["correct"] / d["total"] * 100 if d["total"] > 0 else 0
        print(f"    {subject}: {d['correct']}/{d['total']} = {acc:.1f}%")
    print("=" * 60)

    metrics = {
        "accuracy": round(correct / total, 4),
        "extraction_rate": round(extracted / total, 4),
        "correct": correct,
        "total": total,
        "total_time_s": round(total_time, 1),
        "avg_time_s": round(total_time / total, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "by_level": {
            level: {
                "accuracy": round(d["correct"] / d["total"], 4) if d["total"] > 0 else 0,
                "correct": d["correct"],
                "total": d["total"],
            }
            for level, d in sorted(by_level.items())
        },
        "by_subject": {
            subject: {
                "accuracy": round(d["correct"] / d["total"], 4) if d["total"] > 0 else 0,
                "correct": d["correct"],
                "total": d["total"],
            }
            for subject, d in sorted(by_subject.items())
        },
    }
    return metrics


def main():
    parser = argparse.ArgumentParser(description="MATH Benchmark Evaluation")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--model_name", type=str, default=None,
                        help="Short name for output files")
    parser.add_argument("--full", action="store_true",
                        help="Use full 5k MATH test set instead of 1k stratified")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    args = parser.parse_args()

    model_path = args.model_path or DEFAULT_MODEL_PATH
    if args.model_name:
        model_name = args.model_name
    else:
        dirname = os.path.basename(model_path.rstrip("/"))
        model_name = dirname.replace("Qwen3-", "") if "Qwen3-" in dirname else dirname

    # Data
    data_path = EVAL_FULL_PATH if args.full else EVAL_DATA_PATH
    data_tag = "full" if args.full else "1k"

    # Output paths
    suffix = f"_{args.limit}" if args.limit else ""
    tag = f"{model_name}_{data_tag}{suffix}"
    results_dir = os.path.join(RESULTS_DIR, model_name)
    checkpoint_path = os.path.join(results_dir, f"{tag}_checkpoint.json")
    output_path = os.path.join(results_dir, f"{tag}_results.json")
    metrics_path = os.path.join(results_dir, f"{tag}_metrics.json")

    print("=" * 60)
    print("  MATH Benchmark Evaluation")
    print("=" * 60)
    print(f"  Model:    {model_name} ({model_path})")
    print(f"  Dataset:  {data_tag} ({data_path})")
    print(f"  Limit:    {args.limit or 'all'}")
    print(f"  Output:   {results_dir}")
    print("=" * 60)

    # Load data
    eval_data = load_eval_data(data_path, limit=args.limit)
    print(f"\nLoaded {len(eval_data)} problems")

    # Checkpoint
    results = load_checkpoint(checkpoint_path) if args.resume else []
    if results:
        print(f"Resumed from checkpoint: {len(results)} completed")

    # Load model
    print(f"\nLoading model...")
    adapter_config_path = os.path.join(model_path, "adapter_config.json")
    if os.path.exists(adapter_config_path):
        from peft import PeftModel
        with open(adapter_config_path) as f:
            adapter_cfg = json.load(f)
        base_model_path = adapter_cfg.get("base_model_name_or_path", "")
        print(f"  LoRA checkpoint. Base: {base_model_path}")
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_path, dtype=torch.bfloat16, device_map="auto"
        )
        model = PeftModel.from_pretrained(base_model, model_path)
        model = model.merge_and_unload()
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map="auto"
        )
    print(f"  VRAM: {torch.cuda.max_memory_allocated()/1e9:.2f} GB\n")

    # Evaluate
    results = evaluate(model, tokenizer, eval_data, results, checkpoint_path)

    # Save
    save_checkpoint(results, output_path)
    print(f"\nResults saved to {output_path}")

    metrics = summarize_results(results)
    metrics["model"] = model_name
    metrics["dataset"] = data_tag
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {metrics_path}")

    if os.path.exists(checkpoint_path) and len(results) == len(eval_data):
        os.remove(checkpoint_path)


if __name__ == "__main__":
    main()
