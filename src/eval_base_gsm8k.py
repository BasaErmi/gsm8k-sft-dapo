"""
Evaluate Qwen3-1.7B-Base on GSM8K test set (1,319 problems).
Two experiments:
  1. Zero-shot: direct question
  2. CoT: with "Let's think step by step" prompt

Saves full per-problem results + summary metrics for each.
Supports checkpoint/resume.
"""

import json, os, re, time, torch
from collections import Counter
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "./models/Qwen3-1.7B-Base"
MAX_NEW_TOKENS = 512
CHECKPOINT_INTERVAL = 50
OUTPUT_DIR = "results/gsm8k_baseline"

# ========== Answer extraction ==========

BOXED_MARKER = r"\boxed{"

def extract_boxed(text):
    if "</think>" in text:
        text = text.split("</think>")[-1]
    idx = text.rfind(BOXED_MARKER)
    if idx == -1:
        return None
    start = idx + len(BOXED_MARKER)
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{": depth += 1
        elif text[i] == "}": depth -= 1
        i += 1
    if depth == 0:
        return text[start:i-1].strip()
    return None

def extract_gsm8k_answer(text):
    match = re.search(r"####\s*(-?[\d,]+\.?\d*)", text)
    if match:
        return match.group(1).replace(",", "").strip()
    return None

def extract_number(text):
    # Try boxed
    boxed = extract_boxed(text)
    if boxed is not None:
        try:
            return float(boxed.replace(",", "")), "boxed"
        except:
            pass

    # Try ####
    gsm = extract_gsm8k_answer(text)
    if gsm is not None:
        try:
            return float(gsm), "####"
        except:
            pass

    # Fallback: last number
    numbers = re.findall(r"-?\d+\.?\d*", text)
    if numbers:
        try:
            return float(numbers[-1]), "last_num"
        except:
            pass

    return None, "no_extract"

def answers_match(pred, gt):
    if pred is None or gt is None:
        return False
    return abs(pred - gt) < 1e-3

# ========== Load test data ==========

def load_gsm8k_test():
    test_path = "data/processed/sft_test.jsonl"
    if os.path.exists(test_path):
        print(f"Loading from {test_path}...")
        test_data = []
        with open(test_path) as f:
            for line in f:
                d = json.loads(line)
                question = d["messages"][1]["content"]
                answer_text = d["messages"][2]["content"]
                gt = extract_gsm8k_answer(answer_text)
                if gt is None:
                    nums = re.findall(r"-?\d+\.?\d*", answer_text)
                    gt = nums[-1] if nums else None
                test_data.append({"question": question, "ground_truth": gt})
    else:
        print("Loading GSM8K test from datasets...")
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main", split="test")
        test_data = []
        for ex in ds:
            gt = extract_gsm8k_answer(ex["answer"])
            test_data.append({"question": ex["question"], "ground_truth": gt})
    return test_data

# ========== Eval runner ==========

def run_eval(model, tokenizer, test_data, experiment_name, prompt_template):
    results_file = os.path.join(OUTPUT_DIR, f"{experiment_name}_results.json")
    metrics_file = os.path.join(OUTPUT_DIR, f"{experiment_name}_metrics.json")

    # Check for checkpoint
    results = []
    if os.path.exists(results_file):
        with open(results_file) as f:
            results = json.load(f)
        print(f"  Resuming from checkpoint: {len(results)} already done")

    total_time = 0
    total_tokens = 0
    start_idx = len(results)

    for i in range(start_idx, len(test_data)):
        ex = test_data[i]
        question = ex["question"]
        gt_str = ex["ground_truth"]
        try:
            gt_val = float(gt_str.replace(",", "")) if gt_str else None
        except:
            gt_val = None

        # Build prompt
        prompt = prompt_template.format(question=question)

        # Try chat template first, fallback to raw
        try:
            messages = [{"role": "user", "content": prompt}]
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=False
            )
        except:
            text = prompt + "\n\n"

        inputs = tokenizer(text, return_tensors="pt").to(model.device)

        t0 = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
                do_sample=True,
            )
        elapsed = time.time() - t0

        response = tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True
        )
        out_tokens = int(outputs.shape[1] - inputs.input_ids.shape[1])
        total_time += elapsed
        total_tokens += out_tokens

        pred_val, extract_method = extract_number(response)
        correct = answers_match(pred_val, gt_val)

        results.append({
            "idx": i,
            "question": question[:200],
            "ground_truth": gt_str,
            "prediction": str(pred_val) if pred_val is not None else None,
            "extract_method": extract_method,
            "correct": correct,
            "response": response,
            "output_tokens": out_tokens,
            "time_s": round(elapsed, 2),
        })

        # Checkpoint
        if (i + 1) % CHECKPOINT_INTERVAL == 0:
            with open(results_file, "w") as f:
                json.dump(results, f, ensure_ascii=False, indent=1)
            done = len(results)
            correct_so_far = sum(1 for r in results if r["correct"])
            acc = correct_so_far / done * 100
            tps = total_tokens / total_time if total_time > 0 else 0
            print(f"  [{experiment_name}] {done}/{len(test_data)} acc={acc:.1f}% | {tps:.1f} tok/s | avg {total_time/done:.1f}s/q", flush=True)

    # Final save
    with open(results_file, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)

    # Compute metrics
    total = len(results)
    correct_cnt = sum(1 for r in results if r["correct"])
    truncated = sum(1 for r in results if r["output_tokens"] >= MAX_NEW_TOKENS - 10)
    no_extract = sum(1 for r in results if r["prediction"] is None)
    methods = Counter(r["extract_method"] for r in results)
    avg_tokens = total_tokens / total if total > 0 else 0
    peak_vram = torch.cuda.max_memory_allocated() / 1e9

    metrics = {
        "model": "Qwen3-1.7B-Base",
        "experiment": experiment_name,
        "dataset": "GSM8K test",
        "total": total,
        "max_new_tokens": MAX_NEW_TOKENS,
        "accuracy": round(correct_cnt / total, 4),
        "correct": correct_cnt,
        "truncated": truncated,
        "no_extract": no_extract,
        "extraction_methods": dict(methods),
        "total_time_s": round(total_time, 1),
        "avg_time_s": round(total_time / total, 2) if total > 0 else 0,
        "avg_output_tokens": round(avg_tokens),
        "throughput_tps": round(total_tokens / total_time, 1) if total_time > 0 else 0,
        "peak_vram_gb": round(peak_vram, 2),
    }

    with open(metrics_file, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n  {'='*50}")
    print(f"  {experiment_name}")
    print(f"  {'='*50}")
    print(f"  Accuracy: {correct_cnt}/{total} ({correct_cnt/total*100:.1f}%)")
    print(f"  Truncated: {truncated}")
    print(f"  No extract: {no_extract}")
    print(f"  Extraction: {dict(methods)}")
    print(f"  Avg time: {total_time/total:.2f}s/q")
    print(f"  Throughput: {total_tokens/total_time:.1f} tok/s")
    print(f"  Peak VRAM: {peak_vram:.2f} GB")
    print(f"  {'='*50}\n")

    return metrics

# ========== Main ==========

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading Qwen3-1.7B-Base...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map="auto"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"VRAM after load: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")

    test_data = load_gsm8k_test()
    print(f"Test set: {len(test_data)} problems\n")

    # ===== Experiment 1: Zero-shot =====
    print("=" * 60)
    print("  Experiment 1: Zero-shot (direct question)")
    print("=" * 60)
    zeroshot_prompt = "{question}"
    run_eval(model, tokenizer, test_data, "base_zeroshot", zeroshot_prompt)

    # ===== Experiment 2: CoT prompting =====
    print("=" * 60)
    print("  Experiment 2: CoT (Let's think step by step)")
    print("=" * 60)
    cot_prompt = "{question}\n\nLet's think step by step and put the final answer after ####."
    run_eval(model, tokenizer, test_data, "base_cot", cot_prompt)

    print("\nAll experiments complete!")

if __name__ == "__main__":
    main()
