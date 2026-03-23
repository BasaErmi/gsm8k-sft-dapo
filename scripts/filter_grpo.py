"""
Filter GSM8K train set for GRPO - batched version.
Processes QUESTION_BATCH questions at a time, each with NUM_ROLLOUTS parallel generations.
"""

import json, os, re, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from datasets import load_dataset

BASE_MODEL = "./models/Qwen3-1.7B-Base"
ADAPTER_PATH = "./results/sft_gsm8k/planb_r32/checkpoint-2094"
NUM_ROLLOUTS = 8
QUESTION_BATCH = 8  # Process 4 questions at once
MAX_NEW_TOKENS = 512
OUTPUT_DIR = "data/grpo_filtered"
CHECKPOINT_INTERVAL = 100

PROMPT_TEMPLATE = "Solve the following math problem step by step. Put your final answer within \\boxed{{}}.\n\nProblem: {question}\n\nSolution: "
BOXED_MARKER = r"\boxed{"

def extract_boxed(text):
    idx = text.rfind(BOXED_MARKER)
    if idx == -1: return None
    start = idx + len(BOXED_MARKER)
    depth, i = 1, start
    while i < len(text) and depth > 0:
        if text[i] == "{": depth += 1
        elif text[i] == "}": depth -= 1
        i += 1
    return text[start:i-1].strip() if depth == 0 else None

def extract_gsm8k_answer(text):
    match = re.search(r"####\s*(-?[\d,]+\.?\d*)", text)
    if match:
        return match.group(1).replace(",", "").strip()
    return None

def answers_match(pred_str, gt_str):
    if pred_str is None or gt_str is None:
        return False
    try:
        return abs(float(pred_str.replace(",", "")) - float(gt_str.replace(",", ""))) < 1e-3
    except:
        return False

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    results_path = os.path.join(OUTPUT_DIR, "filter_results.json")

    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map="auto")
    model = PeftModel.from_pretrained(model, ADAPTER_PATH)
    model = model.merge_and_unload()
    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    print(f"VRAM: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")

    print("Loading GSM8K train set...")
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    ds = load_dataset("openai/gsm8k", "main", split="train")
    train_data = []
    for ex in ds:
        gt = extract_gsm8k_answer(ex["answer"])
        train_data.append({"question": ex["question"], "ground_truth": gt})
    print(f"Total questions: {len(train_data)}")

    # Resume
    results = []
    if os.path.exists(results_path):
        with open(results_path) as f:
            results = json.load(f)
        print(f"Resuming from {len(results)} done")

    start_idx = len(results)
    t0 = time.time()

    # Process in batches of QUESTION_BATCH
    for batch_start in range(start_idx, len(train_data), QUESTION_BATCH):
        batch_end = min(batch_start + QUESTION_BATCH, len(train_data))
        batch_questions = train_data[batch_start:batch_end]
        actual_batch = len(batch_questions)

        # Build all prompts: actual_batch * NUM_ROLLOUTS
        all_prompts = []
        for ex in batch_questions:
            prompt = PROMPT_TEMPLATE.format(question=ex["question"])
            all_prompts.extend([prompt] * NUM_ROLLOUTS)

        inputs = tokenizer(all_prompts, return_tensors="pt", padding=True).to(model.device)
        prompt_len = inputs.input_ids.shape[1]

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
                do_sample=True,
            )

        # Parse results per question
        for q_idx, ex in enumerate(batch_questions):
            gt = ex["ground_truth"]
            correct_count = 0
            rollout_details = []

            for r in range(NUM_ROLLOUTS):
                out_idx = q_idx * NUM_ROLLOUTS + r
                response = tokenizer.decode(outputs[out_idx][prompt_len:], skip_special_tokens=True)
                pred = extract_boxed(response)
                correct = answers_match(pred, gt)
                if correct:
                    correct_count += 1
                rollout_details.append({
                    "prediction": pred,
                    "correct": correct,
                    "tokens": int(outputs[out_idx].shape[0]) - prompt_len,
                })

            success_rate = correct_count / NUM_ROLLOUTS
            results.append({
                "idx": batch_start + q_idx,
                "question": ex["question"],
                "ground_truth": gt,
                "success_rate": success_rate,
                "correct_count": correct_count,
                "num_rollouts": NUM_ROLLOUTS,
                "rollouts": rollout_details,
            })

        # Checkpoint
        done = len(results)
        if done % CHECKPOINT_INTERVAL < QUESTION_BATCH or done >= len(train_data):
            with open(results_path, "w") as f:
                json.dump(results, f, ensure_ascii=False, indent=1)
            elapsed = time.time() - t0
            rates = [r["success_rate"] for r in results]
            easy = sum(1 for r in rates if r == 1.0)
            hard = sum(1 for r in rates if r == 0.0)
            medium = done - easy - hard
            print(f"  [{done}/{len(train_data)}] easy={easy}({easy/done*100:.0f}%) medium={medium}({medium/done*100:.0f}%) hard={hard}({hard/done*100:.0f}%) | {elapsed/done:.2f}s/q", flush=True)

    # Final save
    with open(results_path, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)

    # Stats
    total = len(results)
    rates = [r["success_rate"] for r in results]
    easy = sum(1 for r in rates if r == 1.0)
    hard = sum(1 for r in rates if r == 0.0)
    medium = total - easy - hard

    print(f"\n{'='*50}")
    print(f"  GRPO Data Filtering Results")
    print(f"{'='*50}")
    print(f"  Total: {total}")
    print(f"  Easy (100%): {easy} ({easy/total*100:.1f}%)")
    print(f"  Medium (partial): {medium} ({medium/total*100:.1f}%)")
    print(f"  Hard (0%): {hard} ({hard/total*100:.1f}%)")

    # Save filtered data (keep success_rate < 1.0)
    grpo_data = []
    for r in results:
        if r["success_rate"] < 1.0:
            grpo_data.append({
                "prompt": PROMPT_TEMPLATE.format(question=r["question"]),
                "ground_truth": r["ground_truth"],
                "success_rate": r["success_rate"],
            })

    grpo_path = os.path.join(OUTPUT_DIR, "grpo_train.jsonl")
    with open(grpo_path, "w") as f:
        for d in grpo_data:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"  GRPO training set: {len(grpo_data)} questions")
    print(f"  Saved to: {grpo_path}")

    # Breakdown
    buckets = {}
    for r in rates:
        key = f"{int(r*100)}%"
        buckets[key] = buckets.get(key, 0) + 1
    print(f"\n  Distribution:")
    for k in sorted(buckets.keys(), key=lambda x: int(x[:-1])):
        v = buckets[k]
        print(f"    {k}: {v} ({v/total*100:.1f}%)")
    print(f"{'='*50}")

if __name__ == "__main__":
    main()
