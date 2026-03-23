"""
Batch evaluation of DAPO checkpoints on GSM8K test set.
Processes BATCH_SIZE questions in parallel for speed.
"""

import argparse, json, os, re, time, torch
from collections import Counter
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

PROMPT_TEMPLATE = "Solve the following math problem step by step. Put your final answer within \\boxed{{}}.\n\nProblem: {question}\n\nSolution: "
BOXED_MARKER = r"\boxed{"
BATCH_SIZE = 32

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

def extract_number(text):
    boxed = extract_boxed(text)
    if boxed:
        try: return float(boxed.replace(",", "")), "boxed"
        except: pass
    match = re.search(r"####\s*(-?[\d,]+\.?\d*)", text)
    if match:
        try: return float(match.group(1).replace(",", "")), "####"
        except: pass
    nums = re.findall(r"-?\d+\.?\d*", text)
    if nums:
        try: return float(nums[-1]), "last_num"
        except: pass
    return None, "no_extract"

def extract_gsm8k_answer(text):
    match = re.search(r"####\s*(-?[\d,]+\.?\d*)", text)
    if match:
        return match.group(1).replace(",", "").strip()
    return None

def answers_match(pred, gt):
    if pred is None or gt is None: return False
    return abs(pred - gt) < 1e-3

def load_gsm8k_test():
    test_path = "data/processed/sft_test.jsonl"
    if os.path.exists(test_path):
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
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main", split="test")
        test_data = []
        for ex in ds:
            gt = extract_gsm8k_answer(ex["answer"])
            test_data.append({"question": ex["question"], "ground_truth": gt})
    return test_data

SFT_ADAPTER_PATH = "results/sft_gsm8k/planb_r32/checkpoint-2094"

def eval_checkpoint(base_model_path, adapter_path, output_prefix, test_data, max_new_tokens=512):
    OUTPUT_DIR = "results/gsm8k_baseline"
    RESULTS_FILE = os.path.join(OUTPUT_DIR, f"{output_prefix}_results.json")
    METRICS_FILE = os.path.join(OUTPUT_DIR, f"{output_prefix}_metrics.json")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Loading base + SFT adapter + DAPO adapter ({adapter_path})...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    model = AutoModelForCausalLM.from_pretrained(base_model_path, dtype=torch.bfloat16, device_map="auto")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # Step 1: merge SFT adapter
    model = PeftModel.from_pretrained(model, SFT_ADAPTER_PATH)
    model = model.merge_and_unload()

    # Step 2: load DAPO adapter on top
    model = PeftModel.from_pretrained(model, adapter_path)
    model = model.merge_and_unload()
    model.eval()

    results = []
    total_time = 0
    total_tokens = 0

    for batch_start in range(0, len(test_data), BATCH_SIZE):
        batch = test_data[batch_start:batch_start + BATCH_SIZE]
        prompts = [PROMPT_TEMPLATE.format(question=ex["question"]) for ex in batch]

        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)

        t0 = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
                do_sample=True,
            )
        elapsed = time.time() - t0
        total_time += elapsed

        prompt_len = inputs.input_ids.shape[1]
        for j, ex in enumerate(batch):
            gt_str = ex["ground_truth"]
            try:
                gt_val = float(gt_str.replace(",", "")) if gt_str else None
            except:
                gt_val = None

            # Decode full output, skip special tokens
            gen_ids = outputs[j][prompt_len:].tolist()
            # Find actual length (before EOS/padding)
            eos_id = tokenizer.eos_token_id
            if eos_id in gen_ids:
                actual_len = gen_ids.index(eos_id)
            else:
                actual_len = len(gen_ids)
            response = tokenizer.decode(gen_ids, skip_special_tokens=True)
            out_tokens = actual_len
            total_tokens += out_tokens

            pred_val, extract_method = extract_number(response)
            correct = answers_match(pred_val, gt_val)

            results.append({
                "idx": batch_start + j,
                "question": ex["question"][:200],
                "ground_truth": gt_str,
                "prediction": str(pred_val) if pred_val is not None else None,
                "extract_method": extract_method,
                "correct": correct,
                "response": response,
                "output_tokens": out_tokens,
            })

        done = len(results)
        correct_so_far = sum(1 for r in results if r["correct"])
        acc = correct_so_far / done * 100
        avg_tok = total_tokens / done
        print(f"  [{output_prefix}] {done}/{len(test_data)} acc={acc:.1f}% | avg {avg_tok:.0f} tok/q | {elapsed:.1f}s/batch", flush=True)

    # Save results
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)

    total = len(results)
    correct_cnt = sum(1 for r in results if r["correct"])
    truncated = sum(1 for r in results if r["output_tokens"] >= max_new_tokens - 10)
    no_extract = sum(1 for r in results if r["prediction"] is None)
    methods = Counter(r["extract_method"] for r in results)
    peak_vram = torch.cuda.max_memory_allocated() / 1e9

    metrics = {
        "model": f"Qwen3-1.7B-Base + DAPO ({output_prefix})",
        "adapter_path": adapter_path,
        "dataset": "GSM8K test",
        "total": total,
        "accuracy": round(correct_cnt / total, 4),
        "correct": correct_cnt,
        "truncated": truncated,
        "no_extract": no_extract,
        "extraction_methods": dict(methods),
        "total_time_s": round(total_time, 1),
        "avg_time_s": round(total_time / total, 3),
        "avg_output_tokens": round(total_tokens / total),
        "peak_vram_gb": round(peak_vram, 2),
    }

    with open(METRICS_FILE, "w") as f:
        json.dump(metrics, f, indent=2)

    sep = "=" * 50
    print(f"\n{sep}")
    print(f"  {output_prefix}")
    print(f"{sep}")
    print(f"  Accuracy: {correct_cnt}/{total} ({correct_cnt/total*100:.1f}%)")
    print(f"  Truncated: {truncated}")
    print(f"  No extract: {no_extract}")
    print(f"  Avg tokens: {total_tokens/total:.0f}")
    print(f"  Total time: {total_time:.1f}s")
    print(f"  Peak VRAM: {peak_vram:.2f} GB")
    print(f"{sep}\n")

    # Free memory
    del model
    torch.cuda.empty_cache()

    return metrics

def main():
    test_data = load_gsm8k_test()
    print(f"Test set: {len(test_data)} problems, batch_size={BATCH_SIZE}\n")

    base = "./models/Qwen3-1.7B-Base"
    all_metrics = []

    for epoch in [1, 2, 3]:
        step = epoch * 1420
        ckpt = f"results/grpo/dapo_g16/checkpoint-{step}"
        prefix = f"dapo_ep{epoch}"
        m = eval_checkpoint(base, ckpt, prefix, test_data)
        all_metrics.append(m)

    # Summary
    print("\n" + "=" * 60)
    print("  DAPO Evaluation Summary")
    print("=" * 60)
    for m in all_metrics:
        name = m["model"].split("(")[-1].rstrip(")")
        print(f"  {name}: {m['correct']}/{m['total']} ({m['accuracy']*100:.1f}%) | avg {m['avg_output_tokens']} tok")
    print("=" * 60)

if __name__ == "__main__":
    main()
