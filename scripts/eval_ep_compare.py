import json, re, torch
from collections import Counter
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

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

# Load test data
test_data = []
with open("data/processed/sft_test.jsonl") as f:
    for line in f:
        d = json.loads(line)
        q = d["messages"][1]["content"]
        a = d["messages"][2]["content"]
        match = re.search(r"####\s*(-?[\d,]+\.?\d*)", a)
        gt = match.group(1).replace(",", "").strip() if match else None
        test_data.append({"question": q, "ground_truth": gt})

test_sample = test_data[:200]

checkpoints = {
    "epoch1": "results/sft_gsm8k/planb_r32/checkpoint-2094",
    "epoch2": "results/sft_gsm8k/planb_r32/checkpoint-4188",
}

for name, ckpt_path in checkpoints.items():
    print(f"\n{'='*50}")
    print(f"  Evaluating: {name} ({ckpt_path})")
    print(f"{'='*50}")

    tok = AutoTokenizer.from_pretrained("./models/Qwen3-1.7B-Base")
    model = AutoModelForCausalLM.from_pretrained("./models/Qwen3-1.7B-Base", dtype=torch.bfloat16, device_map="auto")
    model = PeftModel.from_pretrained(model, ckpt_path)
    model = model.merge_and_unload()
    model.eval()

    correct = 0
    truncated = 0
    total_tokens = 0
    methods = Counter()

    for i, ex in enumerate(test_sample):
        gt_val = float(ex["ground_truth"]) if ex["ground_truth"] else None
        prompt = PROMPT_TEMPLATE.format(question=ex["question"])
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=512, temperature=0.7, top_p=0.8, top_k=20, do_sample=True)
        out_tokens = int(out.shape[1] - inputs.input_ids.shape[1])
        response = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        total_tokens += out_tokens
        if out_tokens >= 502: truncated += 1
        pred, method = extract_number(response)
        methods[method] += 1
        if pred is not None and gt_val is not None and abs(pred - gt_val) < 1e-3:
            correct += 1
        if (i+1) % 50 == 0:
            print(f"  {i+1}/200 acc={correct/(i+1)*100:.1f}% | avg_tok={total_tokens/(i+1):.0f} | trunc={truncated}", flush=True)

    print(f"\n  --- {name} Results (200 questions) ---")
    print(f"  Accuracy: {correct}/200 ({correct/200*100:.1f}%)")
    print(f"  Truncated: {truncated}")
    print(f"  Avg output tokens: {total_tokens/200:.0f}")
    print(f"  Extraction: {dict(methods)}")

    # Free GPU memory
    del model
    torch.cuda.empty_cache()
