import json, random, re
from collections import defaultdict
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("./models/Qwen3-1.7B")
SYSTEM = r"You are a helpful math tutor. Please reason step by step, and put your final answer within \boxed{}."

def extract_boxed(text):
    idx = text.rfind(r"\boxed{")
    if idx == -1:
        return None
    start = idx + len(r"\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{": depth += 1
        elif text[i] == "}": depth -= 1
        i += 1
    if depth == 0:
        return text[start:i-1].strip()
    return None

# Load raw data
print("Loading augmented_gsm8k...")
data = []
with open("data/raw/OpenMathInstruct-2/augmented_gsm8k.jsonl") as f:
    for line in f:
        data.append(json.loads(line))
print(f"Total raw: {len(data)}")

# Group by problem, pick shortest correct solution per problem
by_problem = defaultdict(list)
for ex in data:
    by_problem[ex["problem"]].append(ex)
print(f"Unique problems: {len(by_problem)}")

# Build all valid candidates (no token limit filter)
candidates = []
skipped = 0
for problem, solutions in by_problem.items():
    solutions.sort(key=lambda x: len(x["generated_solution"]))
    found = False
    for sol in solutions:
        answer = sol["expected_answer"].strip()
        boxed = extract_boxed(sol["generated_solution"])
        if boxed is not None:
            try:
                if abs(float(boxed.replace(",","")) - float(answer.replace(",",""))) < 1e-6:
                    candidates.append(sol)
                    found = True
                    break
            except:
                if boxed.strip() == answer:
                    candidates.append(sol)
                    found = True
                    break
    if not found:
        skipped += 1

print(f"Valid candidates: {len(candidates)}")
print(f"Skipped (no correct boxed answer): {skipped}")

# Token length stats
sol_lengths = [len(tok.encode(c["generated_solution"])) for c in candidates]
sol_lengths.sort()
n = len(sol_lengths)
print(f"\nSolution token lengths (no filter):")
print(f"  Mean: {sum(sol_lengths)/n:.0f}")
print(f"  P95: {sol_lengths[int(n*0.95)]}")
print(f"  P99: {sol_lengths[int(n*0.99)]}")
print(f"  Max: {sol_lengths[-1]}")
print(f"  >512: {sum(1 for l in sol_lengths if l > 512)} ({sum(1 for l in sol_lengths if l > 512)/n*100:.1f}%)")

# Shuffle and split: 67K train + 3K val = 70K
random.seed(42)
random.shuffle(candidates)

val_size = 3000
train_size = min(67000, len(candidates) - val_size)
val_data = candidates[:val_size]
train_data = candidates[val_size:val_size + train_size]
print(f"\nTrain: {len(train_data)}, Val: {len(val_data)}")

# Format and save
import os
out_dir = "data/processed_gsm8k_sft"
os.makedirs(out_dir, exist_ok=True)

for split, split_data in [("sft_train", train_data), ("sft_val", val_data)]:
    path = os.path.join(out_dir, f"{split}.jsonl")
    with open(path, "w") as f:
        for ex in split_data:
            messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": ex["problem"]},
                {"role": "assistant", "content": ex["generated_solution"]},
            ]
            d = {
                "messages": messages,
                "expected_answer": ex["expected_answer"],
                "problem_source": ex["problem_source"],
            }
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"Saved {split}: {len(split_data)} -> {path}")
