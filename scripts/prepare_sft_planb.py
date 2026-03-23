"""
Prepare SFT data in Plan B prompt-completion format.
Uses <|endoftext|> as EOS, no chat template.
"""

import json, os
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("./models/Qwen3-1.7B-Base")

PROMPT_TEMPLATE = "Solve the following math problem step by step. Put your final answer within \\boxed{{}}.\n\nProblem: {question}\n\nSolution: "

in_dir = "data/processed_gsm8k_sft"
out_dir = "data/processed_gsm8k_sft_planb"
os.makedirs(out_dir, exist_ok=True)

for split in ["sft_train", "sft_val"]:
    in_path = os.path.join(in_dir, f"{split}.jsonl")
    out_path = os.path.join(out_dir, f"{split}.jsonl")

    data = []
    with open(in_path) as f:
        for line in f:
            d = json.loads(line)
            question = d["messages"][1]["content"]
            solution = d["messages"][2]["content"]

            prompt = PROMPT_TEMPLATE.format(question=question)
            completion = solution + tok.eos_token

            data.append({
                "prompt": prompt,
                "completion": completion,
                "expected_answer": d.get("expected_answer"),
            })

    with open(out_path, "w") as f:
        for d in data:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    # Stats
    full_lengths = [len(tok.encode(d["prompt"] + d["completion"])) for d in data[:2000]]
    comp_lengths = [len(tok.encode(d["completion"])) for d in data[:2000]]
    full_lengths.sort()
    comp_lengths.sort()
    n = len(full_lengths)
    print(f"{split}: {len(data)} examples")
    print(f"  Full (prompt+completion): mean={sum(full_lengths)/n:.0f}, P95={full_lengths[int(n*0.95)]}, P99={full_lengths[int(n*0.99)]}, max={full_lengths[-1]}")
    print(f"  Completion only: mean={sum(comp_lengths)/n:.0f}, P95={comp_lengths[int(n*0.95)]}, P99={comp_lengths[int(n*0.99)]}")
    print(f"  Sample prompt: {data[0]['prompt'][:200]}...")
    print(f"  Sample completion: {data[0]['completion'][:200]}...")
    print(f"  Ends with eos: {data[0]['completion'].endswith(tok.eos_token)}")
    print()
