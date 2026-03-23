"""
DAPO training on GSM8K using SFT Plan B checkpoint.
Uses TRL GRPOTrainer with DAPO loss (default in TRL 0.29.0).
Plain text prompt format with <|endoftext|> as EOS.
Uses pre-filtered training data (manual Dynamic Sampling).

Usage:
    python src/grpo_train.py --no_wandb
"""

import argparse
import json
import os
import re
import sys
import time

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOTrainer, GRPOConfig

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
DEFAULT_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "Qwen3-1.7B-Base")
DEFAULT_ADAPTER_PATH = os.path.join(PROJECT_ROOT, "results", "sft_gsm8k", "planb_r32", "checkpoint-2094")
DEFAULT_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "grpo_filtered", "grpo_train.jsonl")

PROMPT_TEMPLATE = "Solve the following math problem step by step. Put your final answer within \\boxed{{}}.\n\nProblem: {question}\n\nSolution: "
BOXED_MARKER = r"\boxed{"


class RealtimeLogCallback(TrainerCallback):
    """Write metrics to CSV in real-time."""
    def __init__(self, log_path):
        self.log_path = log_path
        self.f = open(log_path, "a")
        self.f.write("step,epoch,loss,reward_mean,reward_std,frac_zero_std,completion_mean_length,clip_ratio,entropy,lr\n")
        self.f.flush()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        step = state.global_step
        epoch = round(state.epoch, 4) if state.epoch else ""
        loss = logs.get("loss", "")
        reward_mean = logs.get("reward/gsm8k_reward/mean", logs.get("reward", ""))
        reward_std = logs.get("reward/gsm8k_reward/std", logs.get("reward_std", ""))
        frac_zero = logs.get("frac_reward_zero_std", "")
        comp_len = logs.get("completions/mean_length", "")
        clip_ratio = logs.get("clip_ratio/region_mean", "")
        entropy = logs.get("entropy", "")
        lr = logs.get("learning_rate", "")
        self.f.write(f"{step},{epoch},{loss},{reward_mean},{reward_std},{frac_zero},{comp_len},{clip_ratio},{entropy},{lr}\n")
        self.f.flush()

    def __del__(self):
        if hasattr(self, "f"):
            self.f.close()


def extract_boxed(text):
    idx = text.rfind(BOXED_MARKER)
    if idx == -1:
        return None
    start = idx + len(BOXED_MARKER)
    depth, i = 1, start
    while i < len(text) and depth > 0:
        if text[i] == "{": depth += 1
        elif text[i] == "}": depth -= 1
        i += 1
    return text[start:i-1].strip() if depth == 0 else None


def gsm8k_reward(completions, ground_truth, **kwargs):
    """
    Graded reward for GSM8K:
      correct (+1.0), format ok but wrong (0.0), can't extract (-0.5)
    """
    rewards = []
    for completion, gt in zip(completions, ground_truth):
        if isinstance(completion, list):
            completion = completion[-1]["content"] if completion else ""
        elif isinstance(completion, dict):
            completion = completion.get("content", "")

        pred = extract_boxed(completion)
        if pred is None:
            rewards.append(-0.5)
        else:
            try:
                pred_val = float(pred.replace(",", ""))
                gt_val = float(gt.replace(",", ""))
                if abs(pred_val - gt_val) < 1e-3:
                    rewards.append(1.0)
                else:
                    rewards.append(0.0)
            except (ValueError, TypeError):
                if pred.strip() == gt.strip():
                    rewards.append(1.0)
                else:
                    rewards.append(0.0)
    return rewards


def main():
    parser = argparse.ArgumentParser(description="DAPO Training on GSM8K")
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--adapter_path", type=str, default=DEFAULT_ADAPTER_PATH)
    parser.add_argument("--data_path", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--max_completion_length", type=int, default=512)
    parser.add_argument("--num_epochs", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_wandb", action="store_true")
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = os.path.join(PROJECT_ROOT, "results", "grpo", "dapo_g16")

    print("=" * 60)
    print("  DAPO Training (TRL GRPOTrainer)")
    print("=" * 60)
    print(f"  Model:            {args.model_path}")
    print(f"  SFT adapter:      {args.adapter_path}")
    print(f"  Data:             {args.data_path}")
    print(f"  Generations:      16 (batch_size=4)")
    print(f"  Max completion:   {args.max_completion_length}")
    print(f"  Epochs:           {args.num_epochs}")
    print(f"  Batch:            4 x {args.grad_accum} = {4 * args.grad_accum}")
    print(f"  LR:               {args.lr}")
    print(f"  Loss type:        dapo")
    print(f"  KL (beta):        0.0 (no KL)")
    print(f"  Epsilon:          0.2 / 0.28 (asymmetric clip)")
    print(f"  Mask truncated:   True")
    print(f"  Output:           {args.output_dir}")
    print("=" * 60)

    # Load filtered GRPO data
    print(f"\nLoading filtered GRPO data from {args.data_path}...")
    grpo_data = []
    with open(args.data_path) as f:
        for line in f:
            grpo_data.append(json.loads(line))
    train_dataset = Dataset.from_list(grpo_data)
    print(f"  Training set: {len(train_dataset)} questions (pre-filtered)")

    # Load model with SFT adapter merged
    print("\nLoading model + SFT adapter...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16, device_map="auto"
    )
    model = PeftModel.from_pretrained(model, args.adapter_path)
    model = model.merge_and_unload()
    print(f"  VRAM after load: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    # LoRA config for DAPO
    lora_config = LoraConfig(
        r=32,
        lora_alpha=128,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        task_type=TaskType.CAUSAL_LM,
    )

    # Real-time logging
    os.makedirs(args.output_dir, exist_ok=True)
    log_csv_path = os.path.join(args.output_dir, "train_log.csv")
    log_callback = RealtimeLogCallback(log_csv_path)

    # DAPO config
    grpo_config = GRPOConfig(
        output_dir=args.output_dir,
        # DAPO specific
        loss_type="dapo",
        beta=0.0,
        epsilon=0.2,
        epsilon_high=0.28,
        mask_truncated_completions=True,
        # Generation
        num_generations=16,
        generation_batch_size=None,
        max_completion_length=args.max_completion_length,
        temperature=0.7,
        # Training
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        bf16=True,
        gradient_checkpointing=True,
        # Logging & saving
        logging_steps=1,
        save_strategy="epoch",
        save_total_limit=4,
        seed=args.seed,
        report_to="none" if args.no_wandb else "wandb",
    )

    # Trainer
    trainer = GRPOTrainer(
        model=model,
        args=grpo_config,
        train_dataset=train_dataset,
        reward_funcs=[gsm8k_reward],
        processing_class=tokenizer,
        peft_config=lora_config,
        callbacks=[log_callback],
    )

    print(f"  Loss log: {log_csv_path}")
    print("\nStarting DAPO training...")
    t_start = time.time()
    train_result = trainer.train()
    t_elapsed = time.time() - t_start

    # Save
    final_dir = os.path.join(args.output_dir, "final")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)

    # Summary
    peak_vram = torch.cuda.max_memory_allocated() / 1e9
    summary = {
        "method": "dapo",
        "model_path": args.model_path,
        "adapter_path": args.adapter_path,
        "data_path": args.data_path,
        "loss_type": "dapo",
        "beta": 0.0,
        "epsilon": 0.2,
        "epsilon_high": 0.28,
        "mask_truncated_completions": True,
        "num_generations": 16,
        "max_completion_length": args.max_completion_length,
        "temperature": 0.7,
        "num_epochs": args.num_epochs,
        "per_device_train_batch_size": 4,
        "grad_accum": args.grad_accum,
        "learning_rate": args.lr,
        "train_runtime_min": round(t_elapsed / 60, 1),
        "peak_vram_gb": round(peak_vram, 2),
        "total_steps": trainer.state.global_step,
    }

    with open(os.path.join(args.output_dir, "training_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.output_dir, "log_history.json"), "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"  DAPO Training Complete!")
    print(f"{'=' * 60}")
    print(f"  Training time: {round(t_elapsed / 60, 1)} min")
    print(f"  Peak VRAM:     {round(peak_vram, 2)} GB")
    print(f"  Saved to:      {final_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
