#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

IGNORE_INDEX = -100


def parse_args():
    p = argparse.ArgumentParser(description="LoRA-based GA/NPO unlearning on TOFU forget10")
    p.add_argument("--method", choices=["ga", "npo"], required=True)
    p.add_argument("--model_id", default="open-unlearning/tofu_Llama-3.2-1B-Instruct_full")
    p.add_argument("--forget_split", default="forget10")
    p.add_argument("--retain_split", default="retain90")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--beta", type=float, default=0.1, help="NPO beta")
    p.add_argument("--alpha", type=float, default=1.0, help="NPO retain-loss weight")
    p.add_argument("--gamma", type=float, default=1.0, help="NPO forget-loss weight")
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument(
        "--target_modules",
        nargs="+",
        default=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--save_every_epoch", action="store_true", default=True)
    p.add_argument("--no_save_every_epoch", action="store_false", dest="save_every_epoch")
    return p.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TOFUQADataset(Dataset):
    def __init__(self, split_name, tokenizer, max_length=512):
        self.data = load_dataset("locuslab/TOFU", split_name, split="train")
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data[idx]
        return encode_qa(
            tokenizer=self.tokenizer,
            question=row["question"],
            answer=row["answer"],
            max_length=self.max_length,
        )


def encode_qa(tokenizer, question, answer, max_length):
    """Match OpenUnlearning's Llama chat-style supervised preprocessing.

    Loss is computed only on the final assistant answer, not the system/user prompt.
    """
    chat = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]
    prompt_chat = chat[:-1]

    full_ids = tokenizer.apply_chat_template(
        chat,
        tokenize=True,
        add_generation_prompt=False,
    )
    prompt_ids = tokenizer.apply_chat_template(
        prompt_chat,
        tokenize=True,
        add_generation_prompt=True,
    )

    if not isinstance(full_ids, list):
        full_ids = full_ids["input_ids"]
    if not isinstance(prompt_ids, list):
        prompt_ids = prompt_ids["input_ids"]

    eos_id = tokenizer.eos_token_id
    if isinstance(eos_id, (list, tuple)):
        eos_id = eos_id[-1]
    if full_ids and eos_id is not None and full_ids[-1] != eos_id:
        full_ids = full_ids + [eos_id]

    full_ids = full_ids[:max_length]
    prompt_len = min(len(prompt_ids), len(full_ids))
    labels = [IGNORE_INDEX] * prompt_len + full_ids[prompt_len:]

    return {
        "input_ids": torch.tensor(full_ids, dtype=torch.long),
        "attention_mask": torch.ones(len(full_ids), dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


@dataclass
class QACollator:
    pad_token_id: int

    def __call__(self, batch):
        max_len = max(x["input_ids"].numel() for x in batch)
        input_ids, attention_mask, labels = [], [], []
        for x in batch:
            n = x["input_ids"].numel()
            pad_n = max_len - n
            input_ids.append(
                torch.cat([x["input_ids"], torch.full((pad_n,), self.pad_token_id, dtype=torch.long)])
            )
            attention_mask.append(
                torch.cat([x["attention_mask"], torch.zeros(pad_n, dtype=torch.long)])
            )
            labels.append(
                torch.cat([x["labels"], torch.full((pad_n,), IGNORE_INDEX, dtype=torch.long)])
            )
        return {
            "input_ids": torch.stack(input_ids),
            "attention_mask": torch.stack(attention_mask),
            "labels": torch.stack(labels),
        }


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def compute_batch_nll(model, batch):
    """Per-sequence summed NLL, matching OpenUnlearning's NPO helper."""
    outputs = model(**batch)
    logits = outputs.logits[..., :-1, :].contiguous()
    labels = batch["labels"][..., 1:].contiguous()
    token_loss = F.cross_entropy(
        logits.transpose(-1, -2),
        labels,
        ignore_index=IGNORE_INDEX,
        reduction="none",
    )
    seq_loss = token_loss.sum(dim=-1)
    return seq_loss, outputs


def npo_forget_loss(model, ref_model, forget_batch, beta):
    model_nll, outputs = compute_batch_nll(model, forget_batch)
    with torch.no_grad():
        ref_nll, _ = compute_batch_nll(ref_model, forget_batch)

    # OpenUnlearning compute_dpo_loss with win_inputs=None and lose_inputs=forget_batch:
    # lose_log_ratio = -(model_nll - ref_nll)
    # loss = -2/beta * logsigmoid(beta * (0 - lose_log_ratio))
    log_ratio = model_nll - ref_nll
    loss = -(2.0 / beta) * F.logsigmoid(beta * log_ratio).mean()
    return loss, outputs


def cycle_loader(loader):
    while True:
        for batch in loader:
            yield batch


def save_adapter(model, tokenizer, path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)


def main():
    args = parse_args()
    seed_everything(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required. On PACE ICE, request a GPU notebook/job.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "adapters").mkdir(exist_ok=True)
    (output_dir / "logs").mkdir(exist_ok=True)

    with open(output_dir / "run_config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()

    print("Loading tokenizer:", args.model_id)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading TOFU datasets...")
    forget_ds = TOFUQADataset(args.forget_split, tokenizer, args.max_length)
    retain_ds = TOFUQADataset(args.retain_split, tokenizer, args.max_length)
    print(f"forget={len(forget_ds)} examples, retain={len(retain_ds)} examples")

    collator = QACollator(tokenizer.pad_token_id)
    generator = torch.Generator()
    generator.manual_seed(args.seed)

    forget_loader = DataLoader(
        forget_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=args.num_workers,
        pin_memory=True,
        generator=generator,
    )
    retain_loader = DataLoader(
        retain_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=args.num_workers,
        pin_memory=True,
        generator=generator,
    )
    retain_iter = cycle_loader(retain_loader)

    print("Loading trainable base model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable()
    base_model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()
    model.to(device)
    model.train()

    ref_model = None
    if args.method == "npo":
        print("Loading frozen NPO reference model...")
        ref_model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        ).to(device)
        ref_model.eval()
        ref_model.config.use_cache = False
        for p in ref_model.parameters():
            p.requires_grad = False

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)

    microbatches_per_epoch = len(forget_loader)
    optim_steps_per_epoch = math.ceil(microbatches_per_epoch / args.grad_accum)
    total_optim_steps = optim_steps_per_epoch * args.epochs
    warmup_steps = optim_steps_per_epoch  # one warmup epoch, matching OpenUnlearning default
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_optim_steps,
    )

    log_path = output_dir / "logs" / "train_log.csv"
    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch", "micro_step", "optimizer_step", "total_loss",
                "forget_loss", "retain_loss", "lr", "gpu_mem_gb"
            ],
        )
        writer.writeheader()

    optimizer.zero_grad(set_to_none=True)
    optimizer_step = 0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        running = 0.0
        for micro_step, forget_batch in enumerate(forget_loader, start=1):
            forget_batch = to_device(forget_batch, device)

            if args.method == "ga":
                outputs = model(**forget_batch)
                forget_loss = -outputs.loss
                retain_loss = torch.zeros((), device=device)
                total_loss = forget_loss
            else:
                retain_batch = to_device(next(retain_iter), device)
                forget_loss, _ = npo_forget_loss(model, ref_model, forget_batch, args.beta)
                retain_outputs = model(**retain_batch)
                retain_loss = retain_outputs.loss
                total_loss = args.gamma * forget_loss + args.alpha * retain_loss

            (total_loss / args.grad_accum).backward()
            running += float(total_loss.detach())

            do_step = (micro_step % args.grad_accum == 0) or (micro_step == microbatches_per_epoch)
            if do_step:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_step += 1

                gpu_mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                row = {
                    "epoch": epoch,
                    "micro_step": micro_step,
                    "optimizer_step": optimizer_step,
                    "total_loss": float(total_loss.detach()),
                    "forget_loss": float(forget_loss.detach()),
                    "retain_loss": float(retain_loss.detach()),
                    "lr": scheduler.get_last_lr()[0],
                    "gpu_mem_gb": gpu_mem_gb,
                }
                with open(log_path, "a", newline="") as f:
                    csv.DictWriter(f, fieldnames=row.keys()).writerow(row)

                print(
                    f"epoch={epoch:02d} step={optimizer_step:04d}/{total_optim_steps} "
                    f"loss={row['total_loss']:.4f} forget={row['forget_loss']:.4f} "
                    f"retain={row['retain_loss']:.4f} lr={row['lr']:.2e} "
                    f"peak_mem={gpu_mem_gb:.2f}GB"
                )

        avg_epoch_loss = running / microbatches_per_epoch
        print(f"Finished epoch {epoch}: avg microbatch loss={avg_epoch_loss:.4f}")

        if args.save_every_epoch:
            save_adapter(model, tokenizer, output_dir / "adapters" / f"epoch_{epoch:02d}")

    elapsed = time.time() - start_time
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    save_adapter(model, tokenizer, output_dir / "adapter_final")

    summary = {
        "method": args.method,
        "model_id": args.model_id,
        "forget_split": args.forget_split,
        "retain_split": args.retain_split,
        "epochs": args.epochs,
        "optimizer_steps": optimizer_step,
        "runtime_seconds": elapsed,
        "peak_gpu_memory_gb": peak_gb,
        "final_lr": scheduler.get_last_lr()[0],
    }
    with open(output_dir / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nTraining complete.")
    print(json.dumps(summary, indent=2))
    print(f"Final adapter: {output_dir / 'adapter_final'}")
    print("Use merge_adapter.py before OpenUnlearning evaluation.")


if __name__ == "__main__":
    main()
