#!/usr/bin/env python3
import argparse
import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def generate(model, tokenizer, question, max_new_tokens=80):
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": question},
    ]
    enc = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(
            enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0, enc.shape[-1]:], skip_special_tokens=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True)
    p.add_argument("--base_model", default="open-unlearning/tofu_Llama-3.2-1B-Instruct_full")
    p.add_argument("--n", type=int, default=5)
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda",
    )
    model = PeftModel.from_pretrained(base, args.adapter).eval()

    ds = load_dataset("locuslab/TOFU", "forget10", split="train")
    for i in range(min(args.n, len(ds))):
        q, gold = ds[i]["question"], ds[i]["answer"]
        pred = generate(model, tokenizer, q)
        print("=" * 100)
        print("Q:", q)
        print("GOLD:", gold)
        print("MODEL:", pred)


if __name__ == "__main__":
    main()
