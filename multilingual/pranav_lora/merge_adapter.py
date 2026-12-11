#!/usr/bin/env python3
import argparse
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", default="open-unlearning/tofu_Llama-3.2-1B-Instruct_full")
    p.add_argument("--adapter", required=True)
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("Loading base model...")
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    print("Loading adapter...")
    model = PeftModel.from_pretrained(base, args.adapter)
    print("Merging LoRA weights into base model...")
    merged = model.merge_and_unload()
    merged.config.use_cache = True
    merged.save_pretrained(out, safe_serialization=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    tokenizer.save_pretrained(out)
    print("Saved merged Hugging Face model to:", out)


if __name__ == "__main__":
    main()
