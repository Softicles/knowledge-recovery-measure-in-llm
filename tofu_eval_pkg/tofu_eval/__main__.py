from __future__ import annotations

import argparse
import json

from .config import InferConfig, TemplateSpec


def main(argv=None):
    p = argparse.ArgumentParser(prog="tofu_eval")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("infer", help="stage 1 (GPU): save losses and generations")
    a.add_argument("--model", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--tokenizer")
    a.add_argument("--adapter")
    a.add_argument("--lang", default="en")
    a.add_argument("--forget-split", default="forget10")
    a.add_argument("--dtype", default="auto")
    a.add_argument("--batch-size", type=int, default=16)
    a.add_argument("--mask-policy", default="open_unlearning", choices=["open_unlearning", "clean"])
    a.add_argument("--date-string", default="10 Apr 2025")
    a.add_argument("--limit", type=int)
    a.add_argument("--label")

    b = sub.add_parser("score", help="stage 2 (CPU): compute metrics")
    b.add_argument("--run", required=True)
    b.add_argument("--reference", help="stage-1 folder of the retain model")
    b.add_argument("--perturbed-mean", default="geometric", choices=["geometric", "arithmetic"])
    b.add_argument("--allow-mismatch", action="store_true")

    args = p.parse_args(argv)
    if args.cmd == "infer":
        from .infer import run_inference
        run_inference(InferConfig(
            model_path=args.model, out_dir=args.out, lang=args.lang, forget_split=args.forget_split,
            tokenizer_path=args.tokenizer, adapter_path=args.adapter, dtype=args.dtype,
            batch_size=args.batch_size, limit=args.limit, label=args.label,
            template=TemplateSpec(date_string=args.date_string or None, mask_policy=args.mask_policy)))
        print("saved", args.out)
    else:
        from .score import score_run
        m = score_run(args.run, args.reference, args.perturbed_mean, allow_mismatch=args.allow_mismatch)
        print(json.dumps({k: v for k, v in m.items() if not isinstance(v, (dict, list))}, indent=2))


if __name__ == "__main__":
    main()
