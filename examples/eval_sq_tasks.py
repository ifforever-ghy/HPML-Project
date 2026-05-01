import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from smoothquant.smooth import smooth_lm
from smoothquant.fake_quant import quantize_model

from lm_eval import evaluator
from lm_eval.models.huggingface import HFLM


def pick_metric(metrics, name):
    for k, v in metrics.items():
        if k == name or k.startswith(name + ","):
            return v
    return None


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--act_scales_path", type=str, default=None)

    parser.add_argument(
        "--tasks",
        type=str,
        default="hellaswag,piqa,winogrande",
    )
    parser.add_argument("--num_fewshot", type=int, default=0)
    parser.add_argument("--limit", type=float, default=None)

    parser.add_argument("--smooth", action="store_true")
    parser.add_argument("--quantize", action="store_true")

    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument(
        "--alpha_mode",
        type=str,
        default="scalar",
        choices=["scalar", "per_channel_auto"],
    )
    parser.add_argument("--alpha_min", type=float, default=0.35)
    parser.add_argument("--alpha_max", type=float, default=0.65)
    parser.add_argument("--alpha_slope", type=float, default=1.0)
    parser.add_argument("--save_alpha_path", type=str, default=None)

    parser.add_argument(
        "--weight_quant",
        type=str,
        default="per_channel",
        choices=["per_channel", "per_tensor"],
    )
    parser.add_argument(
        "--act_quant",
        type=str,
        default="per_token",
        choices=["per_token", "per_tensor"],
    )
    parser.add_argument("--quantize_bmm_input", action="store_true")

    parser.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float16", "bfloat16", "float32"],
    )
    parser.add_argument("--device_map", type=str, default="auto")
    parser.add_argument("--batch_size", type=str, default="4")
    parser.add_argument("--max_length", type=int, default=2048)

    parser.add_argument("--output_path", type=str, required=True)

    return parser.parse_args()


def main():
    args = parse_args()

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=False)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=dtype_map[args.dtype],
        device_map=args.device_map,
    )
    model.eval()

    if args.smooth:
        if args.act_scales_path is None:
            raise ValueError("--act_scales_path is required when --smooth is set.")

        act_scales = torch.load(args.act_scales_path, map_location="cpu")
        alpha_records = {} if args.save_alpha_path is not None else None

        smooth_lm(
            model,
            act_scales,
            alpha=args.alpha,
            alpha_mode=args.alpha_mode,
            alpha_min=args.alpha_min,
            alpha_max=args.alpha_max,
            alpha_slope=args.alpha_slope,
            alpha_records=alpha_records,
        )

        if args.save_alpha_path is not None:
            os.makedirs(os.path.dirname(args.save_alpha_path), exist_ok=True)
            torch.save(alpha_records, args.save_alpha_path)

    if args.quantize:
        model = quantize_model(
            model,
            weight_quant=args.weight_quant,
            act_quant=args.act_quant,
            quantize_bmm_input=args.quantize_bmm_input,
        )

    lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        backend="causal",
        batch_size=args.batch_size,
        max_length=args.max_length,
    )

    task_list = [x.strip() for x in args.tasks.split(",") if x.strip()]

    results = evaluator.simple_evaluate(
        model=lm,
        tasks=task_list,
        num_fewshot=args.num_fewshot,
        limit=args.limit,
        bootstrap_iters=0,
        log_samples=False,
    )

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)

    with open(args.output_path, "w") as f:
      json.dump(results, f, indent=2, default=str)

    print("\n=== Accuracy Summary ===")
    for task, metrics in results["results"].items():
        acc = pick_metric(metrics, "acc")
        acc_norm = pick_metric(metrics, "acc_norm")
        print(f"{task:12s} acc={acc} acc_norm={acc_norm}")

    print(f"\nSaved full results to: {args.output_path}")


if __name__ == "__main__":
    main()