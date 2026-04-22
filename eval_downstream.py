#!/usr/bin/env python3
"""
Downstream task evaluation for quantized models.

Uses lm-eval-harness to evaluate on standard benchmarks:
  - ARC-Easy, ARC-Challenge (reasoning)
  - HellaSwag (commonsense NLI)
  - WinoGrande (coreference)
  - MMLU (knowledge, 5-shot)
  - TruthfulQA (truthfulness)

Usage:
    python eval_downstream.py \
        --model_path meta-llama/Llama-3.1-8B \
        --quant_type int --q1_w 8 --q1_x 8 \
        --group_size 32 --e8_scale --e8_scale_op ceil \
        --tasks arc_easy,arc_challenge,hellaswag \
        --result_file experiments/pareto/results/downstream.csv

    # BF16 baseline (no quantization)
    python eval_downstream.py \
        --model_path meta-llama/Llama-3.1-8B \
        --tasks arc_easy,arc_challenge,hellaswag,winogrande,mmlu,truthfulqa_mc2 \
        --result_file experiments/pareto/results/downstream_baseline.csv
"""

import argparse
import json
import os
import sys
import csv

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from accelerate import infer_auto_device_map, init_empty_weights

try:
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    HAS_LM_EVAL = True
except ImportError:
    HAS_LM_EVAL = False


DEFAULT_TASKS = "arc_easy,arc_challenge,hellaswag,winogrande,truthfulqa_mc2"

TASK_TO_METRIC = {
    "arc_easy": "acc_norm",
    "arc_challenge": "acc_norm",
    "hellaswag": "acc_norm",
    "winogrande": "acc",
    "mmlu": "acc",
    "truthfulqa_mc2": "acc",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--quant_type", type=str, default="int", choices=["int", "fp"])
    p.add_argument("--q1_w", type=float, default=16)
    p.add_argument("--q1_x", type=float, default=16)
    p.add_argument("--q2_w", type=float, default=16)
    p.add_argument("--q2_g", type=float, default=16)
    p.add_argument("--q3_x", type=float, default=16)
    p.add_argument("--q3_g", type=float, default=16)
    p.add_argument("--e_bit", type=float, default=5)
    p.add_argument("--m_bit", type=int, default=2)
    p.add_argument("--group_size", type=int, default=-1)
    p.add_argument("--e8_scale", action="store_true")
    p.add_argument("--e8_scale_op", type=str, default="ceil")
    p.add_argument("--scale_quant", action="store_true")
    p.add_argument("--scale_quant_2", action="store_true")
    p.add_argument("--rotate_dim", type=int, default=-1)
    p.add_argument("--clip_style", type=str, default="sym")
    p.add_argument("--w_quant_inplace", action="store_true")
    p.add_argument("--w_tile_size", type=int, default=128)
    p.add_argument("--max_memory", type=str, default="23GB")

    p.add_argument("--calib_file", type=str, default=None,
                    help="Unified calibration artifact (.pt) from quant/calibrate.py. "
                         "Applies SmoothQuant (if present) before wrapping and "
                         "loads static s_of_s buffers after. Default None = "
                         "dynamic s_of_s, no SmoothQuant.")
    p.add_argument("--tasks", type=str, default=DEFAULT_TASKS,
                    help="Comma-separated lm-eval task names")
    p.add_argument("--num_fewshot", type=int, default=0,
                    help="Number of few-shot examples (0 for zero-shot)")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--result_file", type=str, default=None)
    p.add_argument("--exp_id", type=str, default="")
    return p.parse_args()


def load_quantized_model(args):
    """Load model and optionally wrap with quantization + calibration."""
    from quant.utils import wrap_to_quant_model, load_calibration

    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)

    block_class_name = model.model.layers[0].__class__.__name__
    num_gpus = torch.cuda.device_count()
    device_map = infer_auto_device_map(
        model,
        max_memory={i: args.max_memory for i in range(num_gpus)},
        no_split_module_classes=[block_class_name],
        verbose=False,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, trust_remote_code=True,
        device_map=device_map, torch_dtype=torch.bfloat16,
    )

    is_quantized = (args.q1_w < 16 or args.q1_x < 16)
    calib_file = getattr(args, 'calib_file', None)
    if is_quantized:
        # Unified calibration mirrors cal_kl_ppl.py. SmoothQuant must run
        # before wrap_to_quant_model (wrap deletes nn.Linear.weight); s_of_s
        # buffers are loaded after.
        if calib_file:
            blob = torch.load(calib_file, map_location='cpu', weights_only=True)
            if blob.get('schema_version') != 2:
                raise RuntimeError(
                    f"--calib_file schema_version={blob.get('schema_version')} "
                    "is not supported. Regenerate with quant/calibrate.py.")
            sa = blob.get('smooth_alpha')
            act_scales = blob.get('act_scales', {})
            if sa is not None and act_scales:
                from quant.smoothquant import apply_smoothquant
                print(f"[calib] applying SmoothQuant alpha={sa}")
                apply_smoothquant(model, act_scales, alpha=float(sa))

        wrap_to_quant_model(model, args)
        print(f"Model wrapped with quantization: type={args.quant_type}, "
              f"w={args.q1_w}bit, x={args.q1_x}bit, group={args.group_size}")

        if calib_file:
            load_calibration(model, calib_file)

    model.eval()
    return model


def evaluate_with_lm_eval(model, tokenizer, tasks, num_fewshot=0, batch_size=4):
    """Run lm-eval-harness evaluation."""
    if not HAS_LM_EVAL:
        raise ImportError(
            "lm-eval not installed. Install with: pip install lm-eval"
        )

    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size)

    task_list = [t.strip() for t in tasks.split(",")]
    results = lm_eval.simple_evaluate(
        model=lm,
        tasks=task_list,
        num_fewshot=num_fewshot,
        batch_size=batch_size,
    )

    # Extract scores
    scores = {}
    for task_name in task_list:
        if task_name in results["results"]:
            task_results = results["results"][task_name]
            metric_key = TASK_TO_METRIC.get(task_name, "acc")
            # lm-eval v0.4+ uses "acc,none" format
            for key in [metric_key, f"{metric_key},none", f"acc,none", "acc"]:
                if key in task_results:
                    scores[task_name] = task_results[key]
                    break
            if task_name not in scores:
                # Fallback: take first numeric value
                for k, v in task_results.items():
                    if isinstance(v, (int, float)) and "stderr" not in k:
                        scores[task_name] = v
                        break

    return scores, results


def evaluate_without_lm_eval(model, tokenizer, args):
    """Fallback evaluation using simple PPL on multiple datasets."""
    print("WARNING: lm-eval not installed. Running PPL-only evaluation.")
    print("Install lm-eval for proper downstream benchmarks: pip install lm-eval")

    sys.path.insert(0, os.path.dirname(__file__))
    from eval.data import get_wikitext2_test

    from cal_kl_ppl import evaluate_ppl_and_kl
    scores = {}
    for dataset in ["wikitext2"]:
        ppl, loss, kl = evaluate_ppl_and_kl(
            model_path=args.model_path,
            quant_args=args,
            tokenizer=tokenizer,
            dataset=dataset,
        )
        scores[f"{dataset}_ppl"] = ppl
        scores[f"{dataset}_kl"] = kl
    return scores, {}


if __name__ == "__main__":
    args = parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=True, add_bos_token=False
    )

    if HAS_LM_EVAL:
        model = load_quantized_model(args)
        scores, full_results = evaluate_with_lm_eval(
            model, tokenizer, args.tasks, args.num_fewshot, args.batch_size
        )
    else:
        scores, full_results = evaluate_without_lm_eval(None, tokenizer, args)

    print("\n" + "=" * 50)
    print("  Downstream Evaluation Results")
    print("=" * 50)
    for task, score in scores.items():
        print(f"  {task:25s}: {score:.4f}")
    print("=" * 50)

    if args.result_file:
        fieldnames = [
            "exp_id", "model", "quant_type", "q1_w", "q1_x",
            "group_size", "e8_scale", "e8_scale_op",
            "scale_quant", "scale_quant_2",
            "e_bit", "m_bit", "rotate_dim",
        ] + list(scores.keys())

        row = {
            "exp_id": args.exp_id,
            "model": os.path.basename(args.model_path),
            "quant_type": args.quant_type,
            "q1_w": args.q1_w,
            "q1_x": args.q1_x,
            "group_size": args.group_size,
            "e8_scale": args.e8_scale,
            "e8_scale_op": args.e8_scale_op,
            "scale_quant": args.scale_quant,
            "scale_quant_2": args.scale_quant_2,
            "e_bit": args.e_bit,
            "m_bit": args.m_bit,
            "rotate_dim": args.rotate_dim,
        }
        row.update({k: f"{v:.4f}" for k, v in scores.items()})

        write_header = not os.path.exists(args.result_file)
        os.makedirs(os.path.dirname(args.result_file), exist_ok=True)
        with open(args.result_file, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        print(f"\nResults saved to {args.result_file}")
