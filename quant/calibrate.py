"""Offline calibration for NVFP8-style quantization.

Default behavior: when `scale_quant` / `scale_quant_2` is set, compute the
static per-tensor Level-2 `s_of_s` buffers. Optional: when `--smooth_alpha`
is supplied, additionally capture SmoothQuant per-input-channel `act_scales`
and apply the migration before the `s_of_s` pass. The produced artifact is
the unified input to ``cal_kl_ppl.py --calib_file``.

Examples:

    # NVFP8_g32, s_of_s only (no SmoothQuant)
    python3 quant/calibrate.py \
        --model_path meta-llama/Llama-3.2-3B \
        --quant_type fp --e_bit 4 --m_bit 3 --q1_x 8 --q1_w 8 \
        --group_size 32 --scale_quant \
        --calib_dataset c4 --calib_samples 128 --calib_seqlen 2048 \
        --output experiments/pareto/results/calib/nvfp8g32_sos.pt

    # Same + SmoothQuant alpha=0.5
    python3 quant/calibrate.py ... --smooth_alpha 0.5 \
        --output experiments/pareto/results/calib/nvfp8g32_sq0.5_sos.pt
"""
import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import torch
from transformers import AutoTokenizer
from tqdm import tqdm

from cal_kl_ppl import _load_model_with_device_map, _load_testenc
from quant.utils import wrap_to_quant_model
from quant.quant_linear import QuantLinear


def parse_args():
    p = argparse.ArgumentParser(
        description="NVFP8 s_of_s calibration (optionally with SmoothQuant)."
    )
    # Model / device plumbing
    p.add_argument('--model_path', type=str, required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--max_memory', type=str, default='23GB')

    # Quant config (must match eval)
    p.add_argument('--quant_type', type=str, default='fp',
                   choices=['int', 'fp', 'deepseek_fp8'])
    p.add_argument('--q1_w', type=float, default=8)
    p.add_argument('--q1_x', type=float, default=8)
    p.add_argument('--q2_w', type=float, default=16)
    p.add_argument('--q2_g', type=float, default=16)
    p.add_argument('--q3_x', type=float, default=16)
    p.add_argument('--q3_g', type=float, default=16)
    p.add_argument('--e_bit', type=float, default=4)
    p.add_argument('--m_bit', type=int, default=3)
    p.add_argument('--group_size', type=int, default=-1)
    p.add_argument('--scale_quant', action='store_true')
    p.add_argument('--scale_quant_2', action='store_true')
    p.add_argument('--super_block_size', type=int, default=-1)
    p.add_argument('--e8_scale', action='store_true')
    p.add_argument('--e8_scale_op', type=str, default='ceil',
                   choices=['ceil', 'floor', 'round', 'ocp'])
    p.add_argument('--clip_style', type=str, default='sym',
                   choices=['sym', 'asym'])
    p.add_argument('--w_tile_size', type=int, default=128)
    p.add_argument('--rotate_dim', type=int, default=-1)
    p.add_argument('--w_quant_inplace', action='store_true',
                   help='Forced off during calibration so weights flow through fp_quant.')
    p.add_argument('--debug', action='store_true')

    # Calibration data
    p.add_argument('--calib_dataset', type=str, default='c4',
                   choices=['wikitext2', 'wikitext2_train', 'c4', 'pg19', 'pile'])
    p.add_argument('--calib_samples', type=int, default=128)
    p.add_argument('--calib_seqlen', type=int, default=2048)
    p.add_argument('--calib_reduce', type=str, default='max', choices=['max', 'mean'])
    p.add_argument('--c4_offset', type=int, default=0)
    p.add_argument('--c4_n_samples', type=int, default=128)

    # SmoothQuant (optional). When None, SmoothQuant is not performed.
    p.add_argument('--smooth_alpha', type=float, default=None,
                   help='Optional SmoothQuant migration strength α ∈ [0, 1]. '
                        'If set, act_scales are captured and migration applied '
                        'BEFORE s_of_s calibration. If omitted, only s_of_s is '
                        'calibrated.')
    p.add_argument('--smooth_calib_samples', type=int, default=None,
                   help='Sequences used for SmoothQuant act_scales capture. '
                        'Defaults to --calib_samples.')

    # Output
    p.add_argument('--output', type=str, required=True)
    return p.parse_args()


@torch.no_grad()
def run_calibration(args):
    torch.manual_seed(args.seed)

    sq_on = args.smooth_alpha is not None
    sos_on = bool(args.scale_quant or args.scale_quant_2)
    if not (sq_on or sos_on):
        raise RuntimeError(
            "nothing to calibrate: pass --scale_quant / --scale_quant_2 for "
            "s_of_s, and/or --smooth_alpha for SmoothQuant migration."
        )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=True, add_bos_token=False
    )

    if args.w_quant_inplace:
        print('[calib] forcing --w_quant_inplace off so weights flow through fp_quant')
    args.w_quant_inplace = False
    args.calib_mode = True

    model = _load_model_with_device_map(args.model_path, args.max_memory)

    testenc = _load_testenc(
        tokenizer, args.calib_dataset, args.calib_seqlen,
        c4_offset=args.c4_offset, c4_n_samples=args.c4_n_samples,
    )

    # --- Optional Stage 1: SmoothQuant act_scales + migration ---
    act_scales = {}
    sq_n_used = 0
    if sq_on:
        from quant.smoothquant import capture_act_scales, apply_smoothquant
        sq_n = args.smooth_calib_samples if args.smooth_calib_samples is not None else args.calib_samples
        sq_n = min(sq_n, testenc.shape[0])
        print(f'[smoothquant] capturing act_scales on {sq_n} {args.calib_dataset} samples '
              f'(seqlen={args.calib_seqlen})')
        sq_iter = (testenc[i:i+1] for i in range(sq_n))
        act_scales = capture_act_scales(model, dataloader=sq_iter, num_samples=sq_n)
        print(f'[smoothquant] applying migration with alpha={args.smooth_alpha}')
        apply_smoothquant(model, act_scales, alpha=args.smooth_alpha)
        sq_n_used = sq_n

    # --- Stage 2: wrap (always) + s_of_s accumulation (if applicable) ---
    wrap_to_quant_model(model, args)
    model.eval()

    x_map, w_map = {}, {}
    if sos_on:
        for _, mod in model.named_modules():
            if isinstance(mod, QuantLinear):
                mod.quant_params.calib_mode = True
                mod.quant_params.calib_reduce = args.calib_reduce

        nsamples = min(args.calib_samples, testenc.shape[0])
        print(f'[calib] accumulating s_of_s on {nsamples} samples')
        device = next(model.parameters()).device
        for i in tqdm(range(nsamples), desc='Calibrating s_of_s'):
            _ = model(testenc[i:i+1, :].to(device))

        for name, mod in model.named_modules():
            if not isinstance(mod, QuantLinear):
                continue
            if mod.x_s_of_s is not None:
                x_map[name] = mod.x_s_of_s.detach().cpu()
            if mod.w_s_of_s is not None:
                w_map[name] = mod.w_s_of_s.detach().cpu()

    # --- Pack unified artifact ---
    act_scales_cpu = {k: v.detach().cpu() for k, v in act_scales.items()}

    blob = {
        'schema_version': 2,
        'meta': {
            'model_path': args.model_path,
            'calib_dataset': args.calib_dataset,
            'calib_samples': min(args.calib_samples, testenc.shape[0]) if sos_on else 0,
            'calib_seqlen': args.calib_seqlen,
            'calib_reduce': args.calib_reduce,
            'c4_offset': args.c4_offset,
            'c4_n_samples': args.c4_n_samples,
            'quant_type': args.quant_type,
            'q1_x': args.q1_x, 'q1_w': args.q1_w,
            'e_bit': args.e_bit, 'm_bit': args.m_bit,
            'group_size': args.group_size,
            'scale_quant': args.scale_quant,
            'scale_quant_2': args.scale_quant_2,
            'super_block_size': args.super_block_size,
            'e8_scale': args.e8_scale,
            'e8_scale_op': args.e8_scale_op,
            'clip_style': args.clip_style,
            'rotate_dim': args.rotate_dim,
        },
        # smooth_alpha = None → no SmoothQuant baked into the artifact.
        'smooth_alpha': float(args.smooth_alpha) if sq_on else None,
        'smooth_calib_samples': int(sq_n_used),
        'act_scales': act_scales_cpu,
        'x_s_of_s': x_map,
        'w_s_of_s': w_map,
    }

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    torch.save(blob, args.output)
    print(f'[calib] wrote {args.output}')
    print(f'[calib] SQ={sq_on}  SOS={sos_on}  '
          f'act_scales={len(act_scales_cpu)}  '
          f'x_s_of_s={len(x_map)}  w_s_of_s={len(w_map)}')


if __name__ == '__main__':
    run_calibration(parse_args())
