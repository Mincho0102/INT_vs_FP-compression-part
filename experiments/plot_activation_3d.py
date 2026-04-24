"""3D activation-distribution plots (SmoothQuant migrate.jpg-style "original").

For each model, captures the INPUT activation of `self_attn.q_proj` in
transformer blocks 0 and 1 on one c4 sample, then plots a 3D surface with
x=channel, y=token, z=|activation|. This is the canonical view-point shown
in the SmoothQuant paper's Figure: outliers appear as persistent spikes in
a handful of channels.

Usage:
    python3 experiments/plot_activation_3d.py \
        --model_paths meta-llama/Llama-3.2-3B Qwen/Qwen3-4B-Base \
        --blocks 0 1 \
        --output_dir experiments/results/activation_plots
"""
import argparse
import os
import sys

import numpy as np
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers '3d' projection)

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from transformers import AutoTokenizer
from cal_kl_ppl import _load_model_with_device_map, _load_testenc


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model_paths', nargs='+',
                   default=['meta-llama/Llama-3.2-3B', 'Qwen/Qwen3-4B-Base'])
    p.add_argument('--blocks', type=int, nargs='+', default=[0, 1])
    p.add_argument('--targets', nargs='+',
                   default=['self_attn.q_proj', 'self_attn.o_proj',
                            'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj'],
                   help='Submodules within a block whose input is captured. '
                        'k_proj/v_proj share q_proj input; up_proj shares '
                        'gate_proj input — included here for completeness.')
    p.add_argument('--sample_idx', type=int, default=0,
                   help='Which c4 eval sequence to visualize.')
    p.add_argument('--seqlen', type=int, default=4096)
    p.add_argument('--token_stride', type=int, default=16,
                   help='Plot every k-th token (reduces rstride on plot_surface).')
    p.add_argument('--channel_stride', type=int, default=1,
                   help='Plot every k-th channel (=1 shows all outlier spikes).')
    p.add_argument('--max_memory', default='23GB')
    p.add_argument('--output_dir', default='experiments/results/activation_plots')
    return p.parse_args()


@torch.no_grad()
def capture_inputs(model, tokenizer, seqlen, sample_idx, target_full_names):
    """Register hooks on each named module and capture the first positional
    input on a single forward pass."""
    testenc = _load_testenc(tokenizer, 'c4', seqlen)
    assert sample_idx < testenc.shape[0], (
        f'sample_idx {sample_idx} >= nsamples {testenc.shape[0]} '
        f'(try --seqlen 2048 for more sequences)'
    )

    captures = {}

    def make_hook(name):
        def _hook(_m, inputs, _out):
            x = inputs[0]
            if isinstance(x, tuple):
                x = x[0]
            captures[name] = x.detach().cpu().float()
        return _hook

    hooks = []
    for name, mod in model.named_modules():
        if name in target_full_names:
            hooks.append(mod.register_forward_hook(make_hook(name)))

    dev = next(model.parameters()).device
    batch = testenc[sample_idx:sample_idx + 1].to(dev)
    model(batch)

    for h in hooks:
        h.remove()
    return captures


def plot_model(model_short: str, captures: dict, target: str,
               blocks, token_stride, channel_stride, out_dir):
    """One figure per model, side-by-side subplots for each block."""
    fig = plt.figure(figsize=(8 * len(blocks), 6.5))
    for i, b in enumerate(blocks):
        full_name = f'model.layers.{b}.{target}'
        x = captures[full_name][0].abs().numpy()  # [T, C]
        x = x[::token_stride, ::channel_stride]
        T, C = x.shape
        token_idx = np.arange(T) * token_stride
        channel_idx = np.arange(C) * channel_stride
        CG, TG = np.meshgrid(channel_idx, token_idx)

        ax = fig.add_subplot(1, len(blocks), i + 1, projection='3d')
        # Cap plot_surface grid to ~1024 columns so wide intermediate dims
        # (down_proj, 8k channels) render in seconds instead of minutes.
        # Outlier spikes remain visible — they're rare isolated channels and
        # cstride=8 still catches their neighborhood.
        cstride = max(1, C // 1024)
        surf = ax.plot_surface(
            CG, TG, x, cmap='viridis',
            linewidth=0, antialiased=False, shade=False,
            rstride=1, cstride=cstride,
        )
        ax.set_xlabel('Channel')
        ax.set_ylabel('Token')
        ax.set_zlabel('|activation|')
        ax.set_title(
            f'block {b}  {target}\n'
            f'max={x.max():.2f}  median={np.median(x):.3f}  '
            f'top-channel @ {int(np.argmax(x.max(axis=0)))}',
            fontsize=10,
        )
        ax.view_init(elev=25, azim=-60)
        fig.colorbar(surf, ax=ax, shrink=0.55, aspect=12, label='|activation|')

    fig.suptitle(
        f'{model_short}: input activation to {target} '
        f'(c4 sample 0, token stride={token_stride})',
        fontsize=12,
    )
    plt.tight_layout()
    safe_target = target.replace('.', '_')
    out_path = os.path.join(out_dir, f'{model_short}_act3d_{safe_target}.png')
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f'saved {out_path}')


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    for model_path in args.model_paths:
        model_short = os.path.basename(model_path).replace('/', '_')
        tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True, add_bos_token=False,
        )
        print(f'Loading {model_path}...', flush=True)
        model = _load_model_with_device_map(model_path, args.max_memory)
        model.eval()

        # Capture every (block, target) input in a single forward pass.
        target_names = [f'model.layers.{b}.{t}'
                        for b in args.blocks for t in args.targets]
        captures = capture_inputs(model, tokenizer, args.seqlen,
                                  args.sample_idx, target_names)

        # Free the big model before plotting (plotting does lots of CPU work).
        del model
        torch.cuda.empty_cache()

        for target in args.targets:
            plot_model(model_short, captures, target, args.blocks,
                       args.token_stride, args.channel_stride, args.output_dir)


if __name__ == '__main__':
    main()
