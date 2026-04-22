"""

Implements per-in-channel activation-scale migration for Llama-family decoder
blocks. Two flavors:

1. LN-fused smoothing for (input_layernorm -> q/k/v_proj) and
   (post_attention_layernorm -> gate_proj/up_proj): fuses the migration scale
   into the preceding RMSNorm weight, zero runtime cost.

2. Non-LN-fused smoothing for (o_proj, down_proj): there is no preceding norm
   to absorb `s` into, so we pre-multiply the linear's weight at apply time
   and stash `s` as a `smooth_scale` attribute on the `nn.Linear`. The
   eventual `QuantLinear.from_original_module` copies it onto the wrapped
   module and `QuantLinear.forward` divides the activation by it.

All weight/LN mutation happens BEFORE `wrap_to_quant_model` (which deletes
`nn.Linear.weight`).

Nothing in this module runs during normal quantization; it is only invoked
when `--smoothquant` is passed to `cal_kl_ppl.py`.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Union

import torch
import torch.nn as nn
from tqdm import tqdm


# -----------------------------------------------------------------------------
# Calibration: per-in-channel absmax of activations entering every nn.Linear.
# Mirrors smoothquant/calibration.py:13-51 (get_act_scales) but reads the same
# dataset loaders that cal_kl_ppl already uses.
# -----------------------------------------------------------------------------
@torch.no_grad()
def capture_act_scales(
    model: nn.Module,
    dataloader: Iterable[torch.Tensor],
    num_samples: int = 16,
) -> Dict[str, torch.Tensor]:
    """Register per-`nn.Linear` forward hooks and aggregate per-in-channel absmax.

    Args:
        model: Un-wrapped FP model (plain `nn.Linear` layers).
        dataloader: Iterable yielding token-id tensors of shape ``[1, seq]`` or
            ``[seq]``. A simple list of tensors works fine.
        num_samples: Max number of samples to iterate from ``dataloader``.

    Returns:
        ``{linear_name: absmax_tensor[in_features] (cpu, float32)}``.
    """
    model.eval()
    act_scales: Dict[str, torch.Tensor] = {}

    def _update(name: str, x: torch.Tensor) -> None:
        if isinstance(x, tuple):
            x = x[0]
        x = x.detach()
        hidden = x.shape[-1]
        cur = x.abs().reshape(-1, hidden).amax(dim=0).float().cpu()
        prev = act_scales.get(name)
        act_scales[name] = cur if prev is None else torch.max(prev, cur)

    hooks = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear) and "lm_head" not in name:
            hooks.append(
                m.register_forward_hook(
                    lambda _m, inp, _out, n=name: _update(n, inp)
                )
            )

    try:
        dev = next(model.parameters()).device
        for i, batch in enumerate(tqdm(dataloader, desc="smoothquant-calib", total=num_samples)):
            if i >= num_samples:
                break
            if batch.dim() == 1:
                batch = batch.unsqueeze(0)
            model(batch.to(dev))
    finally:
        for h in hooks:
            h.remove()

    return act_scales


# -----------------------------------------------------------------------------
# LN-fused smoothing primitive. Matches smoothquant/smooth.py:49-71.
# No LlamaRMSNorm bias, so only `ln.weight` is divided.
# -----------------------------------------------------------------------------
@torch.no_grad()
def _smooth_ln_linears(
    ln: nn.Module,
    fcs: Union[nn.Linear, Sequence[nn.Linear]],
    act_scales: torch.Tensor,
    alpha: float = 0.5,
) -> None:
    if not isinstance(fcs, (list, tuple)):
        fcs = [fcs]

    assert hasattr(ln, "weight"), "ln must expose a .weight parameter"
    for fc in fcs:
        assert isinstance(fc, nn.Linear)
        assert ln.weight.numel() == fc.in_features == act_scales.numel(), (
            f"shape mismatch: ln={ln.weight.numel()} fc_in={fc.in_features} "
            f"scales={act_scales.numel()}"
        )

    device = fcs[0].weight.device
    dtype = fcs[0].weight.dtype
    a = act_scales.to(device=device, dtype=torch.float32)

    weight_scales = torch.cat(
        [fc.weight.abs().amax(dim=0, keepdim=True).float() for fc in fcs], dim=0
    ).amax(dim=0).clamp(min=1e-5)

    s = (a.pow(alpha) / weight_scales.pow(1 - alpha)).clamp(min=1e-5).to(dtype)

    ln.weight.data.div_(s)
    # LlamaRMSNorm has no bias; be defensive in case a variant does.
    if getattr(ln, "bias", None) is not None:
        ln.bias.data.div_(s)
    for fc in fcs:
        fc.weight.data.mul_(s.view(1, -1))


# -----------------------------------------------------------------------------
# Non-LN-fused smoothing: pre-multiply the weight and stash `smooth_scale` on
# the `nn.Linear` so `QuantLinear.from_original_module` can carry it across.
# -----------------------------------------------------------------------------
@torch.no_grad()
def _smooth_linear_output(fc: nn.Linear, act_scales: torch.Tensor, alpha: float = 0.5) -> None:
    assert isinstance(fc, nn.Linear)
    assert fc.in_features == act_scales.numel()
    device = fc.weight.device
    dtype = fc.weight.dtype

    a = act_scales.to(device=device, dtype=torch.float32)
    w_scales = fc.weight.abs().amax(dim=0).float().clamp(min=1e-5)
    s = (a.pow(alpha) / w_scales.pow(1 - alpha)).clamp(min=1e-5).to(dtype)

    fc.weight.data.mul_(s.view(1, -1))
    # Plain attribute (NOT a buffer on nn.Linear). QuantLinear.from_original_module
    # picks this up via getattr. wrap_to_quant_model deletes nn.Linear.weight right
    # after wrapping, so this attribute must already have been set beforehand.
    fc.smooth_scale = s.detach().clone()


# -----------------------------------------------------------------------------
# Llama-block orchestration.
# -----------------------------------------------------------------------------
@torch.no_grad()
def smooth_llama_block(block: nn.Module, act_scales: Dict[str, torch.Tensor],
                       alpha: float = 0.5, block_name: str = "") -> None:
    """Apply both LN-fused and attach-buffer smoothing to a single Llama decoder block.

    Args:
        block: a ``LlamaDecoderLayer``-shaped module.
        act_scales: full ``{linear_name: absmax}`` dict as returned by
            ``capture_act_scales``.
        alpha: SmoothQuant alpha (0.85 is the canonical Llama value).
        block_name: fully qualified name of the block in the parent model
            (e.g. ``"model.layers.3"``) — used as the prefix when looking up
            activation scales.
    """
    prefix = f"{block_name}." if block_name else ""
    # 1) input_layernorm -> (q, k, v). All three share the same input activation,
    #    so we key on q_proj.
    qkv_scales = act_scales[f"{prefix}self_attn.q_proj"]
    _smooth_ln_linears(
        block.input_layernorm,
        [block.self_attn.q_proj, block.self_attn.k_proj, block.self_attn.v_proj],
        qkv_scales,
        alpha,
    )
    # 2) post_attention_layernorm -> (gate, up)
    gu_scales = act_scales[f"{prefix}mlp.gate_proj"]
    _smooth_ln_linears(
        block.post_attention_layernorm,
        [block.mlp.gate_proj, block.mlp.up_proj],
        gu_scales,
        alpha,
    )


@torch.no_grad()
def apply_smoothquant(model: nn.Module, act_scales: Dict[str, torch.Tensor],
                      alpha: float = 0.85) -> None:
    """Top-level entry point. Runs LN-fusion and attaches runtime buffers for
    every Llama-style decoder block in ``model``.

    Must be called on the un-wrapped FP model, BEFORE ``wrap_to_quant_model``.
    """
    try:
        from transformers.models.llama.modeling_llama import LlamaDecoderLayer
    except ImportError:  # pragma: no cover
        LlamaDecoderLayer = None

    def _is_block(mod: nn.Module) -> bool:
        if LlamaDecoderLayer is not None and isinstance(mod, LlamaDecoderLayer):
            return True
        # Duck-type fallback (e.g. Mistral, Qwen Llama-likes).
        return (
            hasattr(mod, "self_attn") and hasattr(mod, "mlp")
            and hasattr(mod.self_attn, "q_proj")
            and hasattr(mod.self_attn, "k_proj")
            and hasattr(mod.self_attn, "v_proj")
            and hasattr(mod.self_attn, "o_proj")
            and hasattr(mod.mlp, "gate_proj")
            and hasattr(mod.mlp, "up_proj")
            and hasattr(mod.mlp, "down_proj")
            and hasattr(mod, "input_layernorm")
            and hasattr(mod, "post_attention_layernorm")
        )

    blocks: List[tuple] = [(n, m) for n, m in model.named_modules() if _is_block(m)]
    if not blocks:
        raise RuntimeError(
            "apply_smoothquant: no Llama-style decoder blocks found in the model."
        )

    for name, block in blocks:
        smooth_llama_block(block, act_scales, alpha=alpha, block_name=name)
        # Non-LN-fused: o_proj and down_proj.
        o_key = f"{name}.self_attn.o_proj"
        if o_key in act_scales:
            _smooth_linear_output(block.self_attn.o_proj, act_scales[o_key], alpha)
        d_key = f"{name}.mlp.down_proj"
        if d_key in act_scales:
            _smooth_linear_output(block.mlp.down_proj, act_scales[d_key], alpha)
