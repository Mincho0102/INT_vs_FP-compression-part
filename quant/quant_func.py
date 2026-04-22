import torch
import torch.nn.functional as F



def cal_s_fp(x, Qmax, epsilon):
    dim = [-1]
    xmax = x.abs().amax(dim=dim, keepdim=True)  # shape: broadcastable to x along last dim
    mask = (xmax == 0)
    xmax_safe = xmax + epsilon * mask
    s = xmax_safe / Qmax
    return s



def fp_quant(x, bit, e_bit=4, m_bit=3, dim=-1, group_size=-1, e8_scale=False,e8_scale_op='ceil', scale_quant=False, scale_quant_2=False, super_block_size=-1, epsilon=1e-25, return_scale=False, *, s_of_s_override=None, s_of_s_accum=None):
    if bit >= 16:
        return x
    assert bit == e_bit + m_bit + 1
    # Calibration hooks: only meaningful under scale_quant / scale_quant_2.
    # Outside that branch (e8_scale or plain group scales) there is no s_of_s
    # to override/export, so we silently ignore them to keep defaults inert.
    if s_of_s_override is not None and s_of_s_accum is not None:
        raise ValueError("s_of_s_override and s_of_s_accum are mutually exclusive")
    # assert e_bit > 0 and m_bit > 0, "e_bit and m_bit must be positive"
    bias = 2 ** (e_bit - 1) - 1  if e_bit > 0 else 1
    if e_bit > 0:
        Elow = -bias  # minimum exponent (after considering bias)
        Ehigh = 2 ** (e_bit) - 1 - bias  # maximum exponent (after considering bias)
    else:
        Elow = 0
        Ehigh = 0
    Mhigh = 2 ** m_bit - 1  # maximum mantissa
    if e_bit > 0:
        if e_bit == 4 and m_bit == 3:
            Qmax = 448
        elif e_bit ==5 and m_bit ==2 :
            Qmax = 57344
        else:
            Qmax = (1 + Mhigh / (Mhigh + 1)) * (2 ** Ehigh)
    else:
        Qmax = (0 + Mhigh / (Mhigh + 1)) * (2 ** Ehigh)  # maximum representable value
    Qmin = -Qmax  # minimum representable value
    # Handle dim: transpose to make dim the last dimension
    if dim != -1 and dim != len(x.shape) - 1:
        perm = list(range(len(x.shape)))
        perm[dim], perm[-1] = perm[-1], perm[dim]
        x = x.permute(*perm)
    original_shape = x.shape
    if group_size > 0:
        new_shape = x.shape[:-1] + (-1, group_size)
        x = x.reshape(new_shape)
    
    s = cal_s_fp(x, Qmax, epsilon).to(x.dtype)
    assert (e8_scale and scale_quant) is False
    if e8_scale:
        if e8_scale_op == 'ceil':
            s = (2**(s.log2().ceil().clamp(-127, 127))).to(dtype=x.dtype)
        elif e8_scale_op == 'floor':
            s = (2**(s.log2().floor().clamp(-127, 127))).to(dtype=x.dtype)
        elif e8_scale_op == 'round':
            s = (2**(s.log2().round().clamp(-127, 127))).to(dtype=x.dtype)
        elif e8_scale_op == 'ocp':
            e8m0 = x.abs().amax(dim=dim, keepdim=True).log2().floor()-torch.tensor(Qmax, dtype=torch.float32, device=x.device).log2().floor()
            s = (2**(e8m0.clamp(-127, 127))).to(dtype=x.dtype)
        else:
            raise ValueError(f"e8_scale_op {e8_scale_op} not supported")
    if scale_quant or scale_quant_2:
        # Two-level scale quantization:
        #   Level 1: per-group scale → quantized to E4M3
        #   Level 2: global scale (scale-of-scale) → BF16 (scale_quant) or E8M0 (scale_quant_2)
        #
        # super_block_size controls Level 2 granularity:
        #   -1 = per-tensor (1 global scale for entire tensor, original behavior)
        #   >0 = per-N-groups super-block (GGUF-style, 1 global scale per N groups)
        s_flat = s.reshape(-1)  # flatten all group scales
        n_groups = s_flat.shape[0]

        if super_block_size > 0 and super_block_size < n_groups:
            # Pad to multiple of super_block_size
            pad_len = (-n_groups) % super_block_size
            if pad_len > 0:
                s_flat = F.pad(s_flat, (0, pad_len), value=1e-25)
            s_blocks = s_flat.reshape(-1, super_block_size)  # [n_superblocks, super_block_size]

            # Compute per-super-block global scale
            s_of_s_dyn = s_blocks.abs().amax(dim=-1, keepdim=True) / 448  # [n_superblocks, 1]
        else:
            # Per-tensor global scale (original behavior)
            s_of_s_dyn = s.abs().max() / 448
            s_blocks = None

        # Calibration: export just-computed dynamic s_of_s if caller provided a slot.
        if s_of_s_accum is not None:
            # Mutable list/container: write detached scalar / block tensor.
            s_of_s_accum[0] = s_of_s_dyn.detach()

        # Calibration: allow caller to substitute a pre-computed s_of_s. Per spec,
        # override is ONLY honored in the per-tensor branch (super_block_size <= 0
        # or ignored). For super-block mode the override is ignored with a clear
        # comment — the driver only collects per-tensor calibration artifacts.
        if s_of_s_override is not None and s_blocks is None:
            s_of_s = s_of_s_override.to(device=x.device, dtype=x.dtype)
        else:
            # Super-block path: override intentionally ignored (shape-dependent
            # calibration is a follow-up). Per-tensor no-override: use dynamic.
            s_of_s = s_of_s_dyn

        if scale_quant_2:
            # E8M0 quantize the global scale
            s_of_s = s_of_s.clamp(1e-25, 1e25)
            s_of_s = (2**(s_of_s.log2().ceil().clamp(-127, 127))).to(dtype=x.dtype)

        s_of_s = s_of_s.clamp(1e-25, 1e25)

        if s_blocks is not None:
            # Per-super-block: quantize block scales within each super-block
            quant_s = (s_blocks / s_of_s).clamp(max=448).to(torch.float8_e4m3fn)
            s_restored = (s_of_s * quant_s.bfloat16()).reshape(-1)[:n_groups]
            s = s_restored.reshape(s.shape)
        else:
            # Per-tensor global scale
            quant_s = (s / s_of_s).clamp(max=448).to(torch.float8_e4m3fn)
            s = s_of_s * quant_s.bfloat16()

    s = s.clamp(1e-25, 1e25)
    x = x / s
    sign, x_abs = x.sign(), x.abs()
    expo = torch.floor(torch.log2(x.abs() + epsilon))
    expo = torch.clamp(expo, min=Elow, max=Ehigh)

    is_subnormal = expo <= Elow
    # normalized number
    mantissa_norm = x_abs / (2 ** expo) - 1  # in [0, 1)
    scale_m = 2 ** m_bit
    m_frac_int = torch.round(mantissa_norm * scale_m)  # in {0, 1, ..., 2^m}
    carry = (m_frac_int >= scale_m)  # == 2^m 
    m_frac_int = torch.where(carry, torch.zeros_like(m_frac_int), m_frac_int)
    mantissa_norm_q = m_frac_int / scale_m
    expo_adj = expo + carry.to(expo.dtype)
    # ============================================================
    # subnormalized number
    expo_sub = 1 - bias
    mantissa_sub = x_abs / (2 ** expo_sub)  # in [0, 1)
    m_sub_int = torch.round(mantissa_sub * scale_m)  # in {0, ..., 2^m}
    mantissa_sub_q = m_sub_int / scale_m
    # compose
    y = torch.where(
        is_subnormal,
        sign * (2 ** expo_sub) * mantissa_sub_q,
        sign * (2 ** expo_adj) * (1 + mantissa_norm_q)
    )
    y = y.clamp(Qmin, Qmax) * s


    if group_size > 0:
        y = y.reshape(original_shape)

    # Transpose back to original shape if dim was changed
    if dim != -1 and dim != len(original_shape) - 1:
        perm_back = list(range(len(original_shape)))
        perm_back[dim], perm_back[-1] = perm_back[-1], perm_back[dim]
        y = y.permute(*perm_back)
        s = s.permute(*perm_back)

    if return_scale:
        return y, s
    return y

def print_fp_quant(e_bit=5, m_bit=2):
    assert e_bit > 0 and m_bit > 0, "e_bit and m_bit must be positive"
    bias = 2 ** (e_bit - 1) - 1  # bias value, used to map the exponent to a non-negative range
    if e_bit > 0:
        Elow = -bias  # minimum exponent (after considering bias)
        Ehigh = 2 ** (e_bit) - 1  - bias  # maximum exponent (after considering bias)
    else:
        Elow = 0
        Ehigh = 0
    Mhigh = 2 ** m_bit - 1  # maximum mantissa
    Qmax = (1 + Mhigh / (Mhigh + 1)) * (2 ** Ehigh)  # maximum representable value
    Qmin = -Qmax  # minimum representable value
    quant_data = fp_quant(torch.randn(1,4096), e_bit, m_bit)
    print(f"FP (E{e_bit}M{m_bit})Quant: Elow: {Elow}, Ehigh: {Ehigh}, Mhigh: {Mhigh}, Qmax: {Qmax}, Qmin: {Qmin}")
    print(f"unique num in  4096 number: {len(torch.unique(quant_data))}")


def deepseek_fp8_quant(x, group_size=128, epsilon=1e-25):
    """
    DeepSeek FP8 activation quantization: per-token per-128-channel (1×group_size block).
    E4M3 format with BF16 scale per group.
    Reference: DeepSeek-V3 Technical Report.
    """
    return fp_quant(
        x, bit=8, e_bit=4, m_bit=3,
        group_size=group_size,
        e8_scale=False, scale_quant=False,
        epsilon=epsilon,
    )


def deepseek_fp8_quant_weight(w, tile_size=128, epsilon=1e-25):
    """
    DeepSeek FP8 weight quantization: per-(tile_size × tile_size) tile.
    E4M3 format with one BF16 scale per 2D tile.
    Reference: DeepSeek-V3 Technical Report — per-128×128-block quantization for weights.

    Strategy: reshape each tile into a flat row so fp_quant (group_size=-1) assigns
    exactly one scale per tile.
      [M, K] → [nM, tile, nK, tile] → permute → [nM*nK, tile*tile] → fp_quant → back
    """
    assert w.dim() == 2, "deepseek_fp8_quant_weight requires a 2D weight matrix"
    M, K = w.shape
    pad_M = (-M) % tile_size
    pad_K = (-K) % tile_size
    if pad_M > 0 or pad_K > 0:
        w = F.pad(w, (0, pad_K, 0, pad_M))
    M_pad, K_pad = w.shape
    nM, nK = M_pad // tile_size, K_pad // tile_size

    # Each tile becomes one row → fp_quant with group_size=-1 gives one scale per tile
    w_flat = (
        w.reshape(nM, tile_size, nK, tile_size)
         .permute(0, 2, 1, 3)
         .reshape(nM * nK, tile_size * tile_size)
    )
    w_q_flat = fp_quant(
        w_flat, bit=8, e_bit=4, m_bit=3,
        group_size=-1,
        e8_scale=False, scale_quant=False,
        epsilon=epsilon,
    )
    w_q = (
        w_q_flat.reshape(nM, nK, tile_size, tile_size)
                .permute(0, 2, 1, 3)
                .reshape(M_pad, K_pad)
    )
    if pad_M > 0 or pad_K > 0:
        w_q = w_q[:M, :K].contiguous()
    return w_q


def int_quant(x, bit, dim=-1, group_size=-1, e8_scale=False, e8_scale_op="ceil", clip_style="sym", scale_quant=False, scale_quant_2=False, super_block_size=-1, *, s_of_s_override=None, s_of_s_accum=None):
    if bit >= 16:
        return x
    # Calibration hooks: only meaningful under scale_quant / scale_quant_2.
    # Outside that branch (e8_scale or plain group scales) there is no s_of_s
    # to override/export, so we silently ignore them to keep defaults inert.
    if s_of_s_override is not None and s_of_s_accum is not None:
        raise ValueError("s_of_s_override and s_of_s_accum are mutually exclusive")
    qmax = 2**(bit - 1) - 1
    if clip_style == "sym":
        qmin = -qmax
    elif clip_style == "asym":
        qmin = -2**(bit - 1)
    else:
        raise ValueError("clip_style must be 'sym' or 'asym'")
    if group_size < 0:
        group_size = x.shape[dim]
    # Reshape tensor to group elements
    shape = x.shape
    dim_size = shape[dim]
    if dim == -1:
        dim = len(shape)-1
    if dim_size % group_size != 0:
        raise ValueError("Dimension size must be divisible by group_size")
    num_groups = dim_size // group_size
    # Reshape to (..., num_groups, group_size, ...)
    new_shape = shape[:dim] + (num_groups, group_size) + shape[dim+1:]
    x_grouped = x.reshape(new_shape)
    # Update dim for grouped quantization
    group_dim = dim + 1 if dim >= 0 else len(new_shape) + dim
    xmax = x_grouped.abs().amax(dim=group_dim, keepdim=True)
    # quant_range = 2 * xmax
    # s = quant_range / (2**bit - 1)
    s = xmax/qmax
    assert (e8_scale and scale_quant) is False
    if e8_scale:
        if e8_scale_op == "ceil":
            s = (2**(s.log2().ceil().clamp(-127, 127))).to(dtype=x.dtype)
        elif e8_scale_op == "floor":
            s = (2**(s.log2().floor().clamp(-127, 127))).to(dtype=x.dtype)
        elif e8_scale_op == "round":
            s = (2**(s.log2().round().clamp(-127, 127))).to(dtype=x.dtype)
        elif e8_scale_op == "ocp":
            s = (2**((xmax.log2().floor()-torch.tensor(qmax, dtype=torch.float32, device=x.device).log2().floor()).clamp(-127, 127))).to(dtype=x.dtype)
        else:
            raise ValueError("e8_scale_op must be 'ceil', 'floor', 'round' or 'ocp'")
    if scale_quant or scale_quant_2:
        s_flat = s.reshape(-1)
        n_groups = s_flat.shape[0]

        if super_block_size > 0 and super_block_size < n_groups:
            pad_len = (-n_groups) % super_block_size
            if pad_len > 0:
                s_flat = F.pad(s_flat, (0, pad_len), value=1e-25)
            s_blocks = s_flat.reshape(-1, super_block_size)
            s_of_s_dyn = s_blocks.abs().amax(dim=-1, keepdim=True).float() / 448
        else:
            s_of_s_dyn = s.abs().max().float() / 448
            s_blocks = None

        # Calibration: export just-computed dynamic s_of_s if caller provided a slot.
        if s_of_s_accum is not None:
            s_of_s_accum[0] = s_of_s_dyn.detach()

        # Calibration: allow caller to substitute a pre-computed s_of_s. Override
        # is ONLY honored in the per-tensor branch (super_block_size <= 0).
        # Super-block path: override intentionally ignored.
        if s_of_s_override is not None and s_blocks is None:
            s_of_s = s_of_s_override.to(device=x.device, dtype=s_of_s_dyn.dtype)
        else:
            s_of_s = s_of_s_dyn

        if scale_quant_2:
            s_of_s = s_of_s.clamp(1e-25, 1e25)
            s_of_s = (2**(s_of_s.log2().ceil().clamp(-127, 127))).to(dtype=x.dtype)

        s_of_s = s_of_s.clamp(1e-25, 1e25)

        if s_blocks is not None:
            quant_s = (s_blocks / s_of_s).clamp(max=448).to(torch.float8_e4m3fn)
            s_restored = (s_of_s * quant_s.bfloat16()).reshape(-1)[:n_groups]
            s = s_restored.reshape(s.shape)
        else:
            quant_s = (s / s_of_s).clamp(max=448).to(torch.float8_e4m3fn)
            s = s_of_s * quant_s.bfloat16()

    s = s.clamp(1e-25, 1e25)  # avoid zero
    x_scaled = x_grouped / s
    if torch.isnan(x_scaled).any():
        print("x_scaled is nan")
        import pdb;pdb.set_trace()
    x_rounded = x_scaled.round()
    x_quant = (x_rounded.clamp(qmin, qmax) * s).reshape(shape)
    return x_quant