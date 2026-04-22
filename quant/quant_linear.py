import random
from datasets import load_dataset
import torch
import torch.nn as nn
import torch.nn.functional as F
from quant.quant_func import int_quant, fp_quant, deepseek_fp8_quant, deepseek_fp8_quant_weight
from quant.hadamard import random_hadamard_matrix, hadamard_rotate,generate_new_hadamard


class QuantParams:
    def __init__(self, config):
        self.q1_w = config.q1_w
        self.q1_x = config.q1_x
        self.q2_w = config.q2_w
        self.q2_g = config.q2_g
        self.q3_x = config.q3_x
        self.q3_g = config.q3_g
        self.group_size = config.group_size
        self.quant_type = config.quant_type
        self.e_bit = config.e_bit
        self.m_bit = config.m_bit
        self.e8_scale = config.e8_scale
        self.e8_scale_op = config.e8_scale_op
        self.rotate_dim = config.rotate_dim
        self.clip_style = config.clip_style
        self.scale_quant = config.scale_quant
        self.scale_quant_2 = config.scale_quant_2
        self.w_tile_size = getattr(config, 'w_tile_size', 128)
        self.super_block_size = getattr(config, 'super_block_size', -1)
        # --- Static s_of_s calibration ---
        # calib_mode=False + no buffers => dynamic s_of_s (default, bit-identical
        # to pre-calibration behavior). calib_mode=True => driver collects
        # running reduction (max/EMA) of dynamic s_of_s via an accumulator slot.
        # When calib_mode=False and a per-layer buffer is set, the forward path
        # uses it as a static s_of_s_override. These attrs are transient per-call
        # slots populated by QuantLinear._bind_calib; keeping them on
        # QuantParams lets the autograd.Function subclasses read them without
        # any signature change.
        self.calib_mode = getattr(config, 'calib_mode', False)
        self.calib_reduce = getattr(config, 'calib_reduce', 'max')
        self.x_s_of_s_override = None
        self.w_s_of_s_override = None
        self.x_s_of_s_accum = None
        self.w_s_of_s_accum = None



class IntQuantLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, quant_params, rotate_h=None):
        # Forward quantization. Calibration hooks pass through via quant_params
        # attributes that QuantLinear._bind_calib populates before .apply(...).
        quantized_x = int_quant(x, quant_params.q1_x, group_size=quant_params.group_size,e8_scale=quant_params.e8_scale, e8_scale_op=quant_params.e8_scale_op, clip_style=quant_params.clip_style, scale_quant=quant_params.scale_quant, scale_quant_2=quant_params.scale_quant_2, super_block_size=quant_params.super_block_size, s_of_s_override=quant_params.x_s_of_s_override, s_of_s_accum=quant_params.x_s_of_s_accum)
        quantized_weight = int_quant(weight, quant_params.q1_w, group_size=quant_params.group_size, e8_scale=quant_params.e8_scale, e8_scale_op=quant_params.e8_scale_op, clip_style=quant_params.clip_style, scale_quant=quant_params.scale_quant, scale_quant_2=quant_params.scale_quant_2, super_block_size=quant_params.super_block_size, s_of_s_override=quant_params.w_s_of_s_override, s_of_s_accum=quant_params.w_s_of_s_accum)
        out = F.linear(quantized_x, quantized_weight, bias)
        
        # Save for backward pass
        ctx.save_for_backward(x, weight, bias, quantized_weight, quantized_x, rotate_h)
        ctx.quant_params = quant_params
        return out

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, bias, quantized_weight, quantized_x, rotate_h = ctx.saved_tensors
        quant_params = ctx.quant_params
        
        quantized_grad_output =  int_quant(grad_output, quant_params.q2_g, group_size=quant_params.group_size, e8_scale=quant_params.e8_scale, e8_scale_op=quant_params.e8_scale_op, clip_style=quant_params.clip_style, scale_quant=quant_params.scale_quant, scale_quant_2=quant_params.scale_quant_2)
        quantized_weight_t = int_quant(weight.t(), quant_params.q2_w, group_size=quant_params.group_size, e8_scale=quant_params.e8_scale, e8_scale_op=quant_params.e8_scale_op, clip_style=quant_params.clip_style, scale_quant=quant_params.scale_quant, scale_quant_2=quant_params.scale_quant_2)
        grad_input = F.linear(quantized_grad_output, quantized_weight_t)
        quantized_grad_output_t =  int_quant(grad_output.transpose(1,2), quant_params.q3_g, e8_scale=quant_params.e8_scale, e8_scale_op=quant_params.e8_scale_op, clip_style=quant_params.clip_style, scale_quant=quant_params.scale_quant, scale_quant_2=quant_params.scale_quant_2)
        quantized_x =  int_quant(x, bits=quant_params.q3_x, dim=1, group_size=quant_params.group_size, e8_scale=quant_params.e8_scale, e8_scale_op=quant_params.e8_scale_op, clip_style=quant_params.clip_style, scale_quant=quant_params.scale_quant, scale_quant_2=quant_params.scale_quant_2)
        grad_weight = torch.matmul(quantized_grad_output_t, quantized_x)
        grad_weight = grad_weight.sum(dim=0)
        grad_bias = quantized_grad_output.sum(0) if bias is not None else None
        
        return grad_input, grad_weight, grad_bias, None, None, None

class FPQuantLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, quant_params, rotate_h=None):
        # Forward quantization. Calibration hooks pass through via quant_params
        # attributes that QuantLinear._bind_calib populates before .apply(...).
        quantized_x = fp_quant(x, quant_params.q1_x, quant_params.e_bit, quant_params.m_bit, group_size=quant_params.group_size, e8_scale=quant_params.e8_scale, e8_scale_op=quant_params.e8_scale_op, scale_quant=quant_params.scale_quant, scale_quant_2=quant_params.scale_quant_2, super_block_size=quant_params.super_block_size, s_of_s_override=quant_params.x_s_of_s_override, s_of_s_accum=quant_params.x_s_of_s_accum)
        quantized_weight = fp_quant(weight, quant_params.q1_w, quant_params.e_bit, quant_params.m_bit, group_size=quant_params.group_size, e8_scale=quant_params.e8_scale, e8_scale_op=quant_params.e8_scale_op, scale_quant=quant_params.scale_quant, scale_quant_2=quant_params.scale_quant_2, super_block_size=quant_params.super_block_size, s_of_s_override=quant_params.w_s_of_s_override, s_of_s_accum=quant_params.w_s_of_s_accum)
        out = F.linear(quantized_x, quantized_weight, bias)
        
        # Save for backward pass
        ctx.save_for_backward(x, weight, bias, quantized_x, rotate_h)
        ctx.quant_params = quant_params
        return out

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, bias, quantized_x, rotate_h = ctx.saved_tensors
        quant_params = ctx.quant_params
        
        # Backward quantization
        # Calculate grad_input: quantized_grad_output @ quantized_weight
        # if rotate_h is not None:
        #     quantized_grad_output =  fp_quant(hadamard_rotate(grad_output,rotate_h), quant_params.q2_g, quant_params.e_bit, quant_params.m_bit, stochastic=quant_params.stochastic, group_size=quant_params.group_size)
        #     quantized_weight_t = fp_quant(hadamard_rotate(weight.t(),rotate_h), quant_params.q2_w, quant_params.e_bit, quant_params.m_bit, group_size=quant_params.group_size)
        # else:
        quantized_grad_output =  fp_quant(grad_output, quant_params.q2_g, quant_params.e_bit, quant_params.m_bit,group_size=quant_params.group_size, e8_scale=quant_params.e8_scale, e8_scale_op=quant_params.e8_scale_op, scale_quant=quant_params.scale_quant, scale_quant_2=quant_params.scale_quant_2)
        quantized_weight_t = fp_quant(weight.t(), quant_params.q2_w, quant_params.e_bit, quant_params.m_bit, group_size=quant_params.group_size, e8_scale=quant_params.e8_scale, e8_scale_op=quant_params.e8_scale_op, scale_quant=quant_params.scale_quant, scale_quant_2=quant_params.scale_quant_2)
        grad_input = F.linear(quantized_grad_output, quantized_weight_t)
        # Calculate grad_weight: quantized_grad_output^T @ quantized_x
        # if rotate_h is not None:
        #     quantized_grad_output_t =  fp_quant(hadamard_rotate(grad_output.transpose(1,2),rotate_h), quant_params.q3_g, quant_params.e_bit, quant_params.m_bit, stochastic=quant_params.stochastic, group_size=quant_params.group_size)
        #     quantized_x =  fp_quant(hadamard_rotate(x.transpose(1,2),rotate_h).transpose(1,2), quant_params.q3_x, quant_params.e_bit, quant_params.m_bit, dim=[1], group_size=quant_params.group_size)
        # else:
        quantized_grad_output_t =  fp_quant(grad_output.transpose(1,2), quant_params.q3_g, quant_params.e_bit, quant_params.m_bit, group_size=quant_params.group_size, e8_scale=quant_params.e8_scale, e8_scale_op=quant_params.e8_scale_op, scale_quant=quant_params.scale_quant, scale_quant_2=quant_params.scale_quant_2)
        quantized_x =  fp_quant(x, quant_params.q3_x, quant_params.e_bit, quant_params.m_bit, dim=1, group_size=quant_params.group_size, e8_scale=quant_params.e8_scale, e8_scale_op=quant_params.e8_scale_op, scale_quant=quant_params.scale_quant, scale_quant_2=quant_params.scale_quant_2)
        grad_weight = torch.matmul(quantized_grad_output_t, quantized_x)
        grad_weight = grad_weight.sum(dim=0)

        # If bias exists, calculate grad_bias
        grad_bias = quantized_grad_output.sum(0) if bias is not None else None
        
        return grad_input, grad_weight, grad_bias, None, None, None



class DeepSeekFP8QuantLinearFunction(torch.autograd.Function):
    """
    DeepSeek fine-grained FP8 (E4M3, per-1×group_size block, BF16 scale).
    Inference: quantizes both activations and weights with group_size-element blocks.
    Training backward: matches the same FP8 scheme for gradients.
    """
    @staticmethod
    def forward(ctx, x, weight, bias, quant_params, rotate_h=None):
        act_gs = quant_params.group_size if quant_params.group_size > 0 else 128
        w_ts = quant_params.w_tile_size  # default 128
        # Activation: per-token per-128-channel (1D group)
        quantized_x = deepseek_fp8_quant(x, group_size=act_gs)
        # Weight: per-128×128-tile (2D tile)
        quantized_weight = deepseek_fp8_quant_weight(weight, tile_size=w_ts)
        out = F.linear(quantized_x, quantized_weight, bias)
        ctx.save_for_backward(x, weight, bias, rotate_h)
        ctx.quant_params = quant_params
        return out

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, bias, rotate_h = ctx.saved_tensors
        quant_params = ctx.quant_params
        act_gs = quant_params.group_size if quant_params.group_size > 0 else 128
        w_ts = quant_params.w_tile_size

        quantized_grad_output = deepseek_fp8_quant(grad_output, group_size=act_gs)
        # weight.t() is still 2D → 2D tile quantization
        quantized_weight_t = deepseek_fp8_quant_weight(weight.t(), tile_size=w_ts)
        grad_input = F.linear(quantized_grad_output, quantized_weight_t)

        quantized_grad_output_t = deepseek_fp8_quant(grad_output.transpose(1, 2), group_size=act_gs)
        quantized_x = deepseek_fp8_quant(x, group_size=act_gs)
        grad_weight = torch.matmul(quantized_grad_output_t, quantized_x).sum(dim=0)

        grad_bias = quantized_grad_output.sum(0) if bias is not None else None
        return grad_input, grad_weight, grad_bias, None, None


class QuantLinear(nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        config,
        bias=False,
        dtype=torch.float32,
        device='cuda'
    ):
        super(QuantLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features).to(dtype=dtype, device=device))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features).to(dtype=dtype, device=device))
        else:
            self.register_parameter('bias', None)
        
        # Get quantization parameters from config
        self.quant_params = QuantParams(config)
        if self.quant_params.rotate_dim > 0:
            # self.rotate_h =  random_hadamard_matrix(self.quant_params.rotate_dim,device).to(dtype=dtype)
            rotate_h =  random_hadamard_matrix(self.quant_params.rotate_dim,device).to(dtype=dtype)
            new_rotate_h = generate_new_hadamard(rotate_h)
            self.rotate_h = new_rotate_h
        else:
            self.rotate_h = None

        # SmoothQuant runtime buffer. Populated by from_original_module when
        # the source nn.Linear has a smooth_scale attribute set by
        # quant.smoothquant.apply_smoothquant (non-fusible o_proj/down_proj).
        # Default None keeps the forward path bit-identical to pre-SmoothQuant.
        self.register_buffer("smooth_scale", None, persistent=False)

        # Static s_of_s calibration buffers. Non-persistent so they don't
        # pollute state_dict for existing checkpoints. Default None = dynamic
        # s_of_s (original behavior). Only forward paths are wired (activation
        # + weight); backward calibration is out of scope for this inference
        # codebase.
        self.register_buffer("x_s_of_s", None, persistent=False)
        self.register_buffer("w_s_of_s", None, persistent=False)

    def _bind_calib(self):
        """Bind per-layer calibration state onto self.quant_params so the
        autograd.Function subclasses can forward it into fp_quant / int_quant
        without any apply() signature change. Must be called right before
        Function.apply(...).

        Three modes (mapping to the design table):
          * calib_mode=False, no buffer set  => override=None, accum=None
            (dynamic s_of_s, bit-identical to pre-calibration code).
          * calib_mode=False, buffer set     => override=buffer, accum=None
            (inference with static s_of_s).
          * calib_mode=True                  => override=None, accum=[None]
            (driver mode: kernel computes dynamic s_of_s and writes it into
            the slot; QuantLinear._reduce_calib merges it into the buffer).
        """
        qp = self.quant_params
        if qp.calib_mode:
            qp.x_s_of_s_override = None
            qp.w_s_of_s_override = None
            qp.x_s_of_s_accum = [None]
            qp.w_s_of_s_accum = [None]
        else:
            qp.x_s_of_s_override = self.x_s_of_s
            qp.w_s_of_s_override = self.w_s_of_s
            qp.x_s_of_s_accum = None
            qp.w_s_of_s_accum = None

    def _reduce_calib(self):
        """Fold the just-observed dynamic s_of_s from the accumulator slots
        into the persistent-per-layer buffers using calib_reduce ('max' or
        'mean'/EMA). No-op when the corresponding accum slot is None or empty.
        """
        qp = self.quant_params
        reduce_op = qp.calib_reduce
        for buf_name, accum_name in (("x_s_of_s", "x_s_of_s_accum"),
                                     ("w_s_of_s", "w_s_of_s_accum")):
            accum = getattr(qp, accum_name, None)
            if accum is None:
                continue
            new = accum[0]
            if new is None:
                continue
            new = new.detach()
            cur = getattr(self, buf_name)
            if cur is None:
                # register_buffer overwrites the existing None entry.
                self.register_buffer(buf_name, new.clone(), persistent=False)
            else:
                cur = cur.to(device=new.device, dtype=new.dtype)
                if reduce_op == "max":
                    merged = torch.maximum(cur, new)
                else:  # simple EMA
                    merged = 0.5 * cur + 0.5 * new
                # In-place copy keeps the registered buffer identity.
                cur.copy_(merged)

    def __repr__(self) -> str:
            # SmoothQuant tag is appended at the end so existing repr-prefix
            # matchers keep working when smooth_scale is None (flags-off case).
            sq_tag = ", smoothquant=True" if self.smooth_scale is not None else ""
            if self.quant_params.quant_type == "fp":
                return (
                    f"{self.__class__.__name__}("
                    f"in_features={self.in_features}, "
                    f"out_features={self.out_features}, "
                    f"bias={self.bias is not None},"
                    f"quant_type={self.quant_params.quant_type}, "
                    f"x_bit={self.quant_params.q1_x}, "
                    f"w_bit={self.quant_params.q1_w}, "
                    f"e_bit={self.quant_params.e_bit}, "
                    f"m_bit={self.quant_params.m_bit}, "
                    f"group_size={self.quant_params.group_size}, "
                    f"e8_scale={self.quant_params.e8_scale}, "
                    f"rotate_dim={self.quant_params.rotate_dim}"
                    f"{sq_tag})"
                )
            elif self.quant_params.quant_type == "deepseek_fp8":
                act_gs = self.quant_params.group_size if self.quant_params.group_size > 0 else 128
                return (
                    f"{self.__class__.__name__}("
                    f"in_features={self.in_features}, "
                    f"out_features={self.out_features}, "
                    f"bias={self.bias is not None}, "
                    f"quant_type=deepseek_fp8(E4M3), "
                    f"act_group_size={act_gs}, "
                    f"w_tile_size={self.quant_params.w_tile_size}x{self.quant_params.w_tile_size}, "
                    f"rotate_dim={self.quant_params.rotate_dim}"
                    f"{sq_tag})"
                )
            else:
                return (
                    f"{self.__class__.__name__}("
                    f"in_features={self.in_features}, "
                    f"out_features={self.out_features}, "
                    f"bias={self.bias is not None},"
                    f"quant_type={self.quant_params.quant_type}, "
                    f"x_bit={self.quant_params.q1_x}, "
                    f"w_bit={self.quant_params.q1_w}, "
                    f"group_size={self.quant_params.group_size}, "
                    f"e8_scale={self.quant_params.e8_scale}, "
                    f"rotate_dim={self.quant_params.rotate_dim}"
                    f"{sq_tag})"
                )
    @classmethod
    def from_original_module(cls, original_module: nn.Linear, config):
        """     
        Args:
            cls: The class itself (QuantLinear).
            original_module (nn.Linear): The original linear layer to copy weights from.
            config: The configuration object for quantization.
        """
        in_features = original_module.in_features
        out_features = original_module.out_features
        has_bias = original_module.bias is not None
        new_module = cls(
            in_features=in_features,
            out_features=out_features,
            config=config,
            bias=has_bias,
            dtype=original_module.weight.dtype,
            device=original_module.weight.device
        )

        with torch.no_grad():
            if config.w_quant_inplace:
                ori_weight = original_module.weight
                super_block_size = getattr(config, 'super_block_size', -1)
                if config.quant_type == "deepseek_fp8":
                    w_ts = getattr(config, 'w_tile_size', 128)
                    quant_weight = deepseek_fp8_quant_weight(ori_weight, tile_size=w_ts)
                elif config.quant_type == "fp":
                    quant_weight = fp_quant(
                        ori_weight, config.q1_w, config.e_bit, config.m_bit,
                        group_size=config.group_size,
                        e8_scale=config.e8_scale, e8_scale_op=config.e8_scale_op,
                        scale_quant=config.scale_quant, scale_quant_2=config.scale_quant_2,
                        super_block_size=super_block_size,
                    )
                else:
                    quant_weight = int_quant(
                        ori_weight, config.q1_w,
                        group_size=config.group_size,
                        e8_scale=config.e8_scale, e8_scale_op=config.e8_scale_op,
                        clip_style=config.clip_style,
                        scale_quant=config.scale_quant, scale_quant_2=config.scale_quant_2,
                        super_block_size=super_block_size,
                    )
                new_module.weight.copy_(quant_weight)
                new_module.quant_params.q1_w = 16
            else:
                new_module.weight.copy_(original_module.weight.clone().detach())
            if has_bias:
                new_module.bias.copy_(original_module.bias.clone().detach())
            if new_module.quant_params.rotate_dim > 0:
                new_module.rotate_h = new_module.rotate_h.to(new_module.weight.device, dtype=new_module.weight.dtype)

            # SmoothQuant: pick up the migration scale if pre-wrap calibration
            # attached one to the source nn.Linear. Weight was already
            # pre-multiplied at attach time, so we only need to carry the
            # per-in-channel divisor forward.
            smooth = getattr(original_module, "smooth_scale", None)
            if smooth is not None:
                new_module.smooth_scale = smooth.detach().to(
                    device=new_module.weight.device,
                    dtype=new_module.weight.dtype,
                )

        return new_module
        
    def forward(self, x):
        # SmoothQuant: pre-divide activations by the per-in-channel migration
        # scale when attached. Weight was pre-multiplied at apply-time, so we
        # do NOT touch it here. No-op (bit-identical) when smooth_scale is None.
        if self.smooth_scale is not None:
            x = x / self.smooth_scale.to(x.dtype)
        if self.quant_params.rotate_dim > 0:
            x = hadamard_rotate(x, self.rotate_h)
            weight = hadamard_rotate(self.weight, self.rotate_h)
        else:
            weight = self.weight
        # Bind per-layer calibration state onto quant_params right before
        # Function.apply so the autograd signature stays unchanged.
        self._bind_calib()
        if self.quant_params.quant_type == "fp":
            out = FPQuantLinearFunction.apply(x, weight, self.bias, self.quant_params, self.rotate_h)
        elif self.quant_params.quant_type == "int":
            out = IntQuantLinearFunction.apply(x, weight, self.bias, self.quant_params, self.rotate_h)
        elif self.quant_params.quant_type == "deepseek_fp8":
            # deepseek_fp8 has no scale_quant / s_of_s concept; the bind is
            # harmless (kernels don't read calibration slots).
            out = DeepSeekFP8QuantLinearFunction.apply(x, weight, self.bias, self.quant_params, self.rotate_h)
        else:
            raise ValueError(f"Unknown quant_type: '{self.quant_params.quant_type}'")
        # In calibration mode, fold the just-observed dynamic s_of_s into the
        # per-layer buffers so the driver can read them out at the end.
        if self.quant_params.calib_mode:
            self._reduce_calib()
        return out