import os
import torch
from quant.quant_linear import QuantLinear
from tqdm import tqdm


def set_op_by_name(layer, name, new_module):
    levels = name.split('.')
    if len(levels) > 1:
        mod_ = layer
        for l_idx in range(len(levels)-1):
            if levels[l_idx].isdigit():
                mod_ = mod_[int(levels[l_idx])]
            else:
                mod_ = getattr(mod_, levels[l_idx])
        setattr(mod_, levels[-1], new_module)
    else:
        setattr(layer, name, new_module)

def wrap_to_quant_model(model, quant_param):
    '''
    replace nn.Linear and norm layer to correspond quantization counterparts
    '''
    for name, module in tqdm(model.named_modules(), desc="Quantizing Layers"):
        if isinstance(module,torch.nn.Linear):
            # skip lm_head quantization
            if 'lm_head' in name:
                continue
            quantlinear = QuantLinear.from_original_module(module, quant_param)
            set_op_by_name(model, name, quantlinear)
            del module.weight
            del module
            torch.cuda.empty_cache()


def load_calibration(model, calib_file, strict=False):
    """Load the calibration artifact.

    The artifact (from `quant/calibrate.py`) may carry SmoothQuant
    `act_scales` (+ `smooth_alpha`) and/or static `x_s_of_s` / `w_s_of_s`
    buffers. This function ONLY materializes the s_of_s buffers; the caller
    must have already applied SmoothQuant (if present in the artifact) to the
    *unwrapped* model before calling `wrap_to_quant_model`. See
    `cal_kl_ppl.py::evaluate_ppl_and_kl` for the canonical sequence.
    """

    blob = torch.load(calib_file, map_location="cpu", weights_only=True)
    sv = blob.get("schema_version")
    if sv != 2:
        raise RuntimeError(
            f"unsupported calib schema_version: {sv} (expected 2). "
            f"Regenerate with the current experiments/calibrate_s_of_s.py driver."
        )
    x_map = blob.get("x_s_of_s", {})
    w_map = blob.get("w_s_of_s", {})
    all_keys = set(x_map.keys()) | set(w_map.keys())
    if not all_keys:
        # Valid no-op: artifact contains no s_of_s buffers (e.g. produced by
        # `quant/calibrate.py` without scale_quant, as a SmoothQuant-only
        # calibration). Dynamic s_of_s is preserved for every QuantLinear.
        print(f"[calib] {os.path.basename(calib_file)} has no s_of_s buffers; "
              "keeping dynamic s_of_s for all layers")
        return {"n_loaded": 0, "n_missing": 0, "n_extra": 0}
    missing = []
    touched = set()
    for name, mod in model.named_modules():
        if not isinstance(mod, QuantLinear):
            continue
        if name not in all_keys:
            missing.append(name)
            continue
        touched.add(name)
        dev = mod.weight.device
        dtype = mod.weight.dtype
        x_val = x_map.get(name)
        w_val = w_map.get(name)
        if x_val is not None:
            mod.x_s_of_s = x_val.to(device=dev, dtype=dtype)
        if w_val is not None:
            mod.w_s_of_s = w_val.to(device=dev, dtype=dtype)
    extras = all_keys - touched
    if extras:
        print(f"[calib] warning: {len(extras)} entries in calib file not matched in model; "
              f"first few: {sorted(extras)[:5]}")
    if missing:
        msg = (f"[calib] warning: {len(missing)} QuantLinear layers have no calibration entry; "
               f"they will keep dynamic s_of_s. First few: {missing[:5]}")
        if strict:
            raise RuntimeError(msg)
        else:
            print(msg)
    basename = os.path.basename(calib_file)
    print(f"[calib] loaded {len(touched)} layers from {basename}")
    return {"n_loaded": len(touched), "n_missing": len(missing), "n_extra": len(extras)}

