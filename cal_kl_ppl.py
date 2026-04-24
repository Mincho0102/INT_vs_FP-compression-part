import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
import argparse
import os
import csv
from quant.utils import wrap_to_quant_model, load_calibration
from tqdm import tqdm
from eval.data import (
    get_wikitext2_test, get_wikitext2_train,
    get_c4_test, get_pg19_test, get_pile_test,
)
from accelerate import infer_auto_device_map, dispatch_model, init_empty_weights
from accelerate.hooks import remove_hook_from_module


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str,default='./models/138M_100B', help='model path')
    parser.add_argument("--seed", type=int, default=0, help="Seed for sampling the calibration data.")
    parser.add_argument("--e8_scale", action='store_true', help="Enable e8 scale.")
    parser.add_argument("--scale_quant", action='store_true', help="Enable scale quant.")
    parser.add_argument("--scale_quant_2", action='store_true', help="Enable scale quant.")
    parser.add_argument("--w_quant_inplace", action='store_true', help="Enable inplace weight quant.")
    parser.add_argument("--debug", action='store_true', help="Enable inplace weight quant.")
    parser.add_argument("--e8_scale_op", type=str, default="ceil",choices=['ceil','floor','round','ocp'], help="")
    parser.add_argument("--clip_style", type=str, default="sym",choices=['sym','asym'], help="")
    parser.add_argument("--quant_type", type=str, default="int",
                        choices=["int", "fp", "deepseek_fp8"])
    parser.add_argument("--max_memory", type=str, default="23GB")
    parser.add_argument('--q1_w', type=float, default=16)
    parser.add_argument('--q1_x', type=float, default=16)
    parser.add_argument('--q2_w', type=float, default=16)
    parser.add_argument('--q2_g', type=float, default=16)
    parser.add_argument('--q3_x', type=float, default=16)
    parser.add_argument('--q3_g', type=float, default=16)
    parser.add_argument('--e_bit', type=float, default=5)
    parser.add_argument('--m_bit', type=int, default=2)
    parser.add_argument('--group_size', type=int, default=-1)
    parser.add_argument('--w_tile_size', type=int, default=128,
                        help='Weight tile size for deepseek_fp8 (default: 128, i.e. 128x128 tiles)')
    parser.add_argument('--rotate_dim', type=int, default=-1)

    parser.add_argument(
        '--dataset',
        type=str,
        default='wikitext2',
        choices=['wikitext2', 'c4', 'pg19', 'pile'],
        help='Dataset to use for KL divergence calculation.'
    )
    parser.add_argument('--topk', type=int, default=25)
    parser.add_argument('--c4_offset', type=int, default=0,
                        help='c4/pile: skip this many documents from the start '
                             'of the streaming split before taking n_samples.')
    parser.add_argument('--c4_n_samples', type=int, default=128,
                        help='c4/pile: number of documents to pull (pre-token '
                             'reshape). Default 128 matches the historical eval.')
    parser.add_argument('--result_file', type=str, default=None,
                        help='CSV file to append results to (created if not exists).')
    parser.add_argument('--exp_id', type=str, default='',
                        help='Experiment identifier for grouping results.')
    parser.add_argument('--super_block_size', type=int, default=-1,
                        help='Super-block size for two-level scale quant. '
                             '-1=per-tensor global scale, >0=per-N-groups (GGUF-style).')
    parser.add_argument('--fp_logits_cache_dir', type=str, default=None,
                        help='Directory to cache FP model top-k logits. '
                             'Caches are keyed by (model, dataset, topk, seqlen). '
                             'Skips FP forward passes on cache hit.')

    # Unified calibration: points at an artifact produced by
    # experiments/calibrate_s_of_s.py containing both SmoothQuant act_scales
    # (+ alpha) and the static x_s_of_s / w_s_of_s buffers. When set, the
    # evaluator applies SmoothQuant migration before wrap_to_quant_model and
    # loads the s_of_s buffers afterwards. Default None = pristine NVFP8 /
    # MXFP8 with dynamic s_of_s, bit-identical to the pre-calib codepath.
    # The FP baseline is never perturbed by calibration, so FP logits caches
    # are shared across calib-on / calib-off runs.
    parser.add_argument('--calib_file', type=str, default=None,
                        help='Unified calibration artifact (.pt) from '
                             'experiments/calibrate_s_of_s.py. Contains '
                             'act_scales + smooth_alpha + x/w_s_of_s.')

    args = parser.parse_args()
    return args


def _get_fp_cache_path(cache_dir, model_path, dataset, topk, seqlen,
                       c4_offset=0, c4_n_samples=128):
    """Deterministic cache file path for (model, dataset, topk, seqlen).

    FP baseline is independent of any calibration state. For streaming
    datasets (c4 / pile) the (offset, n_samples) slice identifies the eval
    data, so it is appended to the key when non-default to avoid collisions.
    """
    model_name = os.path.basename(model_path).replace("/", "_")
    base = f"{model_name}_{dataset}_top{topk}_seq{seqlen}"
    if dataset in ("c4", "pile") and (c4_offset != 0 or c4_n_samples != 128):
        base = f"{base}_off{c4_offset}_n{c4_n_samples}"
    return os.path.join(cache_dir, f"{base}.pt")


def _load_model_with_device_map(model_path, max_memory):
    """Load a model with appropriate device map. Returns (model, device_map)."""
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    with init_empty_weights():
        empty_model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    block_class_name = empty_model.model.layers[0].__class__.__name__
    num_gpus = torch.cuda.device_count()

    LARGE_MODELS = [
        "meta-llama/Llama-3.1-8B",
    ]
    if model_path in LARGE_MODELS and num_gpus >= 2:
        # Check if lm_head and embed_tokens share weights (tied)
        has_tied = hasattr(empty_model.config, 'tie_word_embeddings') and empty_model.config.tie_word_embeddings
        device_map = {
            "model.embed_tokens": 0,
            "model.norm": 1,
            "lm_head": 0 if has_tied else 1,  # tied weights must be on same device
        }
        for i in range(empty_model.config.num_hidden_layers):
            if i < empty_model.config.num_hidden_layers // 2:
                device_map[f"model.layers.{i}"] = 0
            else:
                device_map[f"model.layers.{i}"] = 1
    else:
        # Force 2-GPU split for 8B+ models by limiting per-GPU to 12GB
        # This ensures enough headroom for activations + logits (esp. Qwen 152K vocab)
        safe_memory = "12GB"
        device_map = infer_auto_device_map(
            empty_model,
            max_memory={i: safe_memory for i in range(num_gpus)},
            no_split_module_classes=[block_class_name],
            verbose=False
        )
    del empty_model

    model = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True, device_map=device_map, dtype=torch.bfloat16
    )
    model.eval()
    return model


def _load_testenc(tokenizer, dataset, seqlen, c4_offset=0, c4_n_samples=128):
    """Load and reshape test encoding.

    c4_offset / c4_n_samples also apply to the 'pile' streaming loader — they
    let callers carve out disjoint calibration/eval slices from the same
    streaming source. Ignored for non-streaming datasets.
    """
    if dataset == 'wikitext2':
        testenc = get_wikitext2_test(tokenizer).input_ids
    elif dataset == 'wikitext2_train':
        # Calibration-only convenience: wikitext-2 train split, disjoint from
        # the 'wikitext2' (test) eval slice.
        testenc = get_wikitext2_train(tokenizer).input_ids
    elif dataset == 'c4':
        testenc = get_c4_test(tokenizer, n_samples=c4_n_samples,
                              seqlen=seqlen, offset=c4_offset)
    elif dataset == 'pile':
        testenc = get_pile_test(tokenizer, n_samples=c4_n_samples,
                                seqlen=seqlen, offset=c4_offset)
    elif dataset == 'pg19':
        testenc = get_pg19_test(tokenizer, n_samples=32, seqlen=seqlen)
    else:
        raise NotImplementedError(f"Dataset {dataset} not implemented.")
    nsamples = testenc.numel() // seqlen
    testenc = testenc[:, :nsamples * seqlen].view(nsamples, seqlen)
    return testenc


@torch.no_grad()
def compute_fp_logits(model_path, tokenizer, max_memory, seqlen=4096,
                      dataset='wikitext2', topk=100, debug=False,
                      cache_dir=None, c4_offset=0, c4_n_samples=128):
    """Compute and cache FP model's top-k logits.

    c4_offset / c4_n_samples flow into `_load_testenc` for streaming datasets
    (c4 / pile) and into the cache key so different slices don't collide.
    """
    key_kwargs = dict(c4_offset=c4_offset, c4_n_samples=c4_n_samples)
    # Check disk cache
    if cache_dir:
        cache_path = _get_fp_cache_path(cache_dir, model_path, dataset,
                                        topk, seqlen, **key_kwargs)
        if os.path.exists(cache_path):
            print(f"\n--- Stage 1: Loading cached FP logits from {cache_path} ---")
            cache = torch.load(cache_path, map_location='cpu', weights_only=True)
            print(f"    Cache hit: {len(cache['logits'])} samples, "
                  f"testenc shape {cache['testenc'].shape}")
            return cache['logits'], cache['testenc']

    # No cache — compute FP logits
    device = 'cuda'
    testenc = _load_testenc(tokenizer, dataset, seqlen, **key_kwargs)
    nsamples = testenc.shape[0]
    print(f"Evaluating on {dataset} with {nsamples} samples...")

    print("\n--- Stage 1: Computing FP model's top-k logits ---")
    fp_model = _load_model_with_device_map(model_path, max_memory)

    cached_fp_logits = []
    for i in tqdm(range(nsamples), desc="Caching FP Logits"):
        if i == 2 and debug:
            break
        batch = testenc[i:i+1, :]
        if batch.shape[1] != seqlen:
            continue
        inputs_fp = batch.to(device)
        fp_logits = fp_model(inputs_fp).logits
        fp_topk_logits, topk_ids = torch.topk(fp_logits, k=topk, dim=-1)
        cached_fp_logits.append((fp_topk_logits.to('cpu'), topk_ids.to('cpu')))

    del fp_model
    torch.cuda.empty_cache()

    # Save to disk cache
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = _get_fp_cache_path(cache_dir, model_path, dataset,
                                        topk, seqlen, **key_kwargs)
        torch.save({'logits': cached_fp_logits, 'testenc': testenc}, cache_path)
        print(f"    Saved FP logits cache to {cache_path} "
              f"({os.path.getsize(cache_path) / 1e6:.1f} MB)")

    print("--- Stage 1 Complete ---")
    return cached_fp_logits, testenc


@torch.no_grad()
def evaluate_ppl_and_kl(model_path, quant_args, tokenizer, seqlen=4096,
                        dataset='wikitext2', topk=100, fp_logits_cache_dir=None):
    """
    Evaluate PPL and KL divergence of a quantized model against FP baseline.

    Two stages:
      1. Get FP model top-k logits (from cache or by computing).
      2. Load model, wrap with quantization, evaluate PPL and KL.

    When fp_logits_cache_dir is set, FP logits are computed only once per
    (model, dataset, topk, seqlen) combination and reused across all quant configs.
    """
    device = 'cuda'
    max_memory = getattr(quant_args, 'max_memory', '23GB')
    debug = getattr(quant_args, 'debug', False)
    c4_offset = getattr(quant_args, 'c4_offset', 0)
    c4_n_samples = getattr(quant_args, 'c4_n_samples', 128)

    calib_file = getattr(quant_args, 'calib_file', None)

    # =================================================================
    # Stage 1: Get FP logits (from cache or compute)
    # =================================================================
    # FP baseline is independent of calibration — cache is shared across
    # calib-on/off runs but keyed on the eval slice for c4/pile.
    cached_fp_logits, testenc = compute_fp_logits(
        model_path, tokenizer, max_memory,
        seqlen=seqlen, dataset=dataset, topk=topk,
        debug=debug, cache_dir=fp_logits_cache_dir,
        c4_offset=c4_offset, c4_n_samples=c4_n_samples,
    )
    nsamples = testenc.shape[0]

    # =================================================================
    # Stage 2: Load model, apply unified calibration if provided, evaluate.
    # =================================================================
    print("\n--- Stage 2: Evaluating Quant model for PPL and KL ---")
    quant_model = _load_model_with_device_map(model_path, max_memory)

    # Unified calibration: the artifact may carry SmoothQuant (act_scales +
    # alpha) and/or static x_s_of_s / w_s_of_s buffers. Either is optional —
    # when only one is present, only that effect is applied.
    #   - SmoothQuant migration MUST run before wrap_to_quant_model (wrap
    #     deletes the original nn.Linear.weight).
    #   - s_of_s buffers are set AFTER wrap.
    calib_smooth_alpha = None
    if calib_file:
        blob = torch.load(calib_file, map_location='cpu', weights_only=True)
        if blob.get('schema_version') != 2:
            raise RuntimeError(
                f"--calib_file schema_version={blob.get('schema_version')} "
                "is not supported. Regenerate with the current "
                "quant/calibrate.py driver (produces v2)."
            )
        sa = blob.get('smooth_alpha')
        act_scales = blob.get('act_scales', {})
        if sa is not None and act_scales:
            from quant.smoothquant import apply_smoothquant
            calib_smooth_alpha = float(sa)
            print(f"[calib] applying SmoothQuant from {calib_file} "
                  f"(alpha={calib_smooth_alpha})")
            apply_smoothquant(quant_model, act_scales,
                              alpha=calib_smooth_alpha)
        else:
            print(f"[calib] {calib_file}: SmoothQuant not present in artifact")

    wrap_to_quant_model(quant_model, quant_args)

    if calib_file:
        load_calibration(quant_model, calib_file)

    quant_model.eval()
    # stash alpha for downstream CSV writing
    quant_args._calib_smooth_alpha = calib_smooth_alpha

    nlls = []
    kls = []

    n_eval = len(cached_fp_logits)
    if debug:
        n_eval = min(2, n_eval)

    # Use batch_size=1 for reliability (auto-detect wastes memory on OOM probes)
    try:
        model_device = next(quant_model.parameters()).device
    except StopIteration:
        model_device = device
    eval_bs = 1
    print(f"  (eval batch_size={eval_bs})")

    i = 0
    pbar = tqdm(total=n_eval, desc="Evaluating Quant Model")
    while i < n_eval:
        bs = min(eval_bs, n_eval - i)
        batch = testenc[i:i+bs, :].to(model_device)

        try:
            outputs = quant_model(batch, labels=batch)
            logits = outputs.logits

            # Per-sample NLL
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = batch[..., 1:].contiguous()
            loss_fct = torch.nn.CrossEntropyLoss(reduction='none')
            per_token_loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            ).view(bs, -1)
            nlls.extend(per_token_loss.sum(dim=-1).tolist())

            # Per-sample KL
            for j in range(bs):
                fp_topk_logits_cpu, topk_ids_cpu = cached_fp_logits[i + j]
                fp_topk_logits = fp_topk_logits_cpu.to(device)
                topk_ids = topk_ids_cpu.to(device)
                quant_topk_logits = torch.gather(logits[j:j+1], dim=-1, index=topk_ids)
                kl_div = F.kl_div(quant_topk_logits.log_softmax(dim=-1), fp_topk_logits.softmax(dim=-1))
                kls.append(kl_div.item()*1e6)

            del outputs, logits, shift_logits, shift_labels, per_token_loss
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            eval_bs = max(1, eval_bs // 2)
            continue

        pbar.update(bs)
        i += bs
    pbar.close()

    del quant_model
    torch.cuda.empty_cache()

    total_nll = sum(nlls)
    num_evaluated = n_eval
    loss = total_nll / (num_evaluated * seqlen)
    ppl = torch.exp(torch.tensor(loss)).item()

    avg_kl = sum(kls) / len(kls) if kls else 0.0

    return ppl, loss, avg_kl


if __name__ == '__main__':
    args = parse_args()

    
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, add_bos_token=False)

    ppl, loss, kl = evaluate_ppl_and_kl(
        model_path=args.model_path,
        quant_args=args,
        tokenizer=tokenizer,
        dataset=args.dataset,
        topk=args.topk,
        seqlen=4096,
        fp_logits_cache_dir=args.fp_logits_cache_dir,
    )

    print("\n" + "="*30)
    print("      Evaluation Results")
    print("="*30)
    print(f"Quant Model Perplexity (PPL): {ppl:.4f}")
    print(f"Quant Model Loss:             {loss:.4f}")
    print(f"Quant Model KL Divergence:    {kl:.4f}")
    print("="*30)

    if args.result_file:
        # Column order matches the historical CSV so new rows append cleanly
        # to already-written result files. `smoothquant` is a derived flag
        # (True iff --calib_file was supplied; the unified artifact always
        # carries SmoothQuant).
        fieldnames = [
            'exp_id', 'model', 'dataset', 'quant_type',
            'q1_x', 'q1_w', 'group_size', 'w_tile_size',
            'e8_scale', 'e8_scale_op', 'scale_quant', 'scale_quant_2',
            'e_bit', 'm_bit', 'rotate_dim',
            'ppl', 'loss', 'kl_div_1e6',
            'smoothquant', 'smooth_alpha', 'calib_file',
        ]
        sa = getattr(args, '_calib_smooth_alpha', None)
        calib_on = getattr(args, 'calib_file', None) is not None
        row = {
            'exp_id':       getattr(args, 'exp_id', ''),
            'model':        os.path.basename(args.model_path),
            'dataset':      args.dataset,
            'quant_type':   args.quant_type,
            'q1_x':         args.q1_x,
            'q1_w':         args.q1_w,
            'group_size':   args.group_size,
            'w_tile_size':  args.w_tile_size,
            'e8_scale':     args.e8_scale,
            'e8_scale_op':  args.e8_scale_op,
            'scale_quant':  args.scale_quant,
            'scale_quant_2': args.scale_quant_2,
            'e_bit':        args.e_bit,
            'm_bit':        args.m_bit,
            'rotate_dim':   args.rotate_dim,
            'ppl':          f'{ppl:.4f}',
            'loss':         f'{loss:.4f}',
            'kl_div_1e6':   f'{kl:.4f}',
            'smoothquant':  bool(calib_on),
            'smooth_alpha': f'{sa:.4f}' if sa is not None else '',
            'calib_file':   os.path.basename(args.calib_file) if calib_on else '',
        }
        write_header = not os.path.exists(args.result_file)
        with open(args.result_file, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
            if write_header:
                writer.writeheader()
            writer.writerow(row)